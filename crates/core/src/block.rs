//! Weights used where they lie in the file. A GGUF file in 4 bits is already what a processor wants to read, so nothing is
//! copied: a matrix is a place in the mapped file, and only the rows that are asked for are ever brought into memory.
//! The formats are the ones llama.cpp calls Q4_K, Q5_K and Q6_K: 256 weights at a time, whole numbers with small whole
//! scales, and one or two real scales for all of them.
//!
//! There are two ways through a matrix, one row at a time for a few vectors, and many rows side by side for a crowd. Both count
//! in whole numbers and add the few real ones in the same order, so they give the same bits: what a token gets never
//! depends on who it was read with.
use crate::{gguf, util::*};
#[cfg(not(target_arch = "wasm32"))] use crate::crew::rows;
#[cfg(target_arch = "wasm32")] use crate::util::prows as rows;

/// Weights in a block.
pub const S: usize = 256;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Fmt { Q4K, Q5K, Q6K, /** not in any file: what `pack` makes of the formats that are not read here */ Q7, /** nor this: what `four` makes of Q4_0, whose eight scales become whole numbers and one real one */ Q4 }
impl Fmt {
    pub fn of(dt: &str) -> Option<Fmt> { Some(match dt { "Q4_K" => Fmt::Q4K, "Q5_K" => Fmt::Q5K, "Q6_K" => Fmt::Q6K, _ => return None }) }
    /// Weights to a scale.
    const fn per(self) -> usize { if matches!(self, Fmt::Q4K | Fmt::Q5K | Fmt::Q4) { 32 } else { 16 } }
    /// Bytes for 256 weights.
    pub const fn bytes(self) -> usize { match self { Fmt::Q4K => 144, Fmt::Q5K => 176, Fmt::Q6K => 210, Fmt::Q7 => 276, Fmt::Q4 => 148 } }
}

/// A matrix in the file: `rows` rows of `nb` blocks.
#[derive(Clone, Copy)]
pub struct Mat<'a> { pub fmt: Fmt, pub nb: usize, pub rows: usize, pub b: &'a [u8] }
impl<'a> Mat<'a> {
    pub fn new(fmt: Fmt, rows: usize, cols: usize, b: &'a [u8]) -> Mat<'a> { assert!(cols % S == 0 && b.len() == rows * cols / S * fmt.bytes()); Mat { fmt, nb: cols / S, rows, b } }
    pub fn stride(&self) -> usize { self.nb * self.fmt.bytes() }
    /// The rows from `a` to `b`, as a matrix of its own.
    pub fn part(&self, a: usize, b: usize) -> Mat<'a> { Mat { rows: b - a, b: &self.b[a * self.stride()..b * self.stride()], ..*self } }
    /// One row, back as numbers.
    pub fn row(&self, r: usize, out: &mut [f32]) {
        #[cfg(target_arch = "x86_64")] { #[target_feature(enable = "avx2,fma")] unsafe fn on(m: &Mat, r: usize, out: &mut [f32]) { m.row_on(r, out) } if kind() != Kind::Plain { return unsafe { on(self, r, out) } } }
        self.row_on(r, out)
    }
    #[inline(always)]
    fn row_on(&self, r: usize, out: &mut [f32]) {
        assert!(out.len().div_ceil(S) == self.nb); let mut u = U::new(); for (k, o) in out.chunks_mut(S).enumerate() {
            unpack(self.fmt, &self.b[r * self.stride() + k * self.fmt.bytes()..], &mut u); let per = self.fmt.per();
            for (g, o) in o.chunks_mut(per).enumerate() { let (s, m) = (u.d * u.sc[g] as f32, u.m * u.mn[g] as f32); for (o, q) in o.iter_mut().zip(&u.q[g * per..]) { *o = s * *q as f32 - m } }
        }
    }
    /// Row by vector for the vectors `who` of `x`: the `k`-th answer goes to `out[k * ld ..]`, one number per row from `a` to `b`.
    pub fn mul(&self, kind: Kind, a: usize, b: usize, x: &X, who: &[u32], out: &mut [f32], ld: usize) {
        if who.is_empty() || a >= b { return }
        assert!(b <= self.rows && self.nb == x.nb && b - a <= ld && out.len() >= (who.len() - 1) * ld + b - a && who.iter().all(|w| (*w as usize) < x.n) && x.q.len() >= x.n * x.nb * S && self.b.len() >= self.rows * self.stride());
        // SAFETY: the kind was checked on this processor, and the lengths above are what the kernels walk over
        unsafe { match kind {
            #[cfg(target_arch = "x86_64")] Kind::Avx512 => x86::avx512(self, a, b, x, who, out.as_mut_ptr(), ld),
            #[cfg(target_arch = "x86_64")] Kind::Vnni => x86::vnni(self, a, b, x, who, out.as_mut_ptr(), ld),
            #[cfg(target_arch = "x86_64")] Kind::Avx2 => x86::avx2(self, a, b, x, who, out.as_mut_ptr(), ld),
            #[cfg(target_arch = "aarch64")] Kind::Dot => arm::dot(self, a, b, x, who, out.as_mut_ptr(), ld),
            Kind::Plain => plain(self, a, b, x, who, out, ld),
        } }
        // what was left out of the bytes
        for (k, i) in who.iter().enumerate() { for (c, v) in x.far[*i as usize].iter().take_while(|f| f.1 != 0.0) { for (r, o) in (a..b).zip(&mut out[k * ld..]) { *o += v * self.one(r, *c as usize) } } }
    }
    /// One weight.
    fn one(&self, r: usize, c: usize) -> f32 {
        let b = &self.b[r * self.stride() + c / S * self.fmt.bytes()..][..self.fmt.bytes()]; let i = c % S; let g = i / 32; let four = |l: &[u8]| (l[i / 64 * 32 + i % 32] >> (i % 64 / 32 * 4) & 15) as i32;
        let (d, m, sc, mn, q) = match self.fmt {
            Fmt::Q4K | Fmt::Q5K => { let (s, m) = gguf::scales(&b[4..16]); (half(b, 0), half(b, 2), s[g] as i32, m[g] as i32, four(&b[b.len() - 128..]) | if self.fmt == Fmt::Q5K { (b[16 + i % 32] >> g & 1) as i32 * 16 } else { 0 }) }
            Fmt::Q4 => { let (d, s) = (f32::from_le_bytes([b[16], b[17], b[18], b[19]]), i16::from_le_bytes([b[2 * g], b[2 * g + 1]]) as i32); (d, d, s, 8 * s, four(&b[20..])) }
            Fmt::Q7 => { let (d, s) = (f32::from_le_bytes([b[272], b[273], b[274], b[275]]), b[256 + i / 16] as i32); (d, d, s, 64 * s, b[i] as i32) }
            Fmt::Q6K => { let (d, s) = (half(b, 208), b[192 + i / 16] as i8 as i32); let (h, j, p) = (i / 128, i % 32, i % 128 / 32); (d, d, s, 32 * s, (b[h * 64 + p % 2 * 32 + j] >> (p / 2 * 4) & 15) as i32 | (b[128 + h * 32 + j] >> (2 * p) & 3) as i32 * 16) }
        }; d * (sc * q) as f32 - m * mn as f32
    }
}

/// Vectors rounded to bytes: 256 numbers to a scale, and to each 32 of them a whole number from 1 to 64 that says how much of it they need, so that a few
/// very large ones do not flatten the others. With their sums by 16 and by 32, that number counted in.
#[derive(Default)]
pub struct X { pub n: usize, nb: usize, q: Vec<i8>, s: Vec<f32>, s16: Vec<i16>, s32: Vec<i16>, /** the whole numbers: sixteen of them, each written twice, then the eight */ by: Vec<i16>,
    /** the numbers far above all the others, a thousand times sometimes on the first word of a text: they are left out of the bytes, and what they bring is added as it is */ far: Vec<[(u32, f32); FAR]> }
/// How many of those a vector may have.
const FAR: usize = 8;
/// Where one block of one vector is.
#[derive(Clone, Copy)]
struct At { q: *const i8, s16: *const i16, s32: *const i16, by16: *const i16, by32: *const i16 }
impl At { /** `k` blocks further */ #[inline(always)] #[allow(dead_code)] unsafe fn go(self, k: usize) -> At { At { q: self.q.add(k * S), s16: self.s16.add(k * 16), s32: self.s32.add(k * 8), by16: self.by16.add(k * 24), by32: self.by32.add(k * 24) } } }
impl X {
    /// Room for `n` vectors of `cols` numbers; they are then filled with `put`.
    /// The last block of a vector that does not end with one is filled up with zeros.
    pub fn room(&mut self, n: usize, cols: usize) { let nb = cols.div_ceil(S); let k = n * nb; self.n = n; self.nb = nb; if self.s.len() < k { self.q.resize(k * S, 0); self.s.resize(k, 0.0); self.s16.resize(k * 16, 0); self.s32.resize(k * 8, 0); self.by.resize(k * 24, 1) } if self.far.len() < n { self.far.resize(n, [(0, 0.0); FAR]) } }
    #[inline(always)] unsafe fn at(&self, j: usize) -> At { let by = self.by.as_ptr().add(j * 24); At { q: self.q.as_ptr().add(j * S), s16: self.s16.as_ptr().add(j * 16), s32: self.s32.as_ptr().add(j * 8), by16: by, by32: by.add(16) } }
    /// SAFETY: two threads never fill the same vector.
    pub unsafe fn put(&self, kind: Kind, i: usize, v: &[f32]) {
        assert!(i < self.n && v.len().div_ceil(S) == self.nb); let mut end = [0f32; S]; let (whole, rest) = v.as_chunks::<S>(); end[..rest.len()].copy_from_slice(rest);
        let far = &mut *(self.far.as_ptr().add(i) as *mut [(u32, f32); FAR]); *far = [(0, 0.0); FAR]; let mut nf = 0;
        for (k, v) in whole.iter().chain((!rest.is_empty()).then_some(&end)).enumerate() { let j = i * self.nb + k; let mut top = tops(v); let mut less = [0f32; S]; let mut v = v;
            while nf < FAR { let g = (0..8).fold(0, |a, g| if top[g] > top[a] { g } else { a }); let next = (0..8).filter(|i| *i != g).fold(0f32, |a, i| a.max(top[i])); if !(top[g] > 16.0 * next && top[g].is_finite()) { break }
                if !std::ptr::eq(v, &less) { less = *v } let c = (g * 32..g * 32 + 32).fold(g * 32, |a, i| if less[i].abs() > less[a].abs() { i } else { a }); far[nf] = ((k * S + c) as u32, less[c]); nf += 1; less[c] = 0.0; top[g] = less[g * 32..g * 32 + 32].iter().fold(0f32, |a, x| a.max(x.abs())); v = unsafe { &*(&less as *const _) } }
            let (q, s, s16, s32, by) = (&mut *(self.q.as_ptr().add(j * S) as *mut [i8; S]), &mut *(self.s.as_ptr().add(j) as *mut f32), &mut *(self.s16.as_ptr().add(j * 16) as *mut [i16; 16]), &mut *(self.s32.as_ptr().add(j * 8) as *mut [i16; 8]), &mut *(self.by.as_ptr().add(j * 24) as *mut [i16; 24]));
            match kind { #[cfg(target_arch = "x86_64")] Kind::Avx512 | Kind::Vnni | Kind::Avx2 => x86::round(v, &top, q, s, s16, s32, by), _ => round(v, &top, q, s, s16, s32, by) } }
    }
    /// `n` vectors at once, on every core when there are many.
    pub fn set(&mut self, kind: Kind, x: &[f32], n: usize, cols: usize) { self.room(n, cols); let t = &*self; let one = |a: usize, b: usize| for i in a..b { unsafe { t.put(kind, i, &x[i * cols..(i + 1) * cols]) } }; if n * cols < 1 << 15 { one(0, n) } else { rows(n, (1usize << 14).div_ceil(cols), one) } }
}
/// The largest number of each 32.
fn tops(v: &[f32; S]) -> [f32; 8] { let mut top = [0f32; 8]; for (v, t) in v.chunks_exact(32).zip(&mut top) { let mut m = [0f32; 8]; for c in v.chunks_exact(8) { for i in 0..8 { let a = c[i].abs(); m[i] = if a > m[i] { a } else { m[i] } } } *t = m.iter().fold(0f32, |a, b| a.max(*b)) } top }
#[inline(always)]
fn round(v: &[f32; S], top: &[f32; 8], q: &mut [i8; S], s: &mut f32, s16: &mut [i16; 16], s32: &mut [i16; 8], by: &mut [i16; 24]) {
    let m = top.iter().fold(0f32, |a, b| a.max(*b));
    if !(m > 0.0 && m.is_finite()) { *q = [0; S]; *s = 0.0; *s16 = [0; 16]; *s32 = [0; 8]; *by = [1; 24]; return }
    // the whole numbers of a block add up to 64 at most, or a sum could outgrow 32 bits: when one run is far above the others it may have most of them
    let mut most = [64.0f32, 32.0, 16.0].into_iter().find(|n| top.iter().map(|t| (t / m * n).ceil().max(1.0)).sum::<f32>() <= 64.0).unwrap_or(8.0);
    loop { *s = m / (127.0 * most); let mut fits = true;
        for (g, (q, v)) in q.chunks_exact_mut(32).zip(v.chunks_exact(32)).enumerate() { let n = (top[g] / m * most).ceil().clamp(1.0, most); let inv = 127.0 * most / (m * n); let n = n as i16; by[2 * g] = n; by[2 * g + 1] = n; by[16 + g] = n;
            // SAFETY: every number is between -128 and 128 here, and then between -127 and 127
            for (q, v) in q.iter_mut().zip(v) { *q = unsafe { (v * inv).round_ties_even().to_int_unchecked::<i32>() }.clamp(-127, 127) as i8 } }
        for g in 0..8 { let half = |k: usize| { let mut t = 0i16; for q in &q[k * 16..k * 16 + 16] { t += *q as i16 } t as i32 * by[16 + g] as i32 }; let (a, b) = (half(2 * g), half(2 * g + 1)); fits &= a.abs().max(b.abs()).max((a + b).abs()) <= i16::MAX as i32; s16[2 * g] = a as i16; s16[2 * g + 1] = b as i16; s32[g] = (a + b) as i16 }
        if fits { return } most = 8.0 }
}

/// One block brought to the form all the formats share: weight = d * scale * q - m * minimum, a scale and a minimum for 32 weights (16 in Q6_K).
#[repr(C, align(64))]
struct U { q: [u8; S], sc: [i16; 16], mn: [i16; 16], d: f32, m: f32 }
impl U { #[inline(always)] fn new() -> U { U { q: [0; S], sc: [0; 16], mn: [0; 16], d: 0.0, m: 0.0 } } }
#[inline(always)]
fn half(b: &[u8], i: usize) -> f32 { f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]])) }
#[inline(always)]
fn nibbles(l: &[u8], q: &mut [u8; S]) { for (q, l) in q.chunks_exact_mut(64).zip(l.chunks_exact(32)) { for i in 0..32 { q[i] = l[i] & 15; q[i + 32] = l[i] >> 4 } } }
#[inline(always)]
fn unpack(f: Fmt, b: &[u8], u: &mut U) {
    match f {
        Fmt::Q4K | Fmt::Q5K => {
            let b = &b[..f.bytes()]; u.d = half(b, 0); u.m = half(b, 2); let (s, m) = gguf::scales(&b[4..16]); for i in 0..8 { u.sc[i] = s[i] as i16; u.mn[i] = m[i] as i16 }
            nibbles(&b[b.len() - 128..], &mut u.q);
            if f == Fmt::Q5K { let h = &b[16..48]; for (j, q) in u.q.chunks_exact_mut(64).enumerate() { for i in 0..32 { q[i] |= (h[i] >> (2 * j) & 1) << 4; q[i + 32] |= (h[i] >> (2 * j + 1) & 1) << 4 } } }
        }
        Fmt::Q4 => { let b = &b[..148]; for i in 0..8 { u.sc[i] = i16::from_le_bytes([b[2 * i], b[2 * i + 1]]); u.mn[i] = 8 * u.sc[i] } u.d = f32::from_le_bytes([b[16], b[17], b[18], b[19]]); u.m = u.d; nibbles(&b[20..], &mut u.q) }
        Fmt::Q7 => { u.q.copy_from_slice(&b[..256]); for i in 0..16 { u.sc[i] = b[256 + i] as i16; u.mn[i] = 64 * u.sc[i] } u.d = f32::from_le_bytes([b[272], b[273], b[274], b[275]]); u.m = u.d }
        Fmt::Q6K => {
            let b = &b[..210]; u.d = half(b, 208); u.m = u.d; for i in 0..16 { let s = b[192 + i] as i8 as i16; u.sc[i] = s; u.mn[i] = 32 * s }
            for (h, q) in u.q.chunks_exact_mut(128).enumerate() { let (l, t) = (&b[h * 64..h * 64 + 64], &b[128 + h * 32..160 + h * 32]); for i in 0..32 { let (x, y, t) = (l[i], l[i + 32], t[i]); q[i] = x & 15 | (t & 3) << 4; q[i + 32] = y & 15 | (t >> 2 & 3) << 4; q[i + 64] = x >> 4 | (t >> 4 & 3) << 4; q[i + 96] = y >> 4 | t >> 6 << 4 } }
        }
    }
}
/// The rows of a matrix one after the other as blocks of `f`, on every core: `one` writes block `k` of row `r`.
pub(crate) fn blocks(f: Fmt, rows: usize, cols: usize, one: impl Fn(usize, usize, &mut [u8]) + Sync) -> Vec<u8> {
    let (nb, n) = (cols.div_ceil(S), f.bytes()); let mut o = vec![0u8; rows * nb * n]; let po = o.as_mut_ptr() as usize;
    // SAFETY: each block is written once
    crate::util::prows(rows, 256usize.div_ceil(nb), |a, b| for r in a..b { for k in 0..nb { one(r, k, unsafe { std::slice::from_raw_parts_mut((po as *mut u8).add((r * nb + k) * n), n) }) } }); o
}
/// Weights in 7 bits: 256 numbers between 1 and 127, sixteen scales, and one for all. (Whole numbers are added up in 32 bits: 256 x 127 x 127 x 63 x 8 still fits.)
pub fn pack(w: &[f32], cols: usize) -> Vec<u8> {
    assert!(w.len() % cols == 0); blocks(Fmt::Q7, w.len() / cols, cols, |r, k, o| {
        let mut b = [0f32; S]; let w = &w[r * cols + k * S..(r * cols + k * S + S).min((r + 1) * cols)]; b[..w.len()].copy_from_slice(w); let w = &b; let top: [f32; 16] = std::array::from_fn(|g| w[g * 16..g * 16 + 16].iter().fold(0f32, |a, x| a.max(x.abs()))); let d = top.iter().fold(0f32, |a, x| a.max(*x)) / (63.0 * 63.0);
        o[272..].copy_from_slice(&d.to_le_bytes()); for g in 0..16 { let s = if d > 0.0 { (top[g] / (63.0 * d)).ceil().clamp(1.0, 63.0) } else { 1.0 }; o[256 + g] = s as u8; for i in g * 16..g * 16 + 16 { o[i] = if d > 0.0 { ((w[i] / (d * s)).round() + 64.0).clamp(1.0, 127.0) as u8 } else { 64 } } }
    })
}
/// A matrix in Q4_0 (32 weights to a scale) with the same four bits, laid out as the kernels read them: eight scales become whole numbers up to 511,
/// which keeps them as they were to a part in a thousand of the largest. `from`: where each row is in the file.
pub fn four(b: &[u8], rows: usize, cols: usize, from: impl Fn(usize) -> usize + Sync) -> Vec<u8> {
    assert!(cols % 32 == 0 && b.len() == rows * cols / 32 * 18); blocks(Fmt::Q4, rows, cols, |r, k, o| {
        let at = from(r) * cols / 32; let part: [Option<&[u8]>; 8] = std::array::from_fn(|g| { let c = k * 8 + g; (c < cols / 32).then(|| &b[(at + c) * 18..(at + c + 1) * 18]) });
        let s = part.map(|p| p.map_or(0.0, |p| half(p, 0))); let d = s.iter().fold(0f32, |a, x| a.max(x.abs())) / 511.0; o[16..20].copy_from_slice(&d.to_le_bytes());
        for g in 0..8 { let w = if d > 0.0 { (s[g] / d).round() as i16 } else { 0 }; o[2 * g..2 * g + 2].copy_from_slice(&w.to_le_bytes()); let Some(p) = part[g] else { continue }; let up = g % 2 * 4;
            for i in 0..16 { let (l, h) = (p[2 + i] & 15, p[2 + i] >> 4); o[20 + g / 2 * 32 + i] |= l << up; o[36 + g / 2 * 32 + i] |= h << up } }
    })
}
/// Eight blocks of a row: the real scales on both sides, and what was counted in whole numbers.
#[inline(always)]
fn eight(d: &[f32; 8], m: &[f32; 8], s: &[f32; 8], i: &[i32; 8], j: &[i32; 8]) -> f32 {
    let mut t = [0f32; 8]; for k in 0..8 { t[k] = (d[k] * s[k]).mul_add(i[k] as f32, -(m[k] * s[k] * j[k] as f32)) }
    let u = [t[0] + t[4], t[1] + t[5], t[2] + t[6], t[3] + t[7]]; (u[0] + u[2]) + (u[1] + u[3])
}
fn plain(m: &Mat, a: usize, b: usize, x: &X, who: &[u32], out: &mut [f32], ld: usize) {
    let mut u = U::new(); let (per, nb) = (m.fmt.per(), m.nb); for k in 0..who.len() { out[k * ld..k * ld + b - a].fill(0.0) }
    for r in a..b { for c in (0..nb).step_by(8) { let n = (nb - c).min(8); let (mut d, mut e, mut s, mut i, mut j) = ([0f32; 8], [0f32; 8], vec![[0f32; 8]; who.len()], vec![[0i32; 8]; who.len()], vec![[0i32; 8]; who.len()]);
        for k in 0..n { unpack(m.fmt, &m.b[r * m.stride() + (c + k) * m.fmt.bytes()..], &mut u); d[k] = u.d; e[k] = u.m;
            for (t, w) in who.iter().enumerate() { let at = *w as usize * nb + c + k; let q = &x.q[at * S..at * S + S]; let by = &x.by[at * 24..at * 24 + 16]; s[t][k] = x.s[at];
                for (g, q) in q.chunks_exact(per).enumerate() { i[t][k] += u.sc[g] as i32 * by[g * per / 16] as i32 * q.iter().zip(&u.q[g * per..]).map(|(a, b)| *a as i32 * *b as i32).sum::<i32>(); j[t][k] += u.mn[g] as i32 * by[g * per / 16] as i32 * q.iter().map(|q| *q as i32).sum::<i32>() } } }
        for t in 0..who.len() { out[t * ld + r - a] += eight(&d, &e, &s[t], &i[t], &j[t]) }
    } }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind { Plain, #[cfg(target_arch = "x86_64")] Avx2, #[cfg(target_arch = "x86_64")] Vnni, #[cfg(target_arch = "x86_64")] Avx512, #[cfg(target_arch = "aarch64")] Dot }
/// Every kind this processor can run, the best one last.
pub fn kinds() -> Vec<Kind> {
    #[allow(unused_mut)] let mut v = vec![Kind::Plain];
    #[cfg(target_arch = "x86_64")] { let a = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"); if a { v.push(Kind::Avx2) } if a && is_x86_feature_detected!("avxvnni") { v.push(Kind::Vnni) } if a && is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") { v.push(Kind::Avx512) } }
    #[cfg(target_arch = "aarch64")] { if std::arch::is_aarch64_feature_detected!("dotprod") { v.push(Kind::Dot) } }
    v
}
/// The best one, or the one PYTHIA_KIND asks for (to measure).
pub fn kind() -> Kind {
    use std::sync::OnceLock; static K: OnceLock<Kind> = OnceLock::new();
    *K.get_or_init(|| { let v = kinds(); std::env::var("PYTHIA_KIND").ok().and_then(|k| v.iter().find(|x| format!("{x:?}").eq_ignore_ascii_case(&k)).copied()).unwrap_or(v[v.len() - 1]) })
}

/// What the kernels ask of a processor: vectors of `R` whole numbers of 32 bits, or of 4 `R` bytes.
#[allow(dead_code)]
trait Isa {
    const R: usize;
    /// `step` adds up in 16 bits, and must be emptied before they are full
    const NARROW: bool;
    /// the one to use for a row in 7 bits, whose products are too large for `dot`
    type Low: Isa;
    type I: Copy;
    unsafe fn zero() -> Self::I;
    unsafe fn add(a: Self::I, b: Self::I) -> Self::I;
    unsafe fn load(p: *const u8) -> Self::I;
    /// four bytes, or two numbers of 16 bits, in every lane
    unsafe fn four(p: *const u8) -> Self::I;
    /// a + weights x vector, by fours
    unsafe fn step(a: Self::I, w: Self::I, x: Self::I) -> Self::I;
    /// t + a x scales
    unsafe fn empty(t: Self::I, a: Self::I, sc: Self::I) -> Self::I;
    /// the scales, times the whole number of a run of 32
    unsafe fn times(sc: Self::I, by: *const i16) -> Self::I;
    /// 16-bit numbers multiplied, and added by twos
    unsafe fn madd(a: Self::I, b: Self::I) -> Self::I;
    /// one block of a row by one vector
    unsafe fn dot<const Q6: bool>(u: &U, x: At) -> Self::I;
    unsafe fn mins<const Q6: bool>(u: &U, x: At) -> Self::I;
    /// the sum of the lanes of each
    unsafe fn sums(v: &[Self::I; 8]) -> [i32; 8];
    /// t[r] = d[r] s i[r] - m[r] s j[r]
    unsafe fn real(d: *const f32, m: *const f32, s: f32, i: Self::I, j: Self::I, t: *mut f32);
    /// `R` rows of 256 bytes, mixed by fours
    unsafe fn mix(u: &[U], q: *mut u8);
    /// The block at `p` will be read soon. Processors look ahead by themselves, but they stop at the end of each page of 4 KB.
    #[inline(always)] unsafe fn soon(p: *const u8) { let _ = p; }
    /// One row by one vector (its blocks, its scales), without a stop in between: this is where writing an answer spends its time.
    #[inline(always)] unsafe fn alone(f: Fmt, p: *const u8, nb: usize, x: At, s: *const f32) -> Option<f32> { let _ = (f, p, nb, x, s); None }
    #[inline(always)] unsafe fn open(f: Fmt, b: *const u8, u: &mut U) { unpack(f, std::slice::from_raw_parts(b, f.bytes()), u) }
}
/// From this many vectors on, rows are put side by side first.
const CROWD: usize = 3;
#[inline(always)]
unsafe fn run<T: Isa>(m: &Mat, a: usize, b: usize, x: &X, who: &[u32], out: *mut f32, ld: usize) {
    let mut r = a;
    if who.len() >= CROWD { while r + T::R <= b { match m.fmt { Fmt::Q4K | Fmt::Q4 => panel::<T, 8, 8, false>(m, r, x, who, out.add(r - a), ld), Fmt::Q5K => panel::<T, 8, 4, false>(m, r, x, who, out.add(r - a), ld), Fmt::Q6K => panel::<T, 4, 2, true>(m, r, x, who, out.add(r - a), ld), Fmt::Q7 => panel::<T, 4, 1, true>(m, r, x, who, out.add(r - a), ld) } r += T::R } }
    while r < b { if m.fmt == Fmt::Q7 { few::<T::Low, true>(m, r, x, who, out.add(r - a), ld) } else if m.fmt.per() == 16 { few::<T, true>(m, r, x, who, out.add(r - a), ld) } else { few::<T, false>(m, r, x, who, out.add(r - a), ld) } r += 1 }
}
#[inline(always)]
unsafe fn few<T: Isa, const Q6: bool>(m: &Mat, r: usize, x: &X, who: &[u32], out: *mut f32, ld: usize) {
    let mut k = 0; while who.len() - k >= 4 { row::<T, Q6, 4>(m, r, x, &who[k..k + 4], out.add(k * ld), ld); k += 4 }
    while who.len() - k >= 2 { row::<T, Q6, 2>(m, r, x, &who[k..k + 2], out.add(k * ld), ld); k += 2 }
    if k < who.len() { let at = who[k] as usize * m.nb; if let Some(y) = T::alone(m.fmt, m.b.as_ptr().add(r * m.stride()), m.nb, x.at(at), x.s.as_ptr().add(at)) { *out.add(k * ld) = y; return } }
    if k < who.len() { row::<T, Q6, 1>(m, r, x, &who[k..], out.add(k * ld), ld) }
}
#[inline(always)]
unsafe fn row<T: Isa, const Q6: bool, const N: usize>(m: &Mat, r: usize, x: &X, who: &[u32], out: *mut f32, ld: usize) {
    let (nb, size) = (m.nb, m.fmt.bytes()); let p = m.b.as_ptr().add(r * m.stride()); let mut u = std::mem::MaybeUninit::<U>::uninit(); let mut y = [0f32; N];
    let mut c = 0; while c < nb {
        let n = (nb - c).min(8); let (mut d, mut e) = ([0f32; 8], [0f32; 8]); let mut i = [[T::zero(); 8]; N]; let mut j = [[T::zero(); 8]; N]; let mut s = [[0f32; 8]; N];
        for k in 0..n { T::soon(p.wrapping_add((c + k) * size + 2048)); T::open(m.fmt, p.add((c + k) * size), &mut *u.as_mut_ptr()); let u = &*u.as_ptr(); d[k] = u.d; e[k] = u.m;
            for t in 0..N { let at = who[t] as usize * nb + c + k; i[t][k] = T::dot::<Q6>(u, x.at(at)); j[t][k] = T::mins::<Q6>(u, x.at(at)); s[t][k] = *x.s.as_ptr().add(at) } }
        for t in 0..N { y[t] += eight(&d, &e, &s[t], &T::sums(&i[t]), &T::sums(&j[t])) }
        c += 8;
    }
    for t in 0..N { *out.add(t * ld) = y[t] }
}
/// `R` rows of one block, side by side.
#[repr(C, align(64))]
struct Panel { q: [u8; S * 16], sc: [[i32; 16]; 16], mn: [[i32; 16]; 8], d: [f32; 16], m: [f32; 16] }
thread_local! { static PANELS: std::cell::RefCell<Vec<Panel>> = const { std::cell::RefCell::new(vec![]) }; }
/// `PER`: groups of four weights to a scale. `FULL`: how many of them 16 bits can hold.
#[inline(always)]
unsafe fn panel<T: Isa, const PER: usize, const FULL: usize, const Q6: bool>(m: &Mat, r: usize, x: &X, who: &[u32], out: *mut f32, ld: usize) {
    let (nb, size) = (m.nb, m.fmt.bytes());
    let ps: *mut Panel = PANELS.with(|p| { let mut p = p.borrow_mut(); while p.len() < nb { p.push(Panel { q: [0; S * 16], sc: [[0; 16]; 16], mn: [[0; 16]; 8], d: [0.0; 16], m: [0.0; 16] }) } p.as_mut_ptr() });
    let mut u: [U; 16] = [const { U { q: [0; S], sc: [0; 16], mn: [0; 16], d: 0.0, m: 0.0 } }; 16];
    for k in 0..nb { let p = &mut *ps.add(k);
        for i in 0..T::R { T::soon(m.b.as_ptr().wrapping_add((r + i + T::R) * m.stride() + k * size)); let u = &mut u[i]; T::open(m.fmt, m.b.as_ptr().add((r + i) * m.stride() + k * size), u); p.d[i] = u.d; p.m[i] = u.m; for g in 0..64 / PER { let s = u.sc[g] as i32; p.sc[g][i] = if T::NARROW { s & 0xffff | s << 16 } else { s } } for g in 0..32 / PER { p.mn[g][i] = u.mn[2 * g] as i32 & 0xffff | (u.mn[2 * g + 1] as i32) << 16 } }
        T::mix(&u[..T::R], p.q.as_mut_ptr());
    }
    let mut k = 0; while who.len() - k >= 8 && !T::NARROW { crowd::<T, PER, FULL, Q6, 8>(ps, nb, x, &who[k..k + 8], out.add(k * ld), ld); k += 8 }
    while who.len() - k >= 4 { crowd::<T, PER, FULL, Q6, 4>(ps, nb, x, &who[k..k + 4], out.add(k * ld), ld); k += 4 }
    if who.len() - k >= 2 { crowd::<T, PER, FULL, Q6, 2>(ps, nb, x, &who[k..k + 2], out.add(k * ld), ld); k += 2 }
    while k < who.len() { crowd::<T, PER, FULL, Q6, 1>(ps, nb, x, &who[k..k + 1], out.add(k * ld), ld); k += 1 }
}
#[inline(always)]
unsafe fn crowd<T: Isa, const PER: usize, const FULL: usize, const Q6: bool, const N: usize>(ps: *const Panel, nb: usize, x: &X, who: &[u32], out: *mut f32, ld: usize) {
    let mut y = [[0f32; 16]; N]; let mut c = 0; let full = if T::NARROW { FULL } else { PER };
    while c < nb { let n = (nb - c).min(8); let mut t = [[[0f32; 16]; 8]; N];
        for k in 0..n { let p = &*ps.add(c + k); let mut at = [0usize; N]; for i in 0..N { at[i] = who[i] as usize * nb + c + k }
            let mut xp = [std::ptr::null::<u8>(); N]; for i in 0..N { xp[i] = x.q.as_ptr().add(at[i] * S) as *const u8 }
            let mut sum = [T::zero(); N]; let mut g = 0;
            while g < 64 { let mut a = [T::zero(); N]; for h in g..g + full { let w = T::load(p.q.as_ptr().add(h * 4 * T::R)); for i in 0..N { a[i] = T::step(a[i], w, T::four(xp[i].add(4 * h))) } }
                let sc = T::load(p.sc[g / PER].as_ptr() as *const u8); for i in 0..N { sum[i] = T::empty(sum[i], a[i], T::times(sc, x.by.as_ptr().add(at[i] * 24 + 16 + g / 8))) } g += full }
            for i in 0..N { let s = if Q6 { x.s16.as_ptr().add(at[i] * 16) } else { x.s32.as_ptr().add(at[i] * 8) } as *const u8; let mut mn = T::zero(); for g in 0..32 / PER { mn = T::add(mn, T::madd(T::load(p.mn[g].as_ptr() as *const u8), T::four(s.add(4 * g)))) }
                T::real(p.d.as_ptr(), p.m.as_ptr(), *x.s.as_ptr().add(at[i]), sum[i], mn, t[i][k].as_mut_ptr()) }
        }
        for i in 0..N { let t = &t[i]; for r in 0..T::R { let u = [t[0][r] + t[4][r], t[1][r] + t[5][r], t[2][r] + t[6][r], t[3][r] + t[7][r]]; y[i][r] += (u[0] + u[2]) + (u[1] + u[3]) } }
        c += 8;
    }
    for i in 0..N { std::ptr::copy_nonoverlapping(y[i].as_ptr(), out.add(i * ld), T::R) }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx2,fma,f16c")] pub unsafe fn round(v: &[f32; S], top: &[f32; 8], q: &mut [i8; S], s: &mut f32, s16: &mut [i16; 16], s32: &mut [i16; 8], by: &mut [i16; 24]) { super::round(v, top, q, s, s16, s32, by) }
    #[target_feature(enable = "avx2,fma,f16c")] pub unsafe fn avx2(m: &Mat, a: usize, b: usize, x: &X, who: &[u32], out: *mut f32, ld: usize) { run::<Y<false>>(m, a, b, x, who, out, ld) }
    #[target_feature(enable = "avx2,fma,f16c,avxvnni")] pub unsafe fn vnni(m: &Mat, a: usize, b: usize, x: &X, who: &[u32], out: *mut f32, ld: usize) { run::<Y<true>>(m, a, b, x, who, out, ld) }
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")] pub unsafe fn avx512(m: &Mat, a: usize, b: usize, x: &X, who: &[u32], out: *mut f32, ld: usize) { run::<Z>(m, a, b, x, who, out, ld) }

    /// Which scale goes to which byte pair, for each run of 32 weights: one of eight, or two of eight, in 16 bits.
    static ONE: [[u8; 32]; 8] = { let mut t = [[0; 32]; 8]; let mut h = 0; while h < 8 { let mut i = 0; while i < 32 { t[h][i] = (2 * h + i % 2) as u8; i += 1 } h += 1 } t };
    static TWO: [[u8; 32]; 4] = { let mut t = [[0; 32]; 4]; let mut h = 0; while h < 4 { let mut i = 0; while i < 32 { t[h][i] = (4 * h + 2 * (i / 16) + i % 2) as u8; i += 1 } h += 1 } t };
    #[inline(always)] unsafe fn at(p: *const u8) -> __m256i { _mm256_loadu_si256(p as *const _) }
    /// The twelve bytes of scales and minimums, all at once: eight scales, then eight minimums, in 16 bits.
    #[inline(always)] unsafe fn split(b: *const u8) -> __m256i {
        let (x, y, z) = ((b as *const u32).read_unaligned(), (b.add(4) as *const u32).read_unaligned(), (b.add(8) as *const u32).read_unaligned()); let hi = |v: u32| (v >> 6 & 0x03030303) << 4;
        let v = _mm_set_epi32((z >> 4 & 0x0f0f0f0f | hi(y)) as i32, (y & 0x3f3f3f3f) as i32, (z & 0x0f0f0f0f | hi(x)) as i32, (x & 0x3f3f3f3f) as i32); _mm256_cvtepu8_epi16(v)
    }
    /// The scales, the minimums and the two real numbers of a block whose weights are 32 to a scale.
    #[inline(always)] unsafe fn scales(f: Fmt, b: *const u8, u: &mut U) {
        if f == Fmt::Q4 { let w = _mm_loadu_si128(b as *const _); _mm_store_si128(u.sc.as_mut_ptr() as *mut _, w); _mm_store_si128(u.mn.as_mut_ptr() as *mut _, _mm_slli_epi16(w, 3)); u.d = (b.add(16) as *const f32).read_unaligned(); u.m = u.d; return }
        (u.d, u.m) = halves(b); let w = split(b.add(4)); _mm_store_si128(u.sc.as_mut_ptr() as *mut _, _mm256_castsi256_si128(w)); _mm_store_si128(u.mn.as_mut_ptr() as *mut _, _mm256_extracti128_si256(w, 1));
    }
    #[inline(always)] unsafe fn soon(p: *const u8) { for i in 0..3 { _mm_prefetch(p.wrapping_add(64 * i) as *const i8, _MM_HINT_T0) } }
    /// The fifth bits of Q5_K: 32 bytes hold those of 256 weights.
    #[inline(always)] unsafe fn fifth(h: *const u8, u: &mut U) {
        let (h, m) = (at(h), _mm256_set1_epi8(16)); for (b, v) in [_mm256_slli_epi16(h, 4), _mm256_slli_epi16(h, 3), _mm256_slli_epi16(h, 2), _mm256_slli_epi16(h, 1), h, _mm256_srli_epi16(h, 1), _mm256_srli_epi16(h, 2), _mm256_srli_epi16(h, 3)].into_iter().enumerate() { let q = u.q.as_mut_ptr().add(32 * b); _mm256_store_si256(q as *mut _, _mm256_or_si256(at(q), _mm256_and_si256(v, m))) }
    }
    #[inline(always)] unsafe fn halves(b: *const u8) -> (f32, f32) { let v = _mm_cvtph_ps(_mm_cvtsi32_si128((b as *const i32).read_unaligned())); (_mm_cvtss_f32(v), _mm_cvtss_f32(_mm_movehdup_ps(v))) }
    #[inline(always)] unsafe fn sums(v: &[__m256i; 8]) -> [i32; 8] {
        let (a, b) = (_mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3])), _mm256_hadd_epi32(_mm256_hadd_epi32(v[4], v[5]), _mm256_hadd_epi32(v[6], v[7])));
        std::mem::transmute(_mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31)))
    }
    /// Eight rows of 256 bytes mixed by fours, each group `step` bytes from the last.
    #[inline(always)] unsafe fn mix(u: &[U], q: *mut u8, step: usize) {
        #[inline(always)] unsafe fn two(u: &[U], r: usize, h: usize) -> (__m256i, __m256i) { let (a, b) = (at(u[r].q.as_ptr().add(32 * h)), at(u[r + 1].q.as_ptr().add(32 * h))); (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b)) }
        #[inline(always)] unsafe fn four(a: __m256i, b: __m256i) -> (__m256i, __m256i) { (_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b)) }
        for h in 0..8 { let ((a0, a1), (b0, b1), (c0, c1), (d0, d1)) = (two(u, 0, h), two(u, 2, h), two(u, 4, h), two(u, 6, h)); let ((e0, e1), (e2, e3), (f0, f1), (f2, f3)) = (four(a0, b0), four(a1, b1), four(c0, d0), four(c1, d1));
            for (i, (e, f)) in [(e0, f0), (e1, f1), (e2, f2), (e3, f3)].into_iter().enumerate() { _mm256_storeu_si256(q.add((8 * h + i) * step) as *mut _, _mm256_permute2x128_si256(e, f, 0x20)); _mm256_storeu_si256(q.add((8 * h + i + 4) * step) as *mut _, _mm256_permute2x128_si256(e, f, 0x31)) } }
    }
    #[inline(always)] unsafe fn up(v: __m256) -> __m256 { _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(v), 0xd8)) }
    #[inline(always)] unsafe fn pair(a: __m128i, b: __m128i) -> __m256i { _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1) }
    /// The two real scales of up to eight blocks, sorted.
    #[inline(always)] unsafe fn reals(h: &[i32; 8]) -> (__m256, __m256) {
        let (a, b) = (_mm256_cvtph_ps(_mm_loadu_si128(h.as_ptr() as *const _)), _mm256_cvtph_ps(_mm_loadu_si128(h.as_ptr().add(4) as *const _))); (up(_mm256_shuffle_ps(a, b, 0x88)), up(_mm256_shuffle_ps(a, b, 0xdd)))
    }
    #[inline(always)] unsafe fn four(v: &[__m256i]) -> __m256i { _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3])) }
    /// What `eight` does, on what was counted for `n` blocks: `i` and `j` hold the sums of eight blocks, or of four.
    #[inline(always)] unsafe fn finish<B: Body>(h: &[i32; 8], s: *const f32, n: usize, i: &[__m256i; 8], j: &[__m128i; 8]) -> f32 {
        if n > 4 {
            let (d, m) = B::reals(h); let s = if n == 8 { _mm256_loadu_ps(s) } else { let mut t = [0f32; 8]; for k in 0..n { t[k] = *s.add(k) } _mm256_loadu_ps(t.as_ptr()) }; let (a, b) = (four(&i[..4]), four(&i[4..]));
            let i = _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31)); let j = four(&[pair(j[0], j[4]), pair(j[1], j[5]), pair(j[2], j[6]), pair(j[3], j[7])]);
            let t = _mm256_fmsub_ps(_mm256_mul_ps(d, s), _mm256_cvtepi32_ps(i), _mm256_mul_ps(_mm256_mul_ps(m, s), _mm256_cvtepi32_ps(j))); total(_mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1)))
        } else {
            let (d, m) = B::reals4(h); let mut t = [0f32; 4]; for k in 0..n { t[k] = *s.add(k) } let s = _mm_loadu_ps(t.as_ptr());
            let i = four(&i[..4]); let i = _mm_add_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1)); let j = _mm_hadd_epi32(_mm_hadd_epi32(j[0], j[1]), _mm_hadd_epi32(j[2], j[3]));
            total(_mm_fmsub_ps(_mm_mul_ps(d, s), _mm_cvtepi32_ps(i), _mm_mul_ps(_mm_mul_ps(m, s), _mm_cvtepi32_ps(j))))
        }
    }
    #[inline(always)] unsafe fn total(u: __m128) -> f32 { let u = _mm_add_ps(u, _mm_movehl_ps(u, u)); _mm_cvtss_f32(_mm_add_ss(u, _mm_movehdup_ps(u))) }
    /// The whole numbers of one block, in eight parts. (Not a closure: those do not always end up inside the function that may use the wide instructions.)
    trait Body { const SIZE: usize = 144;
        #[inline(always)] unsafe fn reals(h: &[i32; 8]) -> (__m256, __m256) { reals(h) }
        #[inline(always)] unsafe fn reals4(h: &[i32; 8]) -> (__m128, __m128) { let v = _mm256_cvtph_ps(_mm_loadu_si128(h.as_ptr() as *const _)); let (a, b) = (_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); (_mm_shuffle_ps(a, b, 0x88), _mm_shuffle_ps(a, b, 0xdd)) }
        unsafe fn block(b: *const u8, x: *const i8, w: __m256i) -> __m256i;
        /// What was counted, what the minimums take back, and the two real scales.
        #[inline(always)] unsafe fn whole(b: *const u8, x: At) -> (__m256i, __m128i, i32) { let w = split(b.add(4)); let sc = _mm_mullo_epi16(_mm256_castsi256_si128(w), _mm_loadu_si128(x.by32 as *const _)); (Self::block(b.add(16), x.q, _mm256_castsi128_si256(sc)), _mm_madd_epi16(_mm256_extracti128_si256(w, 1), _mm_loadu_si128(x.s32 as *const _)), (b as *const i32).read_unaligned()) } }
    struct Six;
    impl Body for Six { const SIZE: usize = 210;
        #[inline(always)] unsafe fn block(b: *const u8, x: *const i8, w: __m256i) -> __m256i {
            let (m, h, sc) = (_mm256_set1_epi8(15), _mm256_set1_epi8(48), [_mm256_permute2x128_si256(w, w, 0), _mm256_permute2x128_si256(w, w, 0x11)]); let mut a = _mm256_setzero_si256();
            for k in 0..2 { let (l, r, t, x) = (at(b.add(64 * k)), at(b.add(64 * k + 32)), at(b.add(128 + 32 * k)), x.add(128 * k) as *const u8);
                let q = [_mm256_or_si256(_mm256_and_si256(l, m), _mm256_and_si256(_mm256_slli_epi16(t, 4), h)), _mm256_or_si256(_mm256_and_si256(r, m), _mm256_and_si256(_mm256_slli_epi16(t, 2), h)), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l, 4), m), _mm256_and_si256(t, h)), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r, 4), m), _mm256_and_si256(_mm256_srli_epi16(t, 2), h))];
                for i in 0..4 { a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(q[i], at(x.add(32 * i))), _mm256_shuffle_epi8(sc[k], at(TWO[i].as_ptr())))) } }
            a
        }
        #[inline(always)] unsafe fn whole(b: *const u8, x: At) -> (__m256i, __m128i, i32) {
            let sc = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(192) as *const _)); let j = _mm256_slli_epi32(_mm256_madd_epi16(sc, at(x.s16 as *const u8)), 5); let d = (b.add(208) as *const u16).read_unaligned() as i32; (Self::block(b, x.q, _mm256_mullo_epi16(sc, at(x.by16 as *const u8))), _mm_add_epi32(_mm256_castsi256_si128(j), _mm256_extracti128_si256(j, 1)), d | d << 16)
        }
    }
    /// Q5_K: the fifth bits come first, two of them to each byte pair of weights.
    struct Five;
    impl Body for Five { const SIZE: usize = 176;
        #[inline(always)] unsafe fn block(b: *const u8, x: *const i8, w: __m256i) -> __m256i {
            let (m, f, sc, up) = (_mm256_set1_epi8(15), _mm256_set1_epi8(16), _mm256_permute2x128_si256(w, w, 0), at(b)); let mut a = _mm256_setzero_si256(); let two = [_mm256_slli_epi16(up, 4), _mm256_slli_epi16(up, 2), up, _mm256_srli_epi16(up, 2)];
            for h in 0..4 { let v = at(b.add(32 + 32 * h)); let l = _mm256_or_si256(_mm256_and_si256(v, m), _mm256_and_si256(two[h], f)); let t = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 4), m), _mm256_and_si256(_mm256_srli_epi16(two[h], 1), f));
                let l = _mm256_madd_epi16(_mm256_maddubs_epi16(l, at(x.add(64 * h) as *const u8)), _mm256_shuffle_epi8(sc, at(ONE[2 * h].as_ptr()))); let t = _mm256_madd_epi16(_mm256_maddubs_epi16(t, at(x.add(64 * h + 32) as *const u8)), _mm256_shuffle_epi8(sc, at(ONE[2 * h + 1].as_ptr()))); a = _mm256_add_epi32(a, _mm256_add_epi32(l, t)) }
            a
        }
    }
    /// Q4: the same weights as those of `B`, with a simpler head.
    struct Four<B>(std::marker::PhantomData<B>);
    impl<B: Body> Body for Four<B> { const SIZE: usize = 148;
        #[inline(always)] unsafe fn reals(h: &[i32; 8]) -> (__m256, __m256) { let d = _mm256_loadu_ps(h.as_ptr() as *const f32); (d, d) }
        #[inline(always)] unsafe fn reals4(h: &[i32; 8]) -> (__m128, __m128) { let d = _mm_loadu_ps(h.as_ptr() as *const f32); (d, d) }
        #[inline(always)] unsafe fn block(b: *const u8, x: *const i8, w: __m256i) -> __m256i { B::block(b, x, w) }
        #[inline(always)] unsafe fn whole(b: *const u8, x: At) -> (__m256i, __m128i, i32) { let sc = _mm_loadu_si128(b as *const _); (B::block(b.add(20), x.q, _mm256_castsi128_si256(_mm_mullo_epi16(sc, _mm_loadu_si128(x.by32 as *const _)))), _mm_slli_epi32(_mm_madd_epi16(sc, _mm_loadu_si128(x.s32 as *const _)), 3), (b.add(16) as *const i32).read_unaligned()) }
    }
    impl<const V: bool> Body for Y<V> {
        #[inline(always)] unsafe fn block(b: *const u8, x: *const i8, w: __m256i) -> __m256i {
            let (m, sc) = (_mm256_set1_epi8(15), _mm256_permute2x128_si256(w, w, 0)); let mut a = _mm256_setzero_si256();
            for h in 0..4 { let v = at(b.add(32 * h)); let (l, t) = (_mm256_and_si256(v, m), _mm256_and_si256(_mm256_srli_epi16(v, 4), m));
                let l = _mm256_madd_epi16(_mm256_maddubs_epi16(l, at(x.add(64 * h) as *const u8)), _mm256_shuffle_epi8(sc, at(ONE[2 * h].as_ptr()))); let t = _mm256_madd_epi16(_mm256_maddubs_epi16(t, at(x.add(64 * h + 32) as *const u8)), _mm256_shuffle_epi8(sc, at(ONE[2 * h + 1].as_ptr()))); a = _mm256_add_epi32(a, _mm256_add_epi32(l, t)) }
            a
        }
    }
    impl Body for Z {
        /// The low halves of 64 bytes are the weights 0 to 31 and 64 to 95, the high ones 32 to 63 and 96 to 127: the vector is taken in that order.
        #[inline(always)] unsafe fn block(b: *const u8, x: *const i8, w: __m256i) -> __m256i {
            let (m, sc) = (_mm512_set1_epi8(15), _mm512_castsi256_si512(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(w)))); let mut a = _mm512_setzero_si512(); let z = a;
            for h in 0..2 { let v = _mm512_loadu_si512(b.add(64 * h) as *const _); let x = x.add(128 * h) as *const u8; let (x0, x1) = (_mm512_inserti64x4(_mm512_castsi256_si512(at(x)), at(x.add(64)), 1), _mm512_inserti64x4(_mm512_castsi256_si512(at(x.add(32))), at(x.add(96)), 1)); let i = _mm512_add_epi32(_mm512_set1_epi32(4 * h as i32), _mm512_set_epi32(2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0));
                a = _mm512_dpwssd_epi32(a, _mm512_dpbusd_epi32(z, _mm512_and_si512(v, m), x0), _mm512_permutexvar_epi32(i, sc)); a = _mm512_dpwssd_epi32(a, _mm512_dpbusd_epi32(z, _mm512_and_si512(_mm512_srli_epi16(v, 4), m), x1), _mm512_permutexvar_epi32(_mm512_add_epi32(i, _mm512_set1_epi32(1)), sc)) }
            _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1))
        }
    }
    #[inline(always)] unsafe fn alone<B: Body>(p: *const u8, nb: usize, x: At, s: *const f32) -> f32 {
        let mut y = 0f32; let mut c = 0; while c < nb { let n = (nb - c).min(8); let mut h = [0i32; 8]; let (mut i, mut j) = ([_mm256_setzero_si256(); 8], [_mm_setzero_si128(); 8]);
            for k in 0..n { let b = p.add((c + k) * B::SIZE); soon(b.wrapping_add(2048)); (i[k], j[k], h[k]) = B::whole(b, x.go(c + k)) }
            y += finish::<B>(&h, s.add(c), n, &i, &j); c += 8 } y
    }
    /// 256 bits, with or without the 8-bit instructions.
    pub struct Y<const V: bool>;
    impl<const V: bool> Isa for Y<V> {
        const R: usize = 8; const NARROW: bool = !V; type Low = Self; type I = __m256i;
        #[inline(always)] unsafe fn zero() -> __m256i { _mm256_setzero_si256() }
        #[inline(always)] unsafe fn add(a: __m256i, b: __m256i) -> __m256i { _mm256_add_epi32(a, b) }
        #[inline(always)] unsafe fn load(p: *const u8) -> __m256i { at(p) }
        #[inline(always)] unsafe fn four(p: *const u8) -> __m256i { _mm256_set1_epi32((p as *const i32).read_unaligned()) }
        #[inline(always)] unsafe fn step(a: __m256i, w: __m256i, x: __m256i) -> __m256i { if V { _mm256_dpbusd_avx_epi32(a, w, x) } else { _mm256_add_epi16(a, _mm256_maddubs_epi16(w, x)) } }
        #[inline(always)] unsafe fn empty(t: __m256i, a: __m256i, sc: __m256i) -> __m256i { _mm256_add_epi32(t, if V { _mm256_mullo_epi32(a, sc) } else { _mm256_madd_epi16(a, sc) }) }
        #[inline(always)] unsafe fn times(sc: __m256i, by: *const i16) -> __m256i { if V { _mm256_madd_epi16(sc, _mm256_set1_epi32(*by as i32)) } else { _mm256_mullo_epi16(sc, _mm256_set1_epi16(*by)) } }
        #[inline(always)] unsafe fn madd(a: __m256i, b: __m256i) -> __m256i { _mm256_madd_epi16(a, b) }
        #[inline(always)] unsafe fn dot<const Q6: bool>(u: &U, x: At) -> __m256i {
            let mut a = _mm256_setzero_si256(); let half = |k: usize| _mm256_broadcastsi128_si256(_mm_mullo_epi16(_mm_load_si128(u.sc.as_ptr().add(k) as *const _), _mm_loadu_si128(if Q6 { x.by16.add(k) } else { x.by32 } as *const _))); let s = half(0); let t = if Q6 { half(8) } else { s };
            for h in 0..8 { let sc = if Q6 { _mm256_shuffle_epi8(if h < 4 { s } else { t }, at(TWO[h % 4].as_ptr())) } else { _mm256_shuffle_epi8(s, at(ONE[h].as_ptr())) };
                a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(at(u.q.as_ptr().add(32 * h)), at(x.q.add(32 * h) as *const u8)), sc)) }
            a
        }
        #[inline(always)] unsafe fn mins<const Q6: bool>(u: &U, x: At) -> __m256i { if Q6 { _mm256_madd_epi16(at(u.mn.as_ptr() as *const u8), at(x.s16 as *const u8)) } else { _mm256_zextsi128_si256(_mm_madd_epi16(_mm_load_si128(u.mn.as_ptr() as *const _), _mm_loadu_si128(x.s32 as *const _))) } }
        #[inline(always)] unsafe fn alone(f: Fmt, p: *const u8, nb: usize, x: At, s: *const f32) -> Option<f32> {
            match f { Fmt::Q4K => Some(alone::<Self>(p, nb, x, s)), Fmt::Q4 => Some(alone::<Four<Self>>(p, nb, x, s)), Fmt::Q5K => Some(alone::<Five>(p, nb, x, s)), Fmt::Q6K => Some(alone::<Six>(p, nb, x, s)), _ => None }
        }
        #[inline(always)] unsafe fn sums(v: &[__m256i; 8]) -> [i32; 8] { sums(v) }
        #[inline(always)] unsafe fn real(d: *const f32, m: *const f32, s: f32, i: __m256i, j: __m256i, t: *mut f32) { let s = _mm256_set1_ps(s); _mm256_storeu_ps(t, _mm256_fmsub_ps(_mm256_mul_ps(_mm256_loadu_ps(d), s), _mm256_cvtepi32_ps(i), _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(m), s), _mm256_cvtepi32_ps(j)))) }
        #[inline(always)] unsafe fn mix(u: &[U], q: *mut u8) { mix(u, q, 32) }
        #[inline(always)] unsafe fn open(f: Fmt, b: *const u8, u: &mut U) {
            if f.per() == 16 { return unpack(f, std::slice::from_raw_parts(b, f.bytes()), u) }
            scales(f, b, u); let (m, l) = (_mm256_set1_epi8(15), b.add(f.bytes() - 128));
            for h in 0..4 { let v = at(l.add(32 * h)); _mm256_store_si256(u.q.as_mut_ptr().add(64 * h) as *mut _, _mm256_and_si256(v, m)); _mm256_store_si256(u.q.as_mut_ptr().add(64 * h + 32) as *mut _, _mm256_and_si256(_mm256_srli_epi16(v, 4), m)) }
            if f == Fmt::Q5K { fifth(b.add(16), u) }
        }
        #[inline(always)] unsafe fn soon(p: *const u8) { soon(p) }
    }
    pub struct Z;
    impl Isa for Z {
        const R: usize = 16; const NARROW: bool = false; type Low = Y<false>; type I = __m512i;
        #[inline(always)] unsafe fn zero() -> __m512i { _mm512_setzero_si512() }
        #[inline(always)] unsafe fn add(a: __m512i, b: __m512i) -> __m512i { _mm512_add_epi32(a, b) }
        #[inline(always)] unsafe fn load(p: *const u8) -> __m512i { _mm512_loadu_si512(p as *const _) }
        #[inline(always)] unsafe fn four(p: *const u8) -> __m512i { _mm512_set1_epi32((p as *const i32).read_unaligned()) }
        #[inline(always)] unsafe fn step(a: __m512i, w: __m512i, x: __m512i) -> __m512i { _mm512_dpbusd_epi32(a, w, x) }
        #[inline(always)] unsafe fn empty(t: __m512i, a: __m512i, sc: __m512i) -> __m512i { _mm512_add_epi32(t, _mm512_mullo_epi32(a, sc)) }
        #[inline(always)] unsafe fn times(sc: __m512i, by: *const i16) -> __m512i { _mm512_madd_epi16(sc, _mm512_set1_epi32(*by as i32)) }
        #[inline(always)] unsafe fn madd(a: __m512i, b: __m512i) -> __m512i { _mm512_madd_epi16(a, b) }
        /// Four products of bytes fit in 16 bits here, so the scale is multiplied in by the 16-bit half of the same instructions.
        #[inline(always)] unsafe fn dot<const Q6: bool>(u: &U, x: At) -> __m512i {
            let mut a = _mm512_setzero_si512(); let s = if Q6 { _mm512_cvtepu16_epi32(_mm256_mullo_epi16(_mm256_load_si256(u.sc.as_ptr() as *const _), at(x.by16 as *const u8))) } else { _mm512_castsi256_si512(_mm256_cvtepu16_epi32(_mm_mullo_epi16(_mm_load_si128(u.sc.as_ptr() as *const _), _mm_loadu_si128(x.by32 as *const _)))) };
            for h in 0..4i32 { let i = if Q6 { _mm512_add_epi32(_mm512_set1_epi32(4 * h), _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0)) } else { _mm512_add_epi32(_mm512_set1_epi32(2 * h), _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0)) };
                let d = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(u.q.as_ptr().add(64 * h as usize) as *const _), _mm512_loadu_si512(x.q.add(64 * h as usize) as *const _)); a = _mm512_dpwssd_epi32(a, d, _mm512_permutexvar_epi32(i, s)) }
            a
        }
        #[inline(always)] unsafe fn mins<const Q6: bool>(u: &U, x: At) -> __m512i { _mm512_zextsi256_si512(<Y<false> as Isa>::mins::<Q6>(u, x)) }
        #[inline(always)] unsafe fn alone(f: Fmt, p: *const u8, nb: usize, x: At, s: *const f32) -> Option<f32> {
            match f { Fmt::Q4K => Some(alone::<Self>(p, nb, x, s)), Fmt::Q4 => Some(alone::<Four<Self>>(p, nb, x, s)), Fmt::Q5K => Some(alone::<Five>(p, nb, x, s)), Fmt::Q6K => Some(alone::<Six>(p, nb, x, s)), _ => None }
        }
        #[inline(always)] unsafe fn sums(v: &[__m512i; 8]) -> [i32; 8] { let mut w = [_mm256_setzero_si256(); 8]; for i in 0..8 { w[i] = _mm256_add_epi32(_mm512_castsi512_si256(v[i]), _mm512_extracti64x4_epi64(v[i], 1)) } sums(&w) }
        #[inline(always)] unsafe fn real(d: *const f32, m: *const f32, s: f32, i: __m512i, j: __m512i, t: *mut f32) { let s = _mm512_set1_ps(s); _mm512_storeu_ps(t, _mm512_fmsub_ps(_mm512_mul_ps(_mm512_loadu_ps(d), s), _mm512_cvtepi32_ps(i), _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(m), s), _mm512_cvtepi32_ps(j)))) }
        #[inline(always)] unsafe fn mix(u: &[U], q: *mut u8) { mix(&u[..8], q, 64); mix(&u[8..], q.add(32), 64) }
        #[inline(always)] unsafe fn open(f: Fmt, b: *const u8, u: &mut U) {
            if !matches!(f, Fmt::Q4K | Fmt::Q4) { return <Y<false> as Isa>::open(f, b, u) }
            scales(f, b, u); let b = b.add(f.bytes() - 128); let m = _mm512_set1_epi8(15);
            for h in 0..2 { let v = _mm512_loadu_si512(b.add(64 * h) as *const _); let (l, t) = (_mm512_and_si512(v, m), _mm512_and_si512(_mm512_srli_epi16(v, 4), m)); let q = u.q.as_mut_ptr().add(128 * h); _mm512_store_si512(q as *mut _, _mm512_shuffle_i64x2(l, t, 0x44)); _mm512_store_si512(q.add(64) as *mut _, _mm512_shuffle_i64x2(l, t, 0xee)) }
        }
        #[inline(always)] unsafe fn soon(p: *const u8) { soon(p) }
    }
}
#[cfg(target_arch = "aarch64")]
mod arm {
    use super::*;
    use std::arch::{aarch64::*, asm};
    #[target_feature(enable = "neon,dotprod")] pub unsafe fn dot(m: &Mat, a: usize, b: usize, x: &X, who: &[u32], out: *mut f32, ld: usize) { run::<N>(m, a, b, x, who, out, ld) }
    /// The instruction itself: Rust does not have its name in the stable library yet.
    #[inline(always)] unsafe fn sdot(mut a: int32x4_t, w: int32x4_t, x: int32x4_t) -> int32x4_t { asm!("sdot {a:v}.4s, {w:v}.16b, {x:v}.16b", a = inout(vreg) a, w = in(vreg) w, x = in(vreg) x, options(pure, nomem, nostack, preserves_flags)); a }
    pub struct N;
    impl Isa for N {
        const R: usize = 4; const NARROW: bool = false; type Low = Self; type I = int32x4_t;
        #[inline(always)] unsafe fn zero() -> int32x4_t { vdupq_n_s32(0) }
        #[inline(always)] unsafe fn add(a: int32x4_t, b: int32x4_t) -> int32x4_t { vaddq_s32(a, b) }
        #[inline(always)] unsafe fn load(p: *const u8) -> int32x4_t { vreinterpretq_s32_u8(vld1q_u8(p)) }
        #[inline(always)] unsafe fn four(p: *const u8) -> int32x4_t { vdupq_n_s32((p as *const i32).read_unaligned()) }
        #[inline(always)] unsafe fn step(a: int32x4_t, w: int32x4_t, x: int32x4_t) -> int32x4_t { sdot(a, w, x) }
        #[inline(always)] unsafe fn empty(t: int32x4_t, a: int32x4_t, sc: int32x4_t) -> int32x4_t { vmlaq_s32(t, a, sc) }
        #[inline(always)] unsafe fn times(sc: int32x4_t, by: *const i16) -> int32x4_t { vmulq_n_s32(sc, *by as i32) }
        #[inline(always)] unsafe fn madd(a: int32x4_t, b: int32x4_t) -> int32x4_t { let (a, b) = (vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b)); vpaddq_s32(vmull_s16(vget_low_s16(a), vget_low_s16(b)), vmull_high_s16(a, b)) }
        #[inline(always)] unsafe fn dot<const Q6: bool>(u: &U, at: At) -> int32x4_t { let x = at.q;
            #[inline(always)] unsafe fn d(a: int32x4_t, u: &U, x: *const i8, h: usize) -> int32x4_t { sdot(a, vreinterpretq_s32_u8(vld1q_u8(u.q.as_ptr().add(16 * h))), vreinterpretq_s32_s8(vld1q_s8(x.add(16 * h)))) }
            #[inline(always)] unsafe fn e<const Q6: bool>(u: &U, x: *const i8, j: usize, i: usize) -> int32x4_t { let z = vdupq_n_s32(0); if Q6 { d(z, u, x, 4 * j + i) } else { d(d(z, u, x, 8 * j + 2 * i), u, x, 8 * j + 2 * i + 1) } }
            let mut a = [vdupq_n_s32(0); 4]; for j in 0..if Q6 { 4 } else { 2 } { let s = vmull_s16(vld1_s16(u.sc.as_ptr().add(4 * j)), vld1_s16(if Q6 { at.by16 } else { at.by32 }.add(4 * j))); a[0] = vmlaq_laneq_s32::<0>(a[0], e::<Q6>(u, x, j, 0), s); a[1] = vmlaq_laneq_s32::<1>(a[1], e::<Q6>(u, x, j, 1), s); a[2] = vmlaq_laneq_s32::<2>(a[2], e::<Q6>(u, x, j, 2), s); a[3] = vmlaq_laneq_s32::<3>(a[3], e::<Q6>(u, x, j, 3), s) }
            vaddq_s32(vaddq_s32(a[0], a[1]), vaddq_s32(a[2], a[3]))
        }
        #[inline(always)] unsafe fn open(f: Fmt, b: *const u8, u: &mut U) {
            let m = vdupq_n_u8(15); if matches!(f, Fmt::Q4K | Fmt::Q4) { let l = b.add(f.bytes() - 128); for h in 0..8 { let v = vld1q_u8(l.add(16 * h)); let q = u.q.as_mut_ptr().add(64 * (h / 2) + 16 * (h % 2)); vst1q_u8(q, vandq_u8(v, m)); vst1q_u8(q.add(32), vshrq_n_u8::<4>(v)) } }
            if f == Fmt::Q4 { let w = vld1q_s16(b as *const i16); vst1q_s16(u.sc.as_mut_ptr(), w); vst1q_s16(u.mn.as_mut_ptr(), vshlq_n_s16::<3>(w)); u.d = (b.add(16) as *const f32).read_unaligned(); u.m = u.d; return }
            if f != Fmt::Q4K { return unpack(f, std::slice::from_raw_parts(b, f.bytes()), u) }
            asm!("ldr {t:h}, [{p}]", "ldr {v:h}, [{p}, #2]", "fcvt {t:s}, {t:h}", "fcvt {v:s}, {v:h}", p = in(reg) b, t = out(vreg) u.d, v = out(vreg) u.m, options(readonly, nostack, preserves_flags));
            // the twelve bytes of scales and minimums, all at once
            let v = vld1_u8(b.add(4)); let z = vcreate_u8((b.add(12) as *const u32).read_unaligned() as u64); let hi = vshl_n_u8::<4>(vshr_n_u8::<6>(v)); let lo = vand_u8(v, vdup_n_u8(63)); let (zl, zh) = (vand_u8(z, vdup_n_u8(15)), vshr_n_u8::<4>(z));
            #[inline(always)] unsafe fn two(a: uint8x8_t, b: uint8x8_t) -> uint16x8_t { vmovl_u8(vreinterpret_u8_u32(vzip1_u32(vreinterpret_u32_u8(a), vreinterpret_u32_u8(b)))) }
            #[inline(always)] unsafe fn second(a: uint8x8_t) -> uint8x8_t { vreinterpret_u8_u32(vdup_lane_u32::<1>(vreinterpret_u32_u8(a))) }
            vst1q_u16(u.sc.as_mut_ptr() as *mut u16, two(lo, vorr_u8(zl, hi))); vst1q_u16(u.mn.as_mut_ptr() as *mut u16, two(second(lo), vorr_u8(zh, second(hi))));
        }
        #[inline(always)] unsafe fn soon(p: *const u8) { asm!("prfm pldl1keep, [{0}]", "prfm pldl1keep, [{0}, #64]", "prfm pldl1keep, [{0}, #128]", in(reg) p, options(nostack, preserves_flags)) }
        #[inline(always)] unsafe fn mins<const Q6: bool>(u: &U, x: At) -> int32x4_t { let mut a = vdupq_n_s32(0); for h in 0..if Q6 { 2 } else { 1 } { let (m, s) = (vld1q_s16(u.mn.as_ptr().add(8 * h)), vld1q_s16(if Q6 { x.s16.add(8 * h) } else { x.s32 })); a = vmlal_high_s16(vmlal_s16(a, vget_low_s16(m), vget_low_s16(s)), m, s) } a }
        #[inline(always)] unsafe fn sums(v: &[int32x4_t; 8]) -> [i32; 8] { let mut o = [0; 8]; for i in 0..2 { vst1q_s32(o.as_mut_ptr().add(4 * i), vpaddq_s32(vpaddq_s32(v[4 * i], v[4 * i + 1]), vpaddq_s32(v[4 * i + 2], v[4 * i + 3]))) } o }
        #[inline(always)] unsafe fn real(d: *const f32, m: *const f32, s: f32, i: int32x4_t, j: int32x4_t, t: *mut f32) { let s = vdupq_n_f32(s); let p = vmulq_f32(vmulq_f32(vld1q_f32(m), s), vcvtq_f32_s32(j)); vst1q_f32(t, vfmaq_f32(vnegq_f32(p), vmulq_f32(vld1q_f32(d), s), vcvtq_f32_s32(i))) }
        #[inline(always)] unsafe fn mix(u: &[U], q: *mut u8) { for h in 0..16 { let mut l = [vdupq_n_u32(0); 4]; for r in 0..4 { l[r] = vreinterpretq_u32_u8(vld1q_u8(u[r].q.as_ptr().add(16 * h))) } vst4q_u32(q.add(64 * h) as *mut u32, uint32x4x4_t(l[0], l[1], l[2], l[3])) } }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Random bytes are valid blocks in every format; only the two real scales have to make sense.
    fn noise(f: Fmt, rows: usize, nb: usize, r: &mut Rng) -> Vec<u8> {
        let mut b: Vec<u8> = (0..rows * nb * f.bytes()).map(|_| r.next() as u8).collect(); for c in b.chunks_exact_mut(f.bytes()) { let at = if f == Fmt::Q6K { 208 } else { 0 }; for i in 0..2 { if f == Fmt::Q6K && i == 1 { break } c[at + 2 * i..at + 2 * i + 2].copy_from_slice(&f32_to_f16(((r.uniform() - 0.3) * 0.01) as f32).to_le_bytes()) } } b
    }
    #[test]
    fn every_way_gives_the_same_bits() {
        let mut r = Rng::new(3);
        for f in [Fmt::Q4K, Fmt::Q5K, Fmt::Q6K, Fmt::Q7] { for nb in [1, 3, 8, 11] {
            let (rows, n) = (37, 21); let real: Vec<f32> = (0..rows * nb * S).map(|i| r.normal() as f32 * if i % 50 == 0 { 0.4 } else { 0.05 }).collect(); let b = if f == Fmt::Q7 { pack(&real, nb * S) } else { noise(f, rows, nb, &mut r) }; let m = Mat::new(f, rows, nb * S, &b); let v: Vec<f32> = (0..n * nb * S).map(|i| if i / S == 4 { 0.0 } else { r.normal() as f32 * if i % 1201 == 7 { 900.0 } else if i % 97 == 0 { 9.0 } else { 1.0 } }).collect();
            let mut want: Vec<f32> = vec![];
            for k in kinds() {
                let mut x = X::default(); x.set(k, &v, n, nb * S); let who: Vec<u32> = (0..n as u32).rev().collect(); let mut y = vec![f32::NAN; n * 40]; m.mul(k, 0, rows, &x, &who, &mut y, 40);
                let y: Vec<f32> = (0..n).rev().flat_map(|i| y[i * 40..i * 40 + rows].to_vec()).collect(); if want.is_empty() { want = y } else { assert!(want.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()), "{k:?} {f:?} {nb}") }
                // alone, or by three, and only some of the rows
                for by in [1, 3] { for who in (0..n as u32).collect::<Vec<_>>().chunks(by) { let mut y = vec![0f32; by * rows]; m.mul(k, 5, 30, &x, who, &mut y, rows); for (i, w) in who.iter().enumerate() { assert_eq!(y[i * rows..i * rows + 25], want[*w as usize * rows + 5..*w as usize * rows + 30], "{k:?} {f:?} by {by}") } } }
            }
            // against the weights in full, read by the other reader of these files
            let c = nb * S; let mut row = vec![0f32; c]; m.row(7, &mut row); let w = if f == Fmt::Q7 { assert!(row.iter().zip(&real[7 * c..]).all(|(a, b)| (a - b).abs() < 0.02)); real } else { gguf::unpack(match f { Fmt::Q4K => "Q4_K", Fmt::Q5K => "Q5_K", _ => "Q6_K" }, &b).unwrap() }; if f != Fmt::Q7 { assert_eq!(row, w[7 * c..8 * c]) }
            for i in 0..n { for k in 0..rows { let (a, b) = (&v[i * c..i * c + c], &w[k * c..k * c + c]); let full: f64 = a.iter().zip(b).map(|(a, b)| *a as f64 * *b as f64).sum(); let size = (a.iter().map(|x| (x * x) as f64).sum::<f64>() * b.iter().map(|x| (x * x) as f64).sum::<f64>()).sqrt(); assert!((want[i * rows + k] as f64 - full).abs() <= 0.02 * size + 1e-9, "{f:?} {} {full} {size}", want[i * rows + k]) } }
        } }
    }
    /// Rows that end inside a block, in 7 bits and from a file in Q4_0: the same as the weights in full, whatever the processor.
    #[test]
    fn rows_that_end_inside_a_block() {
        let mut r = Rng::new(4); let (rows, cols, n) = (35, 2 * S + 96, 9); let mut file: Vec<u8> = (0..rows * cols / 32 * 18).map(|_| r.next() as u8).collect(); for c in file.chunks_exact_mut(18) { c[..2].copy_from_slice(&f32_to_f16(((r.uniform() - 0.5) * 0.01) as f32).to_le_bytes()) }
        let real = gguf::unpack("Q4_0", &file).unwrap(); let v: Vec<f32> = (0..n * cols).map(|i| r.normal() as f32 * if i % 701 == 5 { 700.0 } else { 1.0 }).collect(); let turned: Vec<f32> = (0..rows).rev().flat_map(|k| real[k * cols..(k + 1) * cols].to_vec()).collect();
        for (f, b, near) in [(Fmt::Q4, four(&file, rows, cols, |k| rows - 1 - k), 6e-5), (Fmt::Q7, pack(&turned, cols), 6e-4)] { let m = Mat::new(f, rows, cols.next_multiple_of(S), &b); let mut want: Vec<f32> = vec![];
            for k in 0..rows { let mut row = vec![0f32; cols]; m.row(k, &mut row); for (a, b) in row.iter().zip(&turned[k * cols..]) { assert!((a - b).abs() <= near, "{f:?} {a} {b}") } }
            for k in kinds() { let mut x = X::default(); x.set(k, &v, n, cols); let mut y = vec![0f32; n * rows]; m.mul(k, 0, rows, &x, &(0..n as u32).collect::<Vec<_>>(), &mut y, rows); if want.is_empty() { want = y.clone() } assert!(want.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()), "{k:?} {f:?}");
                for i in 0..n { let mut one = vec![0f32; rows]; m.mul(k, 0, rows, &x, &[i as u32], &mut one, rows); assert_eq!(one, want[i * rows..(i + 1) * rows], "{k:?} {f:?} alone") } }
            for i in 0..n { for k in 0..rows { let (a, b) = (&v[i * cols..(i + 1) * cols], &turned[k * cols..(k + 1) * cols]); let full: f64 = a.iter().zip(b).map(|(a, b)| *a as f64 * *b as f64).sum(); let size = (a.iter().map(|x| (x * x) as f64).sum::<f64>() * b.iter().map(|x| (x * x) as f64).sum::<f64>()).sqrt(); assert!((want[i * rows + k] as f64 - full).abs() <= 0.01 * size, "{f:?} {} {full}", want[i * rows + k]) } }
        }
    }
}
