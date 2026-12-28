//! Answering from 8-bit weights. Each matrix is kept as bytes, 64 weights to a scale, and each vector it meets is
//! rounded the same way: a quarter of the memory to read for each word, and that is what an answer waits for.
//! Learning still uses the weights in full.
use crate::util::*;

pub const B: usize = 64;

/// A matrix of `rows` x `cols` in bytes. `off` takes back what the +128 on the other side adds.
pub struct Q8 { pub rows: usize, pub cols: usize, blocks: usize, w: Vec<i8>, s: Vec<f32>, off: Vec<f32> }

/// Vectors rounded to bytes: value = (u - 128) * scale of its block.
#[derive(Default)]
pub struct X8 { u: Vec<u8>, s: Vec<f32> }

fn top(x: &[f32]) -> f32 { x.iter().fold(0f32, |m, v| m.max(v.abs())) }

impl Q8 {
    pub fn new(f: &[f32], rows: usize, cols: usize) -> Q8 {
        assert_eq!(f.len(), rows * cols); let blocks = cols.div_ceil(B);
        let mut q = Q8 { rows, cols, blocks, w: vec![0; rows * blocks * B], s: vec![0.0; rows * blocks], off: vec![0.0; rows * blocks] };
        let (pw, ps, po) = (q.w.as_mut_ptr() as usize, SPtr(q.s.as_mut_ptr()), SPtr(q.off.as_mut_ptr()));
        prows(rows, 64, |a, b| for r in a..b {
            // SAFETY: each row is written by one thread only
            let w = unsafe { std::slice::from_raw_parts_mut((pw as *mut i8).add(r * blocks * B), blocks * B) }; let (s, o) = unsafe { (ps.slice(r * blocks, blocks), po.slice(r * blocks, blocks)) };
            for (k, x) in f[r * cols..(r + 1) * cols].chunks(B).enumerate() {
                let m = top(x); if m == 0.0 { continue } let (sc, inv) = (m / 127.0, 127.0 / m); let mut sum = 0i32;
                for (d, v) in w[k * B..].iter_mut().zip(x) { *d = (v * inv).round() as i8; sum += *d as i32 } s[k] = sc; o[k] = -128.0 * sum as f32 * sc;
            }
        });
        q
    }
    pub fn bytes(&self) -> usize { self.w.len() + 8 * self.s.len() }
    /// One row, back as numbers: how a word is looked up.
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let w = &self.w[r * self.blocks * B..]; for (j, o) in out[..self.cols].iter_mut().enumerate() { *o = w[j] as f32 * self.s[r * self.blocks + j / B] }
    }
    /// y (n x rows) = x (n x cols) * the matrix, turned.
    pub fn mul(&self, x: &[f32], n: usize, y: &mut [f32], t: &mut X8) { self.mul_at(0, self.rows, x, n, y, t) }
    /// The same with `rows` rows from `r0` on: one expert out of a stack of them.
    pub fn mul_at(&self, r0: usize, rows: usize, x: &[f32], n: usize, y: &mut [f32], t: &mut X8) {
        let nb = self.blocks; assert!(r0 + rows <= self.rows && x.len() >= n * self.cols && y.len() >= n * rows); t.u.clear(); t.u.resize(n * nb * B, 128); t.s.clear(); t.s.resize(n * nb, 0.0);
        for i in 0..n { for (k, v) in x[i * self.cols..(i + 1) * self.cols].chunks(B).enumerate() {
            let m = top(v); if m == 0.0 { continue } let inv = 127.0 / m; t.s[i * nb + k] = m / 127.0;
            for (d, v) in t.u[(i * nb + k) * B..].iter_mut().zip(v) { *d = ((v * inv + 128.5) as i32) as u8 } // never below 1: the cut is a floor
        } }
        let t = &*t; let py = SPtr(y.as_mut_ptr()); let kind = kind();
        let part = |a: usize, b: usize| for r in a..b {
            let k = r0 + r; let (w, s, o) = (&self.w[k * nb * B..(k + 1) * nb * B], &self.s[k * nb..(k + 1) * nb], &self.off[k * nb..(k + 1) * nb]);
            for i in 0..n { let v = dot(kind, &t.u[i * nb * B..(i + 1) * nb * B], &t.s[i * nb..(i + 1) * nb], w, s, o); unsafe { *py.p().add(i * rows + r) = v } }
        };
        if n * rows * self.cols < 1 << 16 { part(0, rows) } else { prows(rows, (rows / 64).max((1 << 14) / (n * self.cols)).max(1), part) }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind { Plain, #[cfg(target_arch = "x86_64")] Avx2, #[cfg(target_arch = "x86_64")] Vnni, #[cfg(target_arch = "x86_64")] Vnni512, #[cfg(target_arch = "aarch64")] Neon, #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))] Wasm }
#[cfg(target_arch = "x86_64")]
pub fn kind() -> Kind {
    use std::sync::OnceLock; static K: OnceLock<Kind> = OnceLock::new();
    *K.get_or_init(|| if is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512f") { Kind::Vnni512 } else if is_x86_feature_detected!("avxvnni") && is_x86_feature_detected!("fma") { Kind::Vnni } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") { Kind::Avx2 } else { Kind::Plain })
}
#[cfg(target_arch = "aarch64")] pub fn kind() -> Kind { Kind::Neon }
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))] pub fn kind() -> Kind { Kind::Wasm }
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))] pub fn kind() -> Kind { Kind::Plain }

#[inline(always)]
fn dot(k: Kind, u: &[u8], us: &[f32], w: &[i8], ws: &[f32], off: &[f32]) -> f32 {
    debug_assert!(u.len() == us.len() * B && w.len() == u.len() && ws.len() == us.len() && off.len() == us.len());
    // SAFETY: the kind was checked on this processor, and the lengths above are whole blocks
    match k {
        #[cfg(target_arch = "x86_64")] Kind::Vnni512 => unsafe { x86::vnni512(u, us, w, ws, off) },
        #[cfg(target_arch = "x86_64")] Kind::Vnni => unsafe { x86::vnni(u, us, w, ws, off) },
        #[cfg(target_arch = "x86_64")] Kind::Avx2 => unsafe { x86::avx2(u, us, w, ws, off) },
        #[cfg(target_arch = "aarch64")] Kind::Neon => unsafe { neon(u, us, w, ws) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))] Kind::Wasm => unsafe { wasm(u, us, w, ws) },
        Kind::Plain => plain(u, us, w, ws, off),
    }
}
fn plain(u: &[u8], us: &[f32], w: &[i8], ws: &[f32], off: &[f32]) -> f32 {
    (0..us.len()).map(|b| { let s: i32 = u[b * B..(b + 1) * B].iter().zip(&w[b * B..(b + 1) * B]).map(|(a, c)| *a as i32 * *c as i32).sum(); us[b] * (s as f32 * ws[b] + off[b]) }).sum()
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::B;
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx512f,avx512vnni")]
    pub unsafe fn vnni512(u: &[u8], us: &[f32], w: &[i8], ws: &[f32], off: &[f32]) -> f32 {
        let (mut a, mut o) = (_mm512_setzero_ps(), 0f32);
        for b in 0..us.len() {
            let d = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_loadu_si512(u.as_ptr().add(b * B) as *const _), _mm512_loadu_si512(w.as_ptr().add(b * B) as *const _));
            let s = *us.get_unchecked(b); a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), _mm512_set1_ps(s * *ws.get_unchecked(b)), a); o += s * *off.get_unchecked(b);
        }
        _mm512_reduce_add_ps(a) + o
    }
    #[target_feature(enable = "avx2")]
    unsafe fn hsum(a: __m256) -> f32 { let x = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1)); let x = _mm_add_ps(x, _mm_movehl_ps(x, x)); _mm_cvtss_f32(_mm_add_ss(x, _mm_shuffle_ps(x, x, 1))) }
    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub unsafe fn vnni(u: &[u8], us: &[f32], w: &[i8], ws: &[f32], off: &[f32]) -> f32 {
        let (mut a, mut o) = (_mm256_setzero_ps(), 0f32);
        for b in 0..us.len() {
            let (p, q) = (u.as_ptr().add(b * B), w.as_ptr().add(b * B)); let mut d = _mm256_setzero_si256();
            for h in 0..2 { d = _mm256_dpbusd_avx_epi32(d, _mm256_loadu_si256(p.add(h * 32) as *const _), _mm256_loadu_si256(q.add(h * 32) as *const _)) }
            let s = *us.get_unchecked(b); a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(s * *ws.get_unchecked(b)), a); o += s * *off.get_unchecked(b);
        }
        hsum(a) + o
    }
    /// Without the 8-bit instructions: bytes meet as 16-bit numbers, with the signs moved to the weights so that no pair overflows.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn avx2(u: &[u8], us: &[f32], w: &[i8], ws: &[f32], _off: &[f32]) -> f32 {
        let (mut a, one, mid) = (_mm256_setzero_ps(), _mm256_set1_epi16(1), _mm256_set1_epi8(-128));
        for b in 0..us.len() {
            let (p, q) = (u.as_ptr().add(b * B), w.as_ptr().add(b * B)); let mut d = _mm256_setzero_si256();
            for h in 0..2 { let x = _mm256_xor_si256(_mm256_loadu_si256(p.add(h * 32) as *const _), mid); let y = _mm256_loadu_si256(q.add(h * 32) as *const _); d = _mm256_add_epi32(d, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(y, x)), one)) }
            a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(*us.get_unchecked(b) * *ws.get_unchecked(b)), a);
        }
        hsum(a)
    }
}
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon(u: &[u8], us: &[f32], w: &[i8], ws: &[f32]) -> f32 {
    use std::arch::aarch64::*; let (mut a, mid) = (vdupq_n_f32(0.0), vdupq_n_u8(128));
    for b in 0..us.len() { let mut d = vdupq_n_s32(0);
        for h in 0..4 { let x = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(u.as_ptr().add(b * B + h * 16)), mid)); let y = vld1q_s8(w.as_ptr().add(b * B + h * 16)); d = vpadalq_s16(d, vmull_s8(vget_low_s8(x), vget_low_s8(y))); d = vpadalq_s16(d, vmull_high_s8(x, y)) }
        a = vfmaq_n_f32(a, vcvtq_f32_s32(d), us[b] * ws[b]) }
    vaddvq_f32(a)
}

/// In the browser. Both sides stay within -127 and 127, so two products fit in 16 bits before they are widened.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn wasm(u: &[u8], us: &[f32], w: &[i8], ws: &[f32]) -> f32 {
    use std::arch::wasm32::*; let (mut a, mid) = (f32x4_splat(0.0), u8x16_splat(128));
    for b in 0..us.len() { let mut d = i32x4_splat(0);
        for h in 0..4 { let x = v128_xor(v128_load(u.as_ptr().add(b * B + h * 16) as *const v128), mid); let y = v128_load(w.as_ptr().add(b * B + h * 16) as *const v128);
            d = i32x4_add(d, i32x4_extadd_pairwise_i16x8(i16x8_add(i16x8_extmul_low_i8x16(x, y), i16x8_extmul_high_i8x16(x, y)))) }
        a = f32x4_add(a, f32x4_mul(f32x4_convert_i32x4(d), f32x4_splat(us[b] * ws[b]))) }
    f32x4_extract_lane::<0>(a) + f32x4_extract_lane::<1>(a) + f32x4_extract_lane::<2>(a) + f32x4_extract_lane::<3>(a)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_kind_gives_the_same_and_close_to_the_full_weights() {
        let mut r = Rng::new(5); let (rows, cols, n) = (70, 200, 3); let f: Vec<f32> = (0..rows * cols).map(|_| r.normal() as f32 * 0.1).collect(); let x: Vec<f32> = (0..n * cols).map(|_| r.normal() as f32).collect();
        let q = Q8::new(&f, rows, cols); let mut y = vec![0.0; n * rows]; let mut t = X8::default(); q.mul(&x, n, &mut y, &mut t);
        for i in 0..n { for k in 0..rows { let want: f32 = (0..cols).map(|j| x[i * cols + j] * f[k * cols + j]).sum(); assert!((y[i * rows + k] - want).abs() < 0.07, "{} for {want}", y[i * rows + k]);
            let nb = q.blocks; let (u, us, w, ws, o) = (&t.u[i * nb * B..(i + 1) * nb * B], &t.s[i * nb..(i + 1) * nb], &q.w[k * nb * B..(k + 1) * nb * B], &q.s[k * nb..(k + 1) * nb], &q.off[k * nb..(k + 1) * nb]); let p = plain(u, us, w, ws, o);
            assert!((p - y[i * rows + k]).abs() < 1e-4);
            #[cfg(target_arch = "x86_64")] unsafe { if is_x86_feature_detected!("avx2") { assert!((x86::avx2(u, us, w, ws, o) - p).abs() < 1e-4) } if is_x86_feature_detected!("avxvnni") { assert!((x86::vnni(u, us, w, ws, o) - p).abs() < 1e-4) } }
        } }
        let mut back = vec![0.0; cols]; q.row(7, &mut back); assert!(back.iter().zip(&f[7 * cols..]).all(|(a, b)| (a - b).abs() < 0.002));
    }
}
