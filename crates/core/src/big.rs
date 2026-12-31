//! Answering with a model that is larger than the memory it is given. Its matrices stay in the file (see `block.rs`), and of a
//! mixture of experts only the few that a word goes through are read. What was said before is kept in bytes.
//!
//! Nothing here depends on how many tokens are read at once: a prompt read whole, or word by word, gives the same bits.
use crate::{block::{self, Fmt, Kind, Mat, X}, config::Moe, delta, gguf, model::{Lin, Model, Tables}, safetensors::StFile, util::*, Res};
use std::sync::{Arc, Mutex};
#[cfg(not(target_arch = "wasm32"))] use crate::shelf::{self, Part, Shelf};

#[cfg(not(target_arch = "wasm32"))] use crate::crew::{each as each_job, rows};
#[cfg(target_arch = "wasm32")] use crate::util::{pfor as each_job, prows as rows};
#[cfg(not(target_arch = "wasm32"))] use crate::press::press as squeeze;
#[cfg(target_arch = "wasm32")] fn squeeze(_: Fmt, _: &[f32], _: usize) -> Vec<u8> { unreachable!() }

/// Where a matrix is: in the file, or in memory when its format there is not one the kernels read.
pub(crate) enum W { File { at: usize, from: usize, to: usize, fmt: Fmt, rows: usize, cols: usize }, Mem { b: Vec<u8>, fmt: Fmt, rows: usize, cols: usize }, None }
/// The last layers of a model and what comes after them, done by someone else: a graphics card that has no room for all of it.
pub trait Tail: Send + Sync {
    /// The first of these layers.
    fn from(&self) -> usize;
    /// Who does them, and the longest conversation they can hold, in tokens.
    fn name(&self) -> String;
    fn most(&self) -> usize;
    /// A new conversation.
    fn start(&self) -> Box<dyn Talk>;
}
/// What the last layers remember of one conversation.
pub trait Talk: Send + Sync {
    /// `n` tokens come out of the layers before as `x`, after the first `p0` of the conversation (what was there from `p0` on is
    /// forgotten): what may follow each of the last `last` of them.
    fn go(&mut self, x: &[f32], n: usize, p0: usize, last: usize) -> Res<Vec<f32>>;
}
pub struct Big { files: Arc<Vec<StFile>>, pub(crate) w: Vec<W>, pub(crate) kind: Kind, pub(crate) tail: Option<Arc<dyn Tail>>,
    /// The experts at hand, when the file is larger than the memory that is free.
    #[cfg(not(target_arch = "wasm32"))] pub(crate) shelf: Option<Mutex<Shelf>> }
/// The tokens of a layer sorted by expert. The places from `start[e]` to `start[e + 1]` are those of expert `e`: `who` they are, and its share in each.
struct Sorted { start: Vec<usize>, who: Vec<u32>, part: Vec<f32>, used: Vec<usize> }
/// What a conversation may take before the experts have to make room for it: some five thousand words of Qwen3-30B.
#[cfg(not(target_arch = "wasm32"))] const ROOM: usize = 256 << 20;
/// Keys and values in bytes, one list for each layer and head: a scale to each token, and for the keys, where the rounding shows most,
/// a small whole number to each 16 of them that says how much of it they need.
#[derive(Default)]
pub struct Said { k: Vec<Vec<i8>>, v: Vec<Vec<i8>>, ks: Vec<Vec<f32>>, vs: Vec<Vec<f32>>, kn: Vec<Vec<i16>>, /** keys in full, for a model that does not bring them to a common size: there a score is a small difference between large numbers, and bytes lose it */ kf: Vec<Vec<f32>>, /** and what the last layers keep, elsewhere */ far: Option<Box<dyn Talk>> }

wide! {
    fn norm(x: &[f32], w: &[f32], eps: f32, y: &mut [f32]) { let s = 1.0 / (vdot(x, x) / x.len() as f32 + eps).sqrt(); for ((y, x), w) in y.iter_mut().zip(x).zip(w) { *y = x * s * w } }
    fn turn(v: &mut [f32], c: &[f32], s: &[f32]) { let (a, b) = v.split_at_mut(c.len()); for i in 0..c.len() { let (x, y) = (a[i], b[i]); a[i] = x * c[i] - y * s[i]; b[i] = y * c[i] + x * s[i] } }
    fn add(x: &mut [f32], y: &[f32]) { for (x, y) in x.iter_mut().zip(y) { *x += y } }
    fn gate(x: &mut [f32], g: &[f32]) { for (x, g) in x.iter_mut().zip(g) { *x *= fsigmoid(*g) } }
    fn one(x: &[f32], w: &[f32]) -> f32 { fsigmoid(vdot(x, w)) }
    fn more(x: &mut [f32], y: &[f32], p: f32) { for (x, y) in x.iter_mut().zip(y) { *x += p * y } }
    fn swiglu(g: &mut [f32], u: &[f32]) { for (g, u) in g.iter_mut().zip(u) { *g = *g * fsigmoid(*g) * u } }
    /// To bytes, with one scale.
    fn small(x: &[f32], o: &mut [i8]) -> f32 { let m = vmax(x).max(-x.iter().fold(0f32, |a, b| if *b < a { *b } else { a })); if !(m > 0.0 && m.is_finite()) { o.fill(0); return 0.0 } let i = 127.0 / m; for (o, x) in o.iter_mut().zip(x) { *o = unsafe { (x * i).round_ties_even().to_int_unchecked::<i32>() } as i8 } m / 127.0 }
    /// To bytes, each 16 numbers with their own whole number, up to `most`, and one scale for all.
    fn parts(x: &[f32], o: &mut [i8], n: &mut [i16], s: &mut f32, most: f32) {
        let top = |x: &[f32]| x.iter().fold(0f32, |a, b| a.max(b.abs())); let m = top(x); if !(m > 0.0 && m.is_finite()) { o.fill(0); n.fill(1); *s = 0.0; return } let one = m / (127.0 * most); *s = one;
        for ((x, o), n) in x.chunks(PART).zip(o.chunks_mut(PART)).zip(n) { *n = (top(x) / (127.0 * one)).ceil().clamp(1.0, most) as i16; let i = 1.0 / (one * *n as f32); for (o, x) in o.iter_mut().zip(x) { *o = unsafe { (x * i).round_ties_even().clamp(-127.0, 127.0).to_int_unchecked::<i32>() } as i8 } }
    }
    /// The same from scores in full.
    fn shares(p: &mut [f32], vs: &[f32], sc: f32) { for p in p.iter_mut() { *p *= sc } let m = vmax(p); let z = 1.0 / exp_sub_sum(p, m); for (p, v) in p.iter_mut().zip(vs) { *p *= z * v } }
    /// From what one query found in each key, how much it looks at each of them, times the scale of its value.
    fn share(d: &[i32], ks: &[f32], vs: &[f32], sc: f32, p: &mut [f32]) { for ((p, d), k) in p.iter_mut().zip(d).zip(ks) { *p = *d as f32 * (k * sc) } let m = vmax(p); let z = 1.0 / exp_sub_sum(p, m); for (p, v) in p.iter_mut().zip(vs) { *p *= z * v } }
}

/// Eight real numbers at a time, always added up in the same order whatever the processor.
trait Eight { const W: usize = 8; type V: Copy; unsafe fn one(x: f32) -> Self::V; unsafe fn load(p: *const f32) -> Self::V; unsafe fn save(p: *mut f32, v: Self::V); /** a x + b */ unsafe fn mix(a: Self::V, x: Self::V, b: Self::V) -> Self::V; }
struct Plain8;
impl Eight for Plain8 { type V = [f32; 8];
    #[inline(always)] unsafe fn one(x: f32) -> [f32; 8] { [x; 8] } #[inline(always)] unsafe fn load(p: *const f32) -> [f32; 8] { (p as *const [f32; 8]).read_unaligned() } #[inline(always)] unsafe fn save(p: *mut f32, v: [f32; 8]) { (p as *mut [f32; 8]).write_unaligned(v) }
    #[inline(always)] unsafe fn mix(a: [f32; 8], x: [f32; 8], mut b: [f32; 8]) -> [f32; 8] { for i in 0..8 { b[i] = a[i].mul_add(x[i], b[i]) } b } }
#[cfg(target_arch = "x86_64")] struct Avx8;
#[cfg(target_arch = "x86_64")]
impl Eight for Avx8 { type V = std::arch::x86_64::__m256;
    #[inline(always)] unsafe fn one(x: f32) -> Self::V { std::arch::x86_64::_mm256_set1_ps(x) } #[inline(always)] unsafe fn load(p: *const f32) -> Self::V { std::arch::x86_64::_mm256_loadu_ps(p) } #[inline(always)] unsafe fn save(p: *mut f32, v: Self::V) { std::arch::x86_64::_mm256_storeu_ps(p, v) }
    #[inline(always)] unsafe fn mix(a: Self::V, x: Self::V, b: Self::V) -> Self::V { std::arch::x86_64::_mm256_fmadd_ps(a, x, b) } }
/// Sixteen at a time, only where each number is added up on its own.
#[cfg(target_arch = "x86_64")] struct Avx16;
#[cfg(target_arch = "x86_64")]
impl Eight for Avx16 { const W: usize = 16; type V = std::arch::x86_64::__m512;
    #[inline(always)] unsafe fn one(x: f32) -> Self::V { std::arch::x86_64::_mm512_set1_ps(x) } #[inline(always)] unsafe fn load(p: *const f32) -> Self::V { std::arch::x86_64::_mm512_loadu_ps(p) } #[inline(always)] unsafe fn save(p: *mut f32, v: Self::V) { std::arch::x86_64::_mm512_storeu_ps(p, v) }
    #[inline(always)] unsafe fn mix(a: Self::V, x: Self::V, b: Self::V) -> Self::V { std::arch::x86_64::_mm512_fmadd_ps(a, x, b) } }
/// One of the first two, compiled for the processor it needs.
macro_rules! by_eight { ($(#[$m:meta])* fn $n:ident / $go:ident($($a:ident: $t:ty),*) $b:item) => { $b $(#[$m])* fn $n($($a: $t),*) {
    #[cfg(target_arch = "x86_64")] { #[target_feature(enable = "avx2,fma")] unsafe fn on($($a: $t),*) { $go::<Avx8>($($a),*) } if block::kind() != Kind::Plain { return unsafe { on($($a),*) } } }
    // SAFETY: the lengths are checked inside
    unsafe { $go::<Plain8>($($a),*) }
} } }
/// `rows` mixtures of the same `n` values of `hd` bytes: o[r] = sum of w[r][j] v[j].
fn mix(w: &[f32], ld: usize, rows: usize, n: usize, v: &[i8], hd: usize, o: &mut [f32]) {
    #[cfg(target_arch = "x86_64")] {
        #[target_feature(enable = "avx2,fma")] unsafe fn on(w: &[f32], ld: usize, rows: usize, n: usize, v: &[i8], hd: usize, o: &mut [f32]) { mix_on::<Avx8>(w, ld, rows, n, v, hd, o) }
        #[target_feature(enable = "avx2,fma,avx512f")] unsafe fn wide(w: &[f32], ld: usize, rows: usize, n: usize, v: &[i8], hd: usize, o: &mut [f32]) { mix_on::<Avx16>(w, ld, rows, n, v, hd, o) }
        match block::kind() { Kind::Plain => {} Kind::Avx512 if hd % 16 == 0 => return unsafe { wide(w, ld, rows, n, v, hd, o) }, _ => return unsafe { on(w, ld, rows, n, v, hd, o) } }
    }
    // SAFETY: the lengths are checked inside
    unsafe { mix_on::<Plain8>(w, ld, rows, n, v, hd, o) }
}
#[inline(always)]
unsafe fn mix_on<E: Eight>(w: &[f32], ld: usize, rows: usize, n: usize, v: &[i8], hd: usize, o: &mut [f32]) {
    assert!(rows > 0 && n > 0 && n <= ld && w.len() >= (rows - 1) * ld + n && v.len() >= n * hd && o.len() >= rows * hd && hd % E::W == 0); const J: usize = 32; let mut full = vec![0f32; J * hd]; o[..rows * hd].fill(0.0);
    // the values go back to real numbers a few at a time, once for every row
    for j0 in (0..n).step_by(J) { let jn = J.min(n - j0); for (f, v) in full.iter_mut().zip(&v[j0 * hd..(j0 + jn) * hd]) { *f = *v as f32 }
        let (w, f) = (w.as_ptr().add(j0), full.as_ptr()); let mut r = 0; while r < rows { let k = if rows - r >= 4 { 4 } else { 1 }; let mut d = 0; while d < hd { let (w, o, f) = (w.add(r * ld), o.as_mut_ptr().add(r * hd + d), f.add(d));
            let l = match (hd - d) / E::W { 4.. if E::W == 16 => 4, 2.. => 2, _ => 1 }; match (k, l) { (4, 4) => mix_part::<E, 4, 4>(w, ld, jn, f, hd, o), (4, 2) => mix_part::<E, 4, 2>(w, ld, jn, f, hd, o), (4, _) => mix_part::<E, 4, 1>(w, ld, jn, f, hd, o), (_, 4) => mix_part::<E, 1, 4>(w, ld, jn, f, hd, o), (_, 2) => mix_part::<E, 1, 2>(w, ld, jn, f, hd, o), _ => mix_part::<E, 1, 1>(w, ld, jn, f, hd, o) } d += l * E::W } r += k } }
}
#[inline(always)]
unsafe fn mix_part<E: Eight, const R: usize, const L: usize>(w: *const f32, ld: usize, n: usize, f: *const f32, hd: usize, o: *mut f32) {
    let mut a = [[E::one(0.0); L]; R]; for r in 0..R { for l in 0..L { a[r][l] = E::load(o.add(r * hd + E::W * l)) } }
    for j in 0..n { let mut v = [E::one(0.0); L]; for l in 0..L { v[l] = E::load(f.add(j * hd + E::W * l)) } for r in 0..R { let x = E::one(*w.add(r * ld + j)); for l in 0..L { a[r][l] = E::mix(v[l], x, a[r][l]) } } }
    for r in 0..R { for l in 0..L { E::save(o.add(r * hd + E::W * l), a[r][l]) } }
}
by_eight! {
    /// Every row of `y` by every row of `w`, `d` numbers long.
    fn dots / dots_on(y: &[f32], w: &[f32], d: usize, o: &mut [f32])
    #[inline(always)]
    unsafe fn dots_on<E: Eight>(y: &[f32], w: &[f32], d: usize, o: &mut [f32]) {
        let (n, e) = (y.len() / d, w.len() / d); assert!(d % 8 == 0 && o.len() >= n * e); let mut k = 0;
        while k < e { let b = if e - k >= 4 { 4 } else { 1 }; let mut i = 0; while i < n { let a = if n - i >= 3 { 3 } else { 1 }; let (y, w, o) = (y.as_ptr().add(i * d), w.as_ptr().add(k * d), o.as_mut_ptr().add(i * e + k));
            match (a, b) { (3, 4) => dots_part::<E, 3, 4>(y, w, d, o, e), (3, _) => dots_part::<E, 3, 1>(y, w, d, o, e), (_, 4) => dots_part::<E, 1, 4>(y, w, d, o, e), _ => dots_part::<E, 1, 1>(y, w, d, o, e) } i += a } k += b }
    }
}
#[inline(always)]
unsafe fn dots_part<E: Eight, const A: usize, const B: usize>(y: *const f32, w: *const f32, d: usize, o: *mut f32, ld: usize) {
    let mut s = [[E::one(0.0); B]; A]; for j in (0..d).step_by(8) { for b in 0..B { let w = E::load(w.add(b * d + j)); for a in 0..A { s[a][b] = E::mix(E::load(y.add(a * d + j)), w, s[a][b]) } } }
    for a in 0..A { for b in 0..B { let mut t = [0f32; 8]; E::save(t.as_mut_ptr(), s[a][b]); *o.add(a * ld + b) = ((t[0] + t[4]) + (t[2] + t[6])) + ((t[1] + t[5]) + (t[3] + t[7])) } }
}

/// A piece of work for one core: some rows of a matrix, for some of the vectors, written `ld` apart.
struct Job<'a> { m: Mat<'a>, a: usize, b: usize, x: &'a X, who: &'a [u32], out: SPtr, ld: usize }

impl Big {
    /// `None` when the model is not one that can be answered with from here: a mixture of experts whose files are not in 4 bits, a Gemma.
    pub fn new(m: &Model) -> Res<Option<Big>> { Big::some_of(m, 0, m.cfg.layers, true) }
    /// The layers from `a` to `b` alone; the embedding goes with the first, the last matrix with the last. `answers`: they are used from here, not only looked at.
    pub fn some_of(m: &Model, a: usize, b: usize, answers: bool) -> Res<Option<Big>> {
        let mut mine = vec![true; m.p.len()]; for (i, l) in m.layers.iter().enumerate() { if i < a || i >= b { for l in [&l.q, &l.k, &l.v, &l.o, &l.g, &l.u, &l.d] { mine[l.w] = false } } }
        if b < m.cfg.layers { if let Some(h) = m.head { mine[h] = false } } if a > 0 && m.head.is_some() { mine[m.embed] = false }
        let Some(files) = m.src.clone() else { return Ok(None) }; if m.cfg.gemma.is_some() || m.cfg.head_dim % 8 != 0 { return Ok(None) } let mut w = vec![]; let mut some = false;
        for i in 0..m.p.len() {
            if !mine[i] || m.shapes[i].len() != 2 || m.is_router(i) || m.names[i].contains("lora_") { w.push(W::None); continue } let (rows, cols) = (m.shapes[i][0], m.shapes[i][1]);
            let place = files.iter().enumerate().find_map(|(at, f)| f.tensors.get(&m.names[i]).filter(|_| !m.train[i] && !f.meta.contains_key(&format!("heads:{}", m.names[i]))).and_then(|(dt, _, a, b)| Fmt::of(dt).filter(|_| cols % block::S == 0).map(|fmt| W::File { at, from: f.start + a, to: f.start + b, fmt, rows, cols })));
            w.push(match place { Some(p) => { some = true; if let W::File { at, to, .. } = &p { if *to > files[*at].data.len() { return Err(format!("{}: the file is cut short", m.names[i])) } } p } None => W::None });
        }
        if !some && (m.cfg.moe.is_some() || cfg!(target_arch = "wasm32")) { return Ok(None) }
        for i in 0..w.len() { if mine[i] && matches!(w[i], W::None) && m.shapes[i].len() == 2 && !m.is_router(i) && !m.names[i].contains("lora_") { let (rows, cols, name) = (m.shapes[i][0], m.shapes[i][1], &m.names[i]); let full = cols.next_multiple_of(block::S);
            let four = files.iter().find_map(|f| f.tensors.get(name).filter(|t| t.0 == "Q4_0" && cols % 32 == 0 && !m.train[i]).map(|(_, _, a, b)| (f, &f.data[f.start + a..f.start + b])));
            w[i] = if let Some((f, b)) = four { let h: Option<usize> = f.meta.get(&format!("heads:{name}")).and_then(|h| h.parse().ok()); W::Mem { b: block::four(b, rows, cols, |r| h.map_or(r, |h| gguf::row_in_file(r, rows / h))), fmt: Fmt::Q4, rows, cols: full } }
                else { let fmt = m.bits(i); let w = m.weight(i)?; W::Mem { b: if fmt == Fmt::Q7 { block::pack(&w, cols) } else { squeeze(fmt, &w, cols) }, fmt, rows, cols: full } } } }
        #[cfg(not(target_arch = "wasm32"))] let shelf = {
            // the rest of the file, the memory of the conversation and some room to work come first
            let here = &m.layers[a..b]; let inside = here.iter().filter(|l| l.moe.is_some()).all(|l| [l.g.w, l.u.w, l.d.w].iter().all(|i| matches!(w[*i], W::File { .. }))); let part = |i: usize, e: usize, n: usize| { let W::File { at, from, to, .. } = &w[i] else { unreachable!() }; let len = (to - from) / n; Part { file: *at, from: from + e * len, len } }; let n = m.cfg.moe.as_ref().map_or(0, |x| x.experts);
            let parts: Vec<[Part; 3]> = here.iter().filter(|l| inside && l.moe.is_some()).flat_map(|l| (0..n).map(move |e| [l.g.w, l.u.w, l.d.w].map(|i| part(i, e, n)))).collect(); let size: usize = parts.iter().flatten().map(|p| p.len).sum(); let gone: usize = if b - a == m.cfg.layers { 0 } else { files.iter().map(|f| f.data.len()).sum::<usize>().saturating_sub(w.iter().map(|w| if let W::File { from, to, .. } = w { to - from } else { 0 }).sum()) }; let all: usize = files.iter().map(|f| f.data.len()).sum::<usize>() - gone; let work = 400 * (1 << 20) + ROOM;
            match shelf::memory().map(|m| m.1) { Some(free) if answers && size > 0 && all + work > free && files.iter().all(|f| f.path.is_some()) => Some(Mutex::new(Shelf::new(&files, parts, n, free.saturating_sub(all - size + work))?)), _ => None }
        };
        Ok(Some(Big { files, w, kind: block::kind(), tail: None, #[cfg(not(target_arch = "wasm32"))] shelf }))
    }
    /// How many experts are kept at hand and how many there are, then how many times one was there and how many times it had to be read.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn shelf(&self) -> Option<(usize, usize, u64, u64)> { self.shelf.as_ref().map(|s| { let s = s.lock().unwrap(); (s.room().0, s.room().1, s.hits, s.reads) }) }
    /// A matrix as it lies there: its format, its rows, its columns filled up to a whole block, and its bytes.
    pub fn raw(&self, i: usize) -> Option<(Fmt, usize, usize, &[u8])> { match &self.w[i] { W::None => None, W::File { fmt, rows, cols, .. } | W::Mem { fmt, rows, cols, .. } => Some((*fmt, *rows, *cols, self.mat(&self.w[i]).b)) } }
    pub(crate) fn mat<'a>(&'a self, w: &'a W) -> Mat<'a> { match w { W::File { at, from, to, fmt, rows, cols } => Mat::new(*fmt, *rows, *cols, &self.files[*at].data[*from..*to]), W::Mem { b, fmt, rows, cols } => Mat::new(*fmt, *rows, *cols, b), W::None => unreachable!() } }
    fn work(&self, j: &Job) {
        // SAFETY: jobs of one list never share a place to write
        let out = unsafe { j.out.slice(0, (j.who.len() - 1) * j.ld + j.b - j.a) }; j.m.mul(self.kind, j.a, j.b, j.x, j.who, out, j.ld)
    }
    /// y = x W for whole matrices that meet the same vectors, all in one go.
    pub(crate) fn mul(&self, l: &[(usize, SPtr)], x: &X, all: &[u32]) {
        let n = all.len(); let mut jobs = vec![]; for (i, out) in l { let m = self.mat(&self.w[*i]); let step = ((1usize << 19) / (n * m.nb * block::S)).next_multiple_of(16).clamp(16, 256);
            for a in (0..m.rows).step_by(step) { jobs.push(Job { m, a, b: (a + step).min(m.rows), x, who: all, out: SPtr(unsafe { out.p().add(a) }), ld: m.rows }) } }
        each_job(jobs.len(), |k| self.work(&jobs[k]));
    }

    /// Reads `toks` after what `kv` holds, and says what may come after each of the last `last` of them.
    pub fn infer(&self, m: &Model, toks: &[u32], said: &mut Said, net: &mut Tables, p0: usize, last: usize) -> Vec<f32> {
        let cfg = &m.cfg; let (d, n, qd, kd, hd, nkv, rep) = (cfg.dim, toks.len(), cfg.qdim(), cfg.kdim(), cfg.head_dim, cfg.kv_heads, cfg.heads / cfg.kv_heads); let all: Vec<u32> = (0..n as u32).collect();
        let plainly = !cfg.qk_norm; // a long conversation takes its room from the experts
        #[cfg(not(target_arch = "wasm32"))] if let Some(s) = &self.shelf { let mut s = s.lock().unwrap(); let more = ((p0 + n) * cfg.layers * nkv * if plainly { 5 * hd + 4 } else { 2 * hd + 8 + 2 * hd.div_ceil(PART) }).saturating_sub(ROOM + s.lent); if more > 0 { s.give(more.next_multiple_of(ROOM)) } }
        if said.k.is_empty() { let l = cfg.layers * nkv; *said = Said { k: vec![vec![]; l], v: vec![vec![]; l], ks: vec![vec![]; l], vs: vec![vec![]; l], kn: vec![vec![]; l], kf: vec![vec![]; l], far: said.far.take() } }
        let last = last.clamp(1, n); let (mut n, mut p0) = (n, p0); let mut x = vec![0f32; n * d]; for (i, t) in toks.iter().enumerate() { self.mat(&self.w[m.embed]).row(*t as usize, &mut x[i * d..i * d + d]) }
        let (mut y, mut xq) = (vec![0f32; n * d], X::default()); let (mut q, mut k, mut v, mut o) = (vec![0f32; n * qd], vec![0f32; n * kd], vec![0f32; n * kd], vec![0f32; n * qd]); let (cos, sin) = m.rope_now(); let h2 = cfg.turned() / 2; let gated = cfg.net.is_some(); let mut q2 = vec![0f32; if gated { 2 * n * qd } else { 0 }];
        // each token on its own, on every core when there are many
        let each = |n: usize, f: &(dyn Fn(usize) + Sync)| if n < 8 { for i in 0..n { f(i) } } else { rows(n, 8, |a, b| for i in a..b { f(i) }) };
        let here = self.tail.as_ref().map_or(cfg.layers, |t| t.from());
        for (li, ly) in m.layers[..here].iter().enumerate() {
            let (py, px, pq, pk) = (SPtr(y.as_mut_ptr()), SPtr(x.as_mut_ptr()), SPtr(q.as_mut_ptr()), SPtr(k.as_mut_ptr())); xq.room(n, d);
            // SAFETY: token `i` has its own rows everywhere
            each(n, &|i| unsafe { let y = py.slice(i * d, d); norm(px.slice(i * d, d), &m.p[ly.n1], cfg.eps, y); xq.put(self.kind, i, y) });
            if let (Some(w), Some(c)) = (&ly.net, &cfg.net) {
                let (mut a, mut z, mut b, mut qkv) = (vec![0f32; n * c.heads], vec![0f32; n * w.z.out], vec![0f32; n * c.heads], vec![0f32; n * w.qkv.out]); self.mul(&[(w.qkv.w, SPtr(qkv.as_mut_ptr())), (w.z.w, SPtr(z.as_mut_ptr())), (w.b.w, SPtr(b.as_mut_ptr())), (w.a.w, SPtr(a.as_mut_ptr()))], &xq, &all);
                if net.t.is_empty() { net.t = vec![Default::default(); cfg.layers] } let mut o = vec![0f32; n * w.out.inp]; delta::run(c, &m.small(w, &mut vec![]), &mut net.t[li], n, &qkv, &z, &b, &a, &mut o, &|n, f| each_job(n, f));
                if li + 1 == cfg.layers && last < n { let k = n - last; x.copy_within(k * d.., 0); o.copy_within(k * w.out.inp.., 0); x.truncate(last * d); o.truncate(last * w.out.inp); n = last; p0 += k }
                xq.set(self.kind, &o, n, w.out.inp); self.mul(&[(w.out.w, SPtr(y.as_mut_ptr()))], &xq, &all[..n]);
            } else {
            self.mul(&[(ly.q.w, if gated { SPtr(q2.as_mut_ptr()) } else { pq }), (ly.k.w, pk), (ly.v.w, SPtr(v.as_mut_ptr()))], &xq, &all); self.adapt(m, &ly.q, &y, n, &mut q); self.adapt(m, &ly.k, &y, n, &mut k); self.adapt(m, &ly.v, &y, n, &mut v);
            // half of what the first matrix gives is a gate on the answer of each head
            if gated { for (r, t) in q2[..2 * n * qd].chunks_exact(2 * hd).enumerate() { q[r * hd..(r + 1) * hd].copy_from_slice(&t[..hd]) } }
            for (l, y) in [(&ly.q, &mut q), (&ly.k, &mut k), (&ly.v, &mut v)] { if let Some(b) = l.b { for r in y.chunks_exact_mut(l.out) { add(r, &m.p[b]) } } }
            each(n, &|i| for (p, dim, w) in [(pq, qd, ly.qn), (pk, kd, ly.kn)] { for r in unsafe { p.slice(i * dim, dim) }.chunks_exact_mut(hd) { if let Some(w) = w { let t: &[f32] = unsafe { std::slice::from_raw_parts(r.as_ptr(), hd) }; norm(t, &m.p[w], cfg.eps, r) } let at = (p0 + i) * h2; turn(&mut r[..2 * h2], &cos[at..at + h2], &sin[at..at + h2]) } });
            for g in 0..nkv { let l = li * nkv + g; let end = p0 + n; let per = hd.div_ceil(PART); for (all, sc) in [(&mut said.k[l], &mut said.ks[l]), (&mut said.v[l], &mut said.vs[l])].into_iter().skip(plainly as usize) { if all.capacity() < end * hd { all.reserve_exact((end + 1024) * hd - all.len()) } all.resize(end * hd, 0); sc.resize(end, 0.0) } if plainly { let all = &mut said.kf[l]; if all.capacity() < end * hd { all.reserve_exact((end + 1024) * hd - all.len()) } all.resize(end * hd, 0.0) } else { said.kn[l].resize(end * per, 0) }
                for i in 0..n { let (at, from) = (p0 + i, i * kd + g * hd); said.vs[l][at] = small(&v[from..from + hd], &mut said.v[l][at * hd..at * hd + hd]); if plainly { said.kf[l][at * hd..at * hd + hd].copy_from_slice(&k[from..from + hd]); continue } parts(&k[from..from + hd], &mut said.k[l][at * hd..at * hd + hd], &mut said.kn[l][at * per..at * per + per], &mut said.ks[l][at], 127.0) } }
            // after the last keys and values, only the tokens that somebody asks about go on
            if li + 1 == cfg.layers && last < n { let k = n - last; x.copy_within(k * d.., 0); q.copy_within(k * qd..n * qd, 0); if gated { q2.copy_within(2 * k * qd..2 * n * qd, 0) } x.truncate(last * d); n = last; p0 += k }
            // every head looks back: by groups of heads that share their keys, and by tokens
            { let po = SPtr(o.as_mut_ptr()); let said = &*said; let (four, sc, q, tot) = (rep.div_ceil(4), cfg.attn_scale(), &q, p0 + n); let by = 8.min(n);
                each_job(nkv * four * n.div_ceil(by), |t| { let (tok, t) = (t / (nkv * four), t % (nkv * four)); let (g, f) = (t / four, t % four); let (l, heads, i0, i1) = (li * nkv + g, (rep - 4 * f).min(4), tok * by, ((tok + 1) * by).min(n)); let rows = (i1 - i0) * heads; let see = p0 + i1;
                    let per = hd.div_ceil(PART); let (mut dot, mut w, mut qb, mut to) = (vec![0i32; see], vec![0f32; rows * see], vec![0i8; hd], vec![0f32; rows * hd]); let mut qn = vec![0i16; per]; debug_assert!(see <= tot);
                    // what a token must not see yet keeps a share of zero
                    for i in i0..i1 { let e = p0 + i + 1; if plainly { let at = i * qd + (g * rep + 4 * f) * hd; let mut d = vec![0f32; heads * e]; dots(&q[at..at + heads * hd], &said.kf[l][..e * hd], hd, &mut d); for (h, d) in d.chunks_exact_mut(e).enumerate() { shares(d, &said.vs[l][..e], sc); w[((i - i0) * heads + h) * see..][..e].copy_from_slice(d) } continue } for h in 0..heads { let at = i * qd + (g * rep + 4 * f + h) * hd; let mut s = 0f32; parts(&q[at..at + hd], &mut qb, &mut qn, &mut s, (ASK / per as f32).clamp(1.0, 8.0)); near(self.kind, &qb, &qn, &said.k[l][..e * hd], &said.kn[l][..e * per], &mut dot[..e]); share(&dot[..e], &said.ks[l][..e], &said.vs[l][..e], s * sc, &mut w[((i - i0) * heads + h) * see..][..e]) } }
                    mix(&w, see, rows, see, &said.v[l], hd, &mut to);
                    // SAFETY: each group of heads of each token has its own place
                    for (r, to) in to.chunks_exact(hd).enumerate() { unsafe { po.slice((i0 + r / heads) * qd + (g * rep + 4 * f + r % heads) * hd, hd) }.copy_from_slice(to) } }) }
            if gated { for (o, t) in o[..n * qd].chunks_exact_mut(hd).zip(q2.chunks_exact(2 * hd)) { gate(o, &t[hd..]) } }
            xq.set(self.kind, &o, n, qd); self.mul(&[(ly.o.w, SPtr(y.as_mut_ptr()))], &xq, &all[..n]); self.adapt(m, &ly.o, &o, n, &mut y); if let Some(b) = ly.o.b { for r in y.chunks_exact_mut(d) { add(r, &m.p[b]) } }
            }
            let (py, px) = (SPtr(y.as_mut_ptr()), SPtr(x.as_mut_ptr())); xq.room(n, d);
            each(n, &|i| unsafe { let (x, y) = (px.slice(i * d, d), py.slice(i * d, d)); add(x, y); norm(x, &m.p[ly.n2], cfg.eps, y); xq.put(self.kind, i, y) });
            match cfg.experts(li) { Some(e) => { self.experts(m, e, li, &y[..n * d], &xq, n, &mut x); if let Some(e) = &ly.shared { let (mut z, px) = (vec![0f32; n * d], SPtr(x.as_mut_ptr())); self.plain(m, [&e.g, &e.u, &e.d], &y, &xq, &all[..n], &mut z); each(n, &|i| more(unsafe { px.slice(i * d, d) }, &z[i * d..i * d + d], one(&y[i * d..i * d + d], &m.p[e.on]))) } } None => {
                let mut z = vec![0f32; n * d]; self.plain(m, [&ly.g, &ly.u, &ly.d], &y, &xq, &all[..n], &mut z); add(&mut x, &z)
            } }
        }
        if let Some(t) = &self.tail { return said.far.get_or_insert_with(|| t.start()).go(&x, n, p0, last).unwrap_or_else(|e| panic!("{e}")) }
        let mut y = vec![0f32; last * d]; for i in 0..last { norm(&x[i * d..i * d + d], &m.p[m.norm], cfg.eps, &mut y[i * d..i * d + d]) }
        let mut lg = vec![0f32; last * cfg.vocab]; xq.set(self.kind, &y, last, d); self.mul(&[(m.head.unwrap_or(m.embed), SPtr(lg.as_mut_ptr()))], &xq, &all[..last]); lg
    }
    /// What an adapter adds to a matrix: y += scale (x A) B, the same way for one token or many.
    fn adapt(&self, m: &Model, l: &Lin, x: &[f32], n: usize, y: &mut [f32]) {
        let (Some(a), Some(b), true) = (l.la, l.lb, m.lora_on) else { return }; let (a, b, r, s) = (&m.p[a], &m.p[b], m.lora_r, m.lora_scale); let py = SPtr(y.as_mut_ptr());
        rows(n, 8, |i, j| { let k = j - i; let mut u = vec![0f32; k * r]; dots(&x[i * l.inp..j * l.inp], a, l.inp, &mut u); let mut o = vec![0f32; k * l.out];
            if r % 8 == 0 { dots(&u, b, r, &mut o) } else { for (u, o) in u.chunks_exact(r).zip(o.chunks_exact_mut(l.out)) { for (o, b) in o.iter_mut().zip(b.chunks_exact(r)) { *o = vdot(u, b) } } } more(unsafe { py.slice(i * l.out, k * l.out) }, &o, s) });
    }
    /// One MLP for every token.
    fn plain(&self, m: &Model, w: [&Lin; 3], xf: &[f32], x: &X, all: &[u32], out: &mut [f32]) { let f = w[0].out;
        let n = all.len(); let (mut g, mut u) = (vec![0f32; n * f], vec![0f32; n * f]); self.mul(&[(w[0].w, SPtr(g.as_mut_ptr())), (w[1].w, SPtr(u.as_mut_ptr()))], x, all); self.adapt(m, w[0], xf, n, &mut g); self.adapt(m, w[1], xf, n, &mut u);
        let mut z = X::default(); z.room(n, f); let pg = SPtr(g.as_mut_ptr()); let part = |i: usize| { let g = unsafe { pg.slice(i * f, f) }; swiglu(g, &u[i * f..i * f + f]); unsafe { z.put(self.kind, i, g) } }; if n < 8 { for i in 0..n { part(i) } } else { rows(n, 8, |a, b| for i in a..b { part(i) }) } self.mul(&[(w[2].w, SPtr(out.as_mut_ptr()))], &z, all); self.adapt(m, w[2], &g, n, out);
    }

    /// x += what the experts say of each row of `y`. The tokens are sorted by expert: each expert is read once, for all of its tokens.
    pub(crate) fn experts(&self, m: &Model, e: &Moe, li: usize, y: &[f32], xq: &X, n: usize, x: &mut [f32]) {
        let (ly, d) = (&m.layers[li], m.cfg.dim); let to = route(e, &m.p[ly.moe.unwrap()], y, n, d);
        let mut start = vec![0usize; e.experts + 1]; for t in &to { start[t.0 as usize + 1] += 1 } for i in 0..e.experts { start[i + 1] += start[i] } let mut at = start.clone(); let (mut who, mut part) = (vec![0u32; to.len()], vec![0f32; to.len()]);
        for (k, t) in to.iter().enumerate() { let a = &mut at[t.0 as usize]; who[*a] = (k / e.used) as u32; part[*a] = t.1; *a += 1 } let used: Vec<usize> = (0..e.experts).filter(|i| start[*i] < start[i + 1]).collect(); let t = Sorted { start, who, part, used };
        #[cfg(not(target_arch = "wasm32"))] if let Some(s) = &self.shelf { return self.from_shelf(m, e, li, &t, &mut s.lock().unwrap(), xq, x) }
        let part = |w: usize| { let m = self.mat(&self.w[w]); move |i: usize| m.part(i * m.rows / e.experts, (i + 1) * m.rows / e.experts) }; let (g, u, w) = (part(ly.g.w), part(ly.u.w), part(ly.d.w));
        self.some(e.ffn, d, &t, &t.used, &|i, k| match k { 0 => g(i), 1 => u(i), _ => w(i) }, xq, x, None);
    }
    /// These experts, for their tokens: straight into `x`, or into `apart`, a row for each place, when they do not come in their order.
    fn some<'a>(&'a self, f: usize, d: usize, t: &Sorted, which: &[usize], mat: &dyn Fn(usize, usize) -> Mat<'a>, xq: &X, x: &mut [f32], apart: Option<SPtr>) {
        let len = |i: usize| t.start[i + 1] - t.start[i]; let slots: usize = which.iter().map(|i| len(*i)).sum(); let (mut g, mut u) = (vec![0f32; slots * f], vec![0f32; slots * f]); let mut jobs = vec![]; let mut s0 = 0;
        for &i in which { let n = len(i); let step = ((1usize << 19) / (n * d)).next_multiple_of(16).clamp(16, 256);
            for (k, o) in [&mut g, &mut u].into_iter().enumerate() { let o = SPtr(o.as_mut_ptr()); let m = mat(i, k); for r in (0..f).step_by(step) { jobs.push(Job { m, a: r, b: (r + step).min(f), x: xq, who: &t.who[t.start[i]..t.start[i + 1]], out: SPtr(unsafe { o.p().add(s0 * f + r) }), ld: f }) } } s0 += n }
        each_job(jobs.len(), |k| self.work(&jobs[k]));
        let mut z = X::default(); z.room(slots, f); let pg = SPtr(g.as_mut_ptr()); let one = |k: usize| { let g = unsafe { pg.slice(k * f, f) }; swiglu(g, &u[k * f..k * f + f]); unsafe { z.put(self.kind, k, g) } };
        if slots < 32 { for k in 0..slots { one(k) } } else { rows(slots, 32, |a, b| for k in a..b { one(k) }) }
        // going back, each core takes some of the numbers of every token and adds up the experts in their order: no two meet, and the sum is always the same
        let px = SPtr(x.as_mut_ptr()); let step = 32; let ids: Vec<u32> = (0..slots as u32).collect(); let down: Vec<Mat> = which.iter().map(|i| mat(*i, 2)).collect();
        rows(d, step, |a, b| { let mut o = vec![0f32; which.iter().map(|i| len(*i)).max().unwrap_or(0) * step]; let mut s = 0;
            for (&i, m) in which.iter().zip(&down) { let n = len(i); m.mul(self.kind, a, b, &z, &ids[s..s + n], &mut o, step); s += n;
                for (k, o) in (t.start[i]..t.start[i + 1]).zip(o.chunks_exact(step)) { match &apart { None => more(unsafe { px.slice(t.who[k] as usize * d + a, b - a) }, o, t.part[k]), Some(p) => unsafe { p.slice(k * d + a, b - a) }.copy_from_slice(&o[..b - a]) } } } });
    }
    /// The same when some of the experts have to be read from the disk: those at hand first, the others as they come, then everything added up in the usual order.
    #[cfg(not(target_arch = "wasm32"))]
    fn from_shelf(&self, m: &Model, e: &Moe, li: usize, t: &Sorted, s: &mut Shelf, xq: &X, x: &mut [f32]) {
        let ly = &m.layers[li]; let (d, f) = (m.cfg.dim, e.ffn); let l = m.layers[..li].iter().filter(|l| l.moe.is_some()).count() * e.experts; let fmt = [ly.g.w, ly.u.w, ly.d.w].map(|i| match &self.w[i] { W::File { fmt, .. } => *fmt, _ => Fmt::Q7 });
        s.count(l / e.experts, x.len() / d, |i| t.start[i + 1] - t.start[i]); let (here, mut away): (Vec<usize>, Vec<usize>) = t.used.iter().partition(|i| s.have(l + **i)); s.hits += here.len() as u64;
        fn mats<'a>(s: &'a Shelf, l: usize, fmt: [Fmt; 3], d: usize, f: usize) -> impl Fn(usize, usize) -> Mat<'a> { move |i, k| Mat::new(fmt[k], if k == 2 { d } else { f }, if k == 2 { f } else { d }, s.bytes(l + i, k)) }
        if away.is_empty() { self.some(f, d, t, &here, &mats(s, l, fmt, d, f), xq, x, None); for i in here { s.leave(l + i) } return }
        let mut apart = vec![0f32; t.who.len() * d]; let p = SPtr(apart.as_mut_ptr()); let mut coming: Vec<usize> = vec![]; let mut ready = here; away.reverse();
        while !(away.is_empty() && coming.is_empty() && ready.is_empty()) {
            while coming.len() < 32 { let Some(&i) = away.last() else { break }; if !s.fetch(l + i) { break } coming.push(i); away.pop(); }
            if ready.is_empty() { ready = s.wait(&coming.iter().map(|i| l + i).collect::<Vec<_>>()).unwrap_or_else(|e| panic!("{e}")).iter().map(|i| i - l).collect(); coming.retain(|i| !ready.contains(i)); if ready.is_empty() { continue } }
            self.some(f, d, t, &ready, &mats(s, l, fmt, d, f), xq, x, Some(SPtr(p.p()))); for i in ready.drain(..) { s.leave(l + i) }
        }
        let px = SPtr(x.as_mut_ptr()); let n = x.len() / d; let mut own: Vec<Vec<u32>> = vec![vec![]; n]; for (k, w) in t.who.iter().enumerate() { own[*w as usize].push(k as u32) }
        rows(n, 8, |a, b| for i in a..b { for &k in &own[i] { let k = k as usize; more(unsafe { px.slice(i * d, d) }, &apart[k * d..k * d + d], t.part[k]) } });
    }
}
/// The experts of each token and their shares, `used` for each, in the order of their numbers.
fn route(e: &Moe, w: &[f32], y: &[f32], n: usize, d: usize) -> Vec<(u32, f32)> {
    let mut out = vec![(0u32, 0f32); n * e.used]; let po = out.as_mut_ptr() as usize;
    let some = |a: usize, b: usize| { let mut l = vec![0f32; (b - a) * e.experts]; dots(&y[a * d..b * d], w, d, &mut l); for (i, l) in (a..b).zip(l.chunks_exact_mut(e.experts)) {
        let m = vmax(l); let z = exp_sub_sum(l, m); let mut best: Vec<u32> = (0..e.experts as u32).collect();
        if e.used < e.experts { best.select_nth_unstable_by(e.used - 1, |a, b| l[*b as usize].total_cmp(&l[*a as usize]).then(a.cmp(b))); } best.truncate(e.used); best.sort_unstable();
        // SAFETY: each token has its own place
        let z = if e.norm { best.iter().map(|&k| l[k as usize]).sum() } else { z }; for (k, b) in best.into_iter().enumerate() { unsafe { *(po as *mut (u32, f32)).add(i * e.used + k) = (b, l[b as usize] / z) } }
    } };
    if n < 4 { some(0, n) } else { rows(n, 12, some) } out
}
/// How many numbers of a key share a whole number.
const PART: usize = 16;
/// The same for a question, whose numbers are smaller: what is added up in `near` has to fit in 32 bits, 127 x 127 x 16 x 127 x 64, whatever the size of a head.
const ASK: f32 = 64.0;
/// One query against every key, in whole numbers.
fn near(kind: Kind, q: &[i8], qn: &[i16], k: &[i8], n: &[i16], o: &mut [i32]) {
    let hd = q.len(); let per = hd.div_ceil(PART); assert!(qn.len() == per && k.len() == hd * o.len() && n.len() == per * o.len()); #[cfg(target_arch = "x86_64")] if kind != Kind::Plain && hd % 32 == 0 { return unsafe { near_avx2(q, qn, k, n, o) } }
    let _ = kind; for ((o, k), n) in o.iter_mut().zip(k.chunks_exact(hd)).zip(n.chunks_exact(per)) { *o = q.chunks(PART).zip(k.chunks(PART)).zip(n.iter().zip(qn)).map(|((q, k), (n, m))| *n as i32 * *m as i32 * q.iter().zip(k).map(|(a, b)| *a as i32 * *b as i32).sum::<i32>()).sum() }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn near_avx2(q: &[i8], qn: &[i16], k: &[i8], n: &[i16], o: &mut [i32]) {
    use std::arch::x86_64::*; let per = q.len() / 32; let mut pos = vec![_mm256_setzero_si256(); per]; let (mut sign, mut two) = (pos.clone(), pos.clone()); for i in 0..per { sign[i] = _mm256_loadu_si256(q.as_ptr().add(i * 32) as *const _); pos[i] = _mm256_abs_epi8(sign[i]); two[i] = _mm256_set1_epi32((qn.as_ptr().add(2 * i) as *const i32).read_unaligned()) }
    // two whole numbers to 32 bytes, each on its own half
    let half = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3);
    let row = |j: usize| { let (k, n) = (k.as_ptr().add(j * per * 32), n.as_ptr().add(j * per * 2)); let mut a = _mm256_setzero_si256(); for i in 0..per { let p = _mm256_maddubs_epi16(*pos.get_unchecked(i), _mm256_sign_epi8(_mm256_loadu_si256(k.add(i * 32) as *const _), *sign.get_unchecked(i))); let n = _mm256_mullo_epi16(_mm256_set1_epi32((n.add(2 * i) as *const i32).read_unaligned()), *two.get_unchecked(i)); a = _mm256_add_epi32(a, _mm256_madd_epi16(p, _mm256_shuffle_epi8(n, half))) } a };
    let m = o.len(); let mut j = 0; while j + 4 <= m { let v = _mm256_hadd_epi32(_mm256_hadd_epi32(row(j), row(j + 1)), _mm256_hadd_epi32(row(j + 2), row(j + 3))); _mm_storeu_si128(o.as_mut_ptr().add(j) as *mut _, _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1))); j += 4 }
    while j < m { let v: [i32; 8] = std::mem::transmute(row(j)); o[j] = v.iter().sum(); j += 1 }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keys_are_met_in_the_same_way_everywhere() {
        let mut r = Rng::new(2); for hd in [16usize, 24, 32, 64, 96, 128, 256] { let per = hd.div_ceil(PART); let mut v = |n: usize| -> Vec<f32> { (0..n).map(|i| r.normal() as f32 * if i % 40 < 3 { 6.0 } else { 0.7 }).collect() }; let (q, k) = (v(hd), v(hd * 23)); let (mut qb, mut kb, mut n, mut s) = (vec![0i8; hd], vec![0i8; hd * 23], vec![0i16; per * 23], vec![0f32; 23]);
            let (mut qn, mut sq) = (vec![0i16; per], 0f32); parts(&q, &mut qb, &mut qn, &mut sq, (ASK / per as f32).clamp(1.0, 8.0)); for j in 0..23 { parts(&k[j * hd..(j + 1) * hd], &mut kb[j * hd..(j + 1) * hd], &mut n[j * per..(j + 1) * per], &mut s[j], 127.0) } let mut a = [0i32; 23]; near(Kind::Plain, &qb, &qn, &kb, &n, &mut a);
            for j in 0..23 { let k = &k[j * hd..(j + 1) * hd]; let want: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum(); let size = (vdot(&q, &q) * vdot(k, k)).sqrt(); assert!((a[j] as f32 * sq * s[j] - want).abs() < 0.012 * size, "{} for {want}, {size}", a[j] as f32 * sq * s[j]) }
            for kind in block::kinds() { let mut b = [0i32; 23]; near(kind, &qb, &qn, &kb, &n, &mut b); assert_eq!(a, b, "{kind:?} {hd}") } }
    }
}
