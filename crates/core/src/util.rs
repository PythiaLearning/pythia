/// Raw pointer that can cross thread boundaries. Callers guarantee disjoint writes.
#[derive(Clone, Copy)]
pub struct SPtr(pub *mut f32);
unsafe impl Send for SPtr {}
unsafe impl Sync for SPtr {}
impl SPtr {
    #[inline(always)]
    pub fn p(&self) -> *mut f32 { self.0 }
    #[inline(always)]
    pub unsafe fn slice(&self, off: usize, len: usize) -> &mut [f32] { std::slice::from_raw_parts_mut(self.0.add(off), len) }
}

/// Parallel for over 0..n (sequential without the `parallel` feature).
#[inline]
pub fn pfor<F: Fn(usize) + Sync + Send>(n: usize, f: F) {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        if n > 1 { (0..n).into_par_iter().for_each(|i| f(i)); return; }
    }
    for i in 0..n { f(i) }
}

/// Parallel over row blocks: calls f(start, end) for chunks of `grain` rows.
#[inline]
pub fn prows<F: Fn(usize, usize) + Sync + Send>(n: usize, grain: usize, f: F) {
    let nb = (n + grain - 1) / grain;
    pfor(nb, |b| f(b * grain, ((b + 1) * grain).min(n)));
}

pub fn ensure(v: &mut Vec<f32>, n: usize) { if v.len() < n { v.resize(n, 0.0) } }

pub struct Rng(pub u64);
impl Rng {
    pub fn new(seed: u64) -> Rng { Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1) }
    pub fn next(&mut self) -> u64 { let mut x = self.0; x ^= x << 13; x ^= x >> 7; x ^= x << 17; self.0 = x; x }
    pub fn uniform(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
    pub fn below(&mut self, n: usize) -> usize { (self.next() % n.max(1) as u64) as usize }
    pub fn normal(&mut self) -> f64 { let a = self.uniform().max(1e-300); let b = self.uniform(); (-2.0 * a.ln()).sqrt() * (6.283185307179586 * b).cos() }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32; let e = ((h >> 10) & 0x1f) as u32; let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 { s << 31 } else {
            let mut e2: i32 = 127 - 15 + 1; let mut m2 = m;
            while m2 & 0x400 == 0 { m2 <<= 1; e2 -= 1; }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 { (s << 31) | (0xff << 23) | (m << 13) } else { (s << 31) | ((e + 127 - 15) << 23) | (m << 13) };
    f32::from_bits(bits)
}
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits(); let sign = ((x >> 16) & 0x8000) as u16;
    let e = ((x >> 23) & 0xff) as i32; let m = x & 0x7fffff;
    if e == 255 { return sign | 0x7c00 | if m != 0 { 0x200 } else { 0 }; }
    let e = e - 127 + 15;
    if e >= 31 { return sign | 0x7c00; }
    if e <= 0 {
        if e < -10 { return sign; }
        let m = m | 0x800000; let shift = (14 - e) as u32;
        let mut hm = m >> shift; let rem = m & ((1 << shift) - 1); let half = 1 << (shift - 1);
        if rem > half || (rem == half && (hm & 1) == 1) { hm += 1; }
        return sign | hm as u16;
    }
    let mut hm = m >> 13; let rem = m & 0x1fff; let mut he = e as u32;
    if rem > 0x1000 || (rem == 0x1000 && (hm & 1) == 1) { hm += 1; if hm == 0x400 { hm = 0; he += 1; if he >= 31 { return sign | 0x7c00; } } }
    sign | ((he as u16) << 10) | hm as u16
}
pub fn bf16_to_f32(h: u16) -> f32 { f32::from_bits((h as u32) << 16) }
pub fn f32_to_bf16(f: f32) -> u16 {
    if f.is_nan() { return 0x7fc0; }
    let b = f.to_bits(); ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// exp(x) with ~1e-7 relative error, written so LLVM vectorizes it (SSE/AVX/WASM SIMD).
#[inline(always)]
pub fn fexp(x: f32) -> f32 {
    let x = x.max(-87.0).min(88.0);
    let k = (x * 1.442_695_f32).round();
    let r = x - k * 0.693_145_75 - k * 1.428_606_8e-6;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_664 + r * (0.008_333_345 + r * 0.001_388_888_9)))));
    p * f32::from_bits(((k as i32 + 127) as u32) << 23)
}
#[inline(always)]
pub fn fsigmoid(x: f32) -> f32 { 1.0 / (1.0 + fexp(-x)) }
/// Vectorizable sum (8 partial accumulators).
#[inline]
pub fn vsum(x: &[f32]) -> f32 {
    let mut a = [0f32; 8]; let ch = x.chunks_exact(8); let rem = ch.remainder();
    for c in ch { for i in 0..8 { a[i] += c[i] } }
    let mut s = a.iter().sum::<f32>(); for v in rem { s += v } s
}
#[inline]
pub fn vmax(x: &[f32]) -> f32 {
    let mut a = [f32::NEG_INFINITY; 8]; let ch = x.chunks_exact(8); let rem = ch.remainder();
    for c in ch { for i in 0..8 { a[i] = if c[i] > a[i] { c[i] } else { a[i] } } }
    let mut m = a.iter().cloned().fold(f32::NEG_INFINITY, f32::max); for v in rem { m = m.max(*v) } m
}
#[inline]
pub fn vdot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 8]; let n = a.len().min(b.len()); let m = n / 8 * 8;
    for i in (0..m).step_by(8) { for j in 0..8 { s[j] += a[i + j] * b[i + j] } }
    let mut t = s.iter().sum::<f32>(); for i in m..n { t += a[i] * b[i] } t
}
/// In place: x = exp(x - mx) over the slice; returns the sum.
#[inline]
pub fn exp_sub_sum(x: &mut [f32], mx: f32) -> f32 { for v in x.iter_mut() { *v = fexp(*v - mx) } vsum(x) }

thread_local! { pub static SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = std::cell::RefCell::new((Vec::new(), Vec::new())); }
/// Two thread-local scratch buffers of at least n floats each.
pub fn with_scratch<R>(n: usize, f: impl FnOnce(&mut [f32], &mut [f32]) -> R) -> R {
    SCRATCH.with(|s| { let mut s = s.borrow_mut(); let (a, b) = &mut *s; if a.len() < n { a.resize(n, 0.0) } if b.len() < n { b.resize(n, 0.0) } f(&mut a[..n], &mut b[..n]) })
}

/// Optional coarse profiler (set PYTHIA_PROF=1 natively).
pub mod prof {
    use std::sync::atomic::{AtomicU64, Ordering};
    pub static T: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
    pub const NAMES: [&str; 12] = ["gemm", "attn_fwd", "attn_bwd", "rms", "swiglu", "rope", "head", "lora", "embed", "bias", "lin_bwd", "other"];
    #[cfg(not(target_arch = "wasm32"))]
    pub struct G(usize, std::time::Instant);
    #[cfg(not(target_arch = "wasm32"))]
    impl Drop for G { fn drop(&mut self) { T[self.0].fetch_add(self.1.elapsed().as_nanos() as u64, Ordering::Relaxed); } }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn g(i: usize) -> G { G(i, std::time::Instant::now()) }
    #[cfg(target_arch = "wasm32")]
    pub fn g(_i: usize) {}
    pub fn report() -> String { NAMES.iter().zip(T.iter()).map(|(n, t)| format!("{n}={:.2}s", t.load(Ordering::Relaxed) as f64 / 1e9)).collect::<Vec<_>>().join(" ") }
}
