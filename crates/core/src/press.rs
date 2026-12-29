//! Weights in full brought down to 4, 5 or 6 bits, in the blocks that `block.rs` reads: Q4_K, Q5_K and Q6_K, as llama.cpp makes them.
//! Each scale is the best of ten that were tried, by least squares, and what is large counts more.
use crate::{block::{blocks, Fmt, S}, util::*};

type V = [f32; 8];
#[inline(always)] fn cut(x: f32, top: f32) -> f32 { let x = x.round_ties_even(); let x = if x > 0.0 { x } else { 0.0 }; if x < top { x } else { top } }
// Eight groups of weights at a time, side by side: `x[i][g]` is weight `i` of group `g`, and no sum ever goes across.
wide! {
    /// Groups of 32 weights as `scale * q - low`, q from 0 to `top`.
    fn both(x: &[V; 32], top: f32, from: f32, steps: usize, scale: &mut V, low: &mut V) {
        let (mut lo, mut hi, mut m) = ([0f32; 8], [f32::MIN; 8], [0f32; 8]); for x in x { for g in 0..8 { let v = x[g]; lo[g] = if v < lo[g] { v } else { lo[g] }; hi[g] = if v > hi[g] { v } else { hi[g] }; m[g] += v * v } } for g in 0..8 { m[g] = (m[g] / 32.0).sqrt() }
        let (mut w, mut sw, mut sx) = ([[0f32; 8]; 32], [0f32; 8], [0f32; 8]); for (w, x) in w.iter_mut().zip(x) { for g in 0..8 { w[g] = m[g] + x[g].abs(); sw[g] += w[g]; sx[g] += w[g] * x[g] } }
        let (mut best, mut q) = ([f32::MAX; 8], [[0f32; 8]; 32]); *scale = [0.0; 8]; for g in 0..8 { low[g] = -lo[g] }
        for s in 0..=steps { let mut k = [0f32; 8]; for g in 0..8 { let d = hi[g] - lo[g]; k[g] = if d > 0.0 { (from + 0.2 * s as f32 + top) / d } else { 0.0 } }
            let (mut l, mut ll, mut xl) = ([0f32; 8], [0f32; 8], [0f32; 8]); for ((q, x), w) in q.iter_mut().zip(x).zip(&w) { for g in 0..8 { let v = cut(k[g] * (x[g] - lo[g]), top); q[g] = v; let a = w[g] * v; l[g] += a; ll[g] += a * v; xl[g] += a * x[g] } }
            let (mut a, mut b, mut e) = ([0f32; 8], [0f32; 8], [0f32; 8]); for g in 0..8 { let det = sw[g] * ll[g] - l[g] * l[g]; let (y, z) = ((sw[g] * xl[g] - sx[g] * l[g]) / det, (ll[g] * sx[g] - l[g] * xl[g]) / det); a[g] = if z > 0.0 { xl[g] / ll[g] } else { y }; b[g] = if z > 0.0 { 0.0 } else { z }; if !(det > 0.0) { e[g] = f32::INFINITY } }
            for ((q, x), w) in q.iter().zip(x).zip(&w) { for g in 0..8 { let d = a[g] * q[g] + b[g] - x[g]; e[g] += w[g] * d * d } }
            for g in 0..8 { let better = e[g] < best[g]; best[g] = if better { e[g] } else { best[g] }; scale[g] = if better { a[g] } else { scale[g] }; low[g] = if better { -b[g] } else { low[g] } } }
    }
    /// Groups of 16 weights as `scale * q`, q from -32 to 31.
    fn even(x: &[V; 16], out: &mut V) {
        let mut m = [0f32; 8]; for x in x { for g in 0..8 { m[g] = if x[g].abs() > m[g].abs() { x[g] } else { m[g] } } } let mut best = [0f32; 8]; *out = [0.0; 8];
        for s in 0..10 { let mut k = [0f32; 8]; for g in 0..8 { k[g] = if m[g] != 0.0 { -(32.0 + 0.2 * (s as f32 - 4.5)) / m[g] } else { 0.0 } } let (mut xl, mut ll) = ([0f32; 8], [0f32; 8]); for x in x { for g in 0..8 { let q = cut(k[g] * x[g] + 32.0, 63.0) - 32.0; let w = x[g] * x[g] * q; xl[g] += w * x[g]; ll[g] += w * q } }
            for g in 0..8 { let y = xl[g] / ll[g]; let e = xl[g] * y; let better = e > best[g]; best[g] = if better { e } else { best[g] }; out[g] = if better { y } else { out[g] } } }
    }
    /// 256 weights as whole numbers from 0 to `top`: (x + b) k, `b` and `k` changing every `per`.
    fn whole(x: &[f32; S], per: usize, k: &[f32], b: &[f32], top: f32, o: &mut [u8; S]) { for (((x, o), k), b) in x.chunks_exact(per).zip(o.chunks_exact_mut(per)).zip(k).zip(b) { for (o, x) in o.iter_mut().zip(x) { *o = unsafe { cut((x + b) * k, top).to_int_unchecked::<i32>() } as u8 } } }
}
/// Group after group, to side by side.
fn aside<const N: usize>(x: &[f32]) -> [V; N] { std::array::from_fn(|i| std::array::from_fn(|g| x[g * N + i])) }

/// The rows of a matrix in one of these formats.
pub fn press(f: Fmt, w: &[f32], cols: usize) -> Vec<u8> {
    assert!(w.len() % cols == 0); blocks(f, w.len() / cols, cols, |r, k, o| { let mut x = [0f32; S]; let w = &w[r * cols + k * S..(r * cols + k * S + S).min((r + 1) * cols)]; x[..w.len()].copy_from_slice(w); if f == Fmt::Q6K { six(&x, o) } else { few(&x, if f == Fmt::Q5K { 31.0 } else { 15.0 }, o) } })
}
fn few(x: &[f32; S], top: f32, o: &mut [u8]) {
    let (from, steps) = if top > 15.0 { (-0.6, 7) } else { (-1.0, 9) }; let (mut sc, mut lo) = ([0f32; 8], [0f32; 8]); both(&aside::<32>(x), top, from, steps, &mut sc, &mut lo);
    let most = |s: &V| f32_to_f16(s.iter().fold(0f32, |a, s| a.max(*s)) / 63.0); let (d, m) = (most(&sc), most(&lo)); o[..2].copy_from_slice(&d.to_le_bytes()); o[2..4].copy_from_slice(&m.to_le_bytes()); let (d, m) = (f16_to_f32(d), f16_to_f32(m)); let near = |x: f32, d: f32| if d > 0.0 { (x / d).round().clamp(0.0, 63.0) as u8 } else { 0 };
    let (mut k, mut b) = ([0f32; 8], [0f32; 8]); for g in 0..8 { let (s, l) = (near(sc[g], d), near(lo[g], m)); let j = g % 4; if g < 4 { o[4 + j] |= s; o[8 + j] |= l } else { o[4 + j] |= s >> 4 << 6; o[8 + j] |= l >> 4 << 6; o[12 + j] |= s & 15 | (l & 15) << 4 } if s > 0 { k[g] = 1.0 / (d * s as f32); b[g] = m * l as f32 } }
    let mut q = [0u8; S]; whole(x, 32, &k, &b, top, &mut q); let (h, l) = o[16..].split_at_mut(if top > 15.0 { 32 } else { 0 });
    for (j, (l, q)) in l.chunks_exact_mut(32).zip(q.chunks_exact(64)).enumerate() { for i in 0..32 { l[i] = q[i] & 15 | q[i + 32] << 4 } if top > 15.0 { for i in 0..32 { h[i] |= (q[i] >> 4) << (2 * j) | (q[i + 32] >> 4) << (2 * j + 1) } } }
}
fn six(x: &[f32; S], o: &mut [u8]) {
    let mut s = [0f32; 16]; for h in 0..2 { let mut v = [0f32; 8]; even(&aside::<16>(&x[h * 128..]), &mut v); s[h * 8..h * 8 + 8].copy_from_slice(&v) } let most = s.iter().fold(0f32, |a, s| if s.abs() > a.abs() { *s } else { a }); let d = f32_to_f16(most / -128.0); o[208..].copy_from_slice(&d.to_le_bytes()); let d = f16_to_f32(d); if d == 0.0 { return }
    let (mut k, mut b) = ([0f32; 16], [0f32; 16]); for g in 0..16 { let a = (s[g] / d).round().clamp(-128.0, 127.0) as i8; o[192 + g] = a as u8; if a != 0 { let a = d * a as f32; k[g] = 1.0 / a; b[g] = 32.0 * a } } let mut q = [0u8; S]; whole(x, 16, &k, &b, 63.0, &mut q);
    for h in 0..2 { let q = &q[h * 128..h * 128 + 128]; for i in 0..32 { let (a, b, c, e) = (q[i], q[i + 32], q[i + 64], q[i + 96]); o[h * 64 + i] = a & 15 | c << 4; o[h * 64 + 32 + i] = b & 15 | e << 4; o[128 + h * 32 + i] = a >> 4 | b >> 4 << 2 | c >> 4 << 4 | e >> 4 << 6 } }
}

#[cfg(test)]
mod tests {
    use super::*; use crate::gguf;
    /// What is written is what the reader of these files finds, close to the weights: how close, for each number of bits.
    #[test]
    fn close_to_the_weights() {
        let mut r = Rng::new(9); let cols = 640; let w: Vec<f32> = (0..7 * cols).map(|i| r.normal() as f32 * 0.03 + if i % 300 < 32 { 0.02 } else { 0.0 }).collect();
        for (f, dt, near) in [(Fmt::Q4K, "Q4_K", 0.075), (Fmt::Q5K, "Q5_K", 0.037), (Fmt::Q6K, "Q6_K", 0.02)] { let b = press(f, &w, cols); let y = gguf::unpack(dt, &b).unwrap(); let (mut e, mut a) = (0f32, 0f32); for r in 0..7 { for c in 0..cols { let (x, y) = (w[r * cols + c], y[r * 768 + c]); e += (x - y) * (x - y); a += x * x } } let miss = (e / a).sqrt(); assert!(miss < near, "{dt}: {miss}") }
    }
}
