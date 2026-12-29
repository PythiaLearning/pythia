//! Weights in full brought down to 4, 5 or 6 bits, in the blocks that `block.rs` reads: Q4_K, Q5_K and Q6_K, as llama.cpp makes them.
//! Each scale is the best of ten that were tried, by least squares, and what is large counts more.
use crate::{block::{blocks, Fmt, S}, util::*};

/// The sum of what is in `t`, in eight lanes: the compiler does not do that by itself, since it would change the last bits.
#[inline(always)] fn sum(t: &[f32]) -> f32 { let mut v = [0f32; 8]; for c in t.chunks_exact(8) { for i in 0..8 { v[i] += c[i] } } ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7])) }
#[inline(always)] fn cut(x: f32, top: f32) -> f32 { let x = x.round_ties_even(); let x = if x > 0.0 { x } else { 0.0 }; if x < top { x } else { top } }
/// How far `a q + b` is from the weights.
#[inline(always)] fn miss(x: &[f32; 32], w: &[f32; 32], q: &[f32; 32], a: f32, b: f32) -> f32 { let mut e = [0f32; 32]; for i in 0..32 { let d = a * q[i] + b - x[i]; e[i] = w[i] * d * d } sum(&e) }
/// The three sums the best line through the weights needs.
#[inline(always)] fn line(x: &[f32; 32], w: &[f32; 32], q: &[f32; 32]) -> (f32, f32, f32) { let (mut l, mut ll, mut xl) = ([0f32; 32], [0f32; 32], [0f32; 32]); for i in 0..32 { l[i] = w[i] * q[i] } for i in 0..32 { ll[i] = l[i] * q[i] } for i in 0..32 { xl[i] = l[i] * x[i] } (sum(&l), sum(&ll), sum(&xl)) }
/// (x + b) k, as whole numbers from 0 to `top`.
#[inline(always)] fn cuts(x: &[f32; 32], k: f32, b: f32, top: f32) -> [f32; 32] { let mut q = [0f32; 32]; for i in 0..32 { q[i] = cut((x[i] + b) * k, top) } q }
wide! {
    /// 32 weights as `scale * q - low`, q from 0 to `top`.
    fn both(x: &[f32; 32], top: f32, from: f32, steps: usize, out: &mut [f32; 2]) {
        let one = [1f32; 32]; let mean = (line(x, &one, x).1 / 32.0).sqrt(); let mut w = [0f32; 32]; for i in 0..32 { w[i] = mean + x[i].abs() } let (sw, _, sx) = line(x, &w, &one);
        let (mut lo, mut hi) = ([0f32; 8], [f32::MIN; 8]); for c in x.chunks_exact(8) { for i in 0..8 { let v = c[i]; lo[i] = if v < lo[i] { v } else { lo[i] }; hi[i] = if v > hi[i] { v } else { hi[i] } } } let (lo, hi) = (lo.iter().fold(0f32, |a, b| a.min(*b)), hi.iter().fold(f32::MIN, |a, b| a.max(*b))); if hi <= lo { *out = [0.0, -lo]; return }
        let k = top / (hi - lo); let mut best = (miss(x, &w, &cuts(x, k, -lo, top), 1.0 / k, lo), 1.0 / k, lo);
        for s in 0..=steps { let q = cuts(x, (from + 0.2 * s as f32 + top) / (hi - lo), -lo, top); let (l, ll, xl) = line(x, &w, &q);
            let det = sw * ll - l * l; if det <= 0.0 { continue } let (mut a, mut b) = ((sw * xl - sx * l) / det, (ll * sx - l * xl) / det); if b > 0.0 { b = 0.0; a = xl / ll } let e = miss(x, &w, &q, a, b); if e < best.0 { best = (e, a, b) } }
        *out = [best.1, -best.2]
    }
    /// 32 weights as whole numbers from 0 to `top`: (x + b) k.
    fn whole(x: &[f32; 32], k: f32, b: f32, top: f32, o: &mut [u8; 32]) { let q = cuts(x, k, b, top); for i in 0..32 { o[i] = unsafe { q[i].to_int_unchecked::<i32>() } as u8 } }
    /// 16 weights as `scale * q`, q from -32 to 31.
    fn even(x: &[f32; 16], out: &mut f32) {
        let mut m = 0f32; for x in x { if x.abs() > m.abs() { m = *x } } if m == 0.0 { *out = 0.0; return } let mut best = (0f32, 0f32);
        for s in 0..10 { let k = -(32.0 + 0.2 * (s as f32 - 4.5)) / m; let (mut q, mut xl, mut ll) = ([0f32; 16], [0f32; 16], [0f32; 16]); for i in 0..16 { q[i] = cut(k * x[i] + 32.0, 63.0) - 32.0 } for i in 0..16 { xl[i] = x[i] * x[i] * x[i] * q[i] } for i in 0..16 { ll[i] = x[i] * x[i] * q[i] * q[i] } let (xl, ll) = (sum(&xl), sum(&ll)); if ll > 0.0 && xl * xl > best.0 * ll { best = (xl * xl / ll, xl / ll) } }
        *out = best.1
    }
}

/// The rows of a matrix in one of these formats.
pub fn press(f: Fmt, w: &[f32], cols: usize) -> Vec<u8> {
    assert!(w.len() % cols == 0); blocks(f, w.len() / cols, cols, |r, k, o| { let mut x = [0f32; S]; let w = &w[r * cols + k * S..(r * cols + k * S + S).min((r + 1) * cols)]; x[..w.len()].copy_from_slice(w); if f == Fmt::Q6K { six(&x, o) } else { few(&x, if f == Fmt::Q5K { 31.0 } else { 15.0 }, o) } })
}
fn few(x: &[f32; S], top: f32, o: &mut [u8]) {
    let (from, steps) = if top > 15.0 { (-0.5, 7) } else { (-1.0, 9) }; let mut s = [[0f32; 2]; 8]; for (x, s) in x.as_chunks::<32>().0.iter().zip(&mut s) { both(x, top, from, steps, s) }
    let most = |i: usize| s.iter().fold(0f32, |a, s| a.max(s[i])); let (d, m) = (f32_to_f16(most(0) / 63.0), f32_to_f16(most(1) / 63.0)); o[..2].copy_from_slice(&d.to_le_bytes()); o[2..4].copy_from_slice(&m.to_le_bytes()); let (d, m) = (f16_to_f32(d), f16_to_f32(m)); let near = |x: f32, d: f32| if d > 0.0 { (x / d).round().clamp(0.0, 63.0) as u8 } else { 0 };
    let n = o.len(); for (g, x) in x.as_chunks::<32>().0.iter().enumerate() { let (a, b) = (near(s[g][0], d), near(s[g][1], m)); let j = g % 4; if g < 4 { o[4 + j] |= a; o[8 + j] |= b } else { o[4 + j] |= a >> 4 << 6; o[8 + j] |= b >> 4 << 6; o[12 + j] |= a & 15 | (b & 15) << 4 }
        let (a, b) = (d * a as f32, m * b as f32); let mut q = [0u8; 32]; if a > 0.0 { whole(x, 1.0 / a, b, top, &mut q) } for (i, q) in q.iter().enumerate() { o[n - 128 + g / 2 * 32 + i] |= (q & 15) << (g % 2 * 4); if top > 15.0 { o[16 + i] |= (q >> 4) << g } } }
}
fn six(x: &[f32; S], o: &mut [u8]) {
    let mut s = [0f32; 16]; for (x, s) in x.as_chunks::<16>().0.iter().zip(&mut s) { even(x, s) } let most = s.iter().fold(0f32, |a, s| if s.abs() > a.abs() { *s } else { a }); let d = f32_to_f16(most / -128.0); o[208..].copy_from_slice(&d.to_le_bytes()); let d = f16_to_f32(d); if d == 0.0 { return }
    for g in 0..16 { let a = (s[g] / d).round().clamp(-128.0, 127.0) as i8; o[192 + g] = a as u8; let a = d * a as f32; let (mut v, mut q) = ([0f32; 32], [32u8; 32]); if a != 0.0 { v[..16].copy_from_slice(&x[g * 16..g * 16 + 16]); whole(&v, 1.0 / a, 32.0 * a, 63.0, &mut q) } for (i, q) in q[..16].iter().enumerate() { let (at, p) = (g % 2 * 16 + i, g % 8 / 2); let h = g / 8;
        o[h * 64 + p % 2 * 32 + at] |= (q & 15) << (p / 2 * 4); o[128 + h * 32 + at] |= (q >> 4) << (2 * p) } }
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
