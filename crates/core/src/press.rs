//! Weights in full brought down to 4, 5 or 6 bits, in the blocks that `block.rs` reads: Q4_K, Q5_K and Q6_K, as llama.cpp makes them.
//! Each scale is the best of some twenty that were tried, by least squares, and what is large counts more.
use crate::{block::{blocks, Fmt, S}, util::*};

wide! {
    /// 32 weights as `scale * q - low`, q from 0 to `top`.
    fn both(x: &[f32; 32], w: &[f32; 32], top: f32, from: f32, steps: usize, out: &mut [f32; 2]) {
        let (mut lo, mut hi, mut sw, mut sx) = (0f32, f32::MIN, 0f32, 0f32); for i in 0..32 { lo = lo.min(x[i]); hi = hi.max(x[i]); sw += w[i]; sx += w[i] * x[i] } if hi <= lo { *out = [0.0, -lo]; return }
        let miss = |a: f32, b: f32, q: &[f32; 32]| { let mut e = 0f32; for i in 0..32 { let d = a * q[i] + b - x[i]; e += w[i] * d * d } e }; let cut = |k: f32| -> [f32; 32] { let mut q = [0f32; 32]; for i in 0..32 { q[i] = (k * (x[i] - lo)).round_ties_even().clamp(0.0, top) } q };
        let k = top / (hi - lo); let mut best = (miss(1.0 / k, lo, &cut(k)), 1.0 / k, lo);
        for s in 0..=steps { let q = cut((from + 0.1 * s as f32 + top) / (hi - lo)); let (mut l, mut ll, mut xl) = (0f32, 0f32, 0f32); for i in 0..32 { let a = w[i] * q[i]; l += a; ll += a * q[i]; xl += a * x[i] }
            let det = sw * ll - l * l; if det <= 0.0 { continue } let (mut a, mut b) = ((sw * xl - sx * l) / det, (ll * sx - l * xl) / det); if b > 0.0 { b = 0.0; a = xl / ll } let e = miss(a, b, &q); if e < best.0 { best = (e, a, b) } }
        *out = [best.1, -best.2]
    }
    /// 16 weights as `scale * q`, q from -32 to 31.
    fn even(x: &[f32; 16], out: &mut f32) {
        let mut m = 0f32; for x in x { if x.abs() > m.abs() { m = *x } } if m == 0.0 { *out = 0.0; return } let mut best = (0f32, 0f32);
        for s in 0..19 { let k = -(32.0 + 0.1 * (s as f32 - 9.0)) / m; let (mut xl, mut ll) = (0f32, 0f32); for i in 0..16 { let q = (k * x[i]).round_ties_even().clamp(-32.0, 31.0); let w = x[i] * x[i]; xl += w * x[i] * q; ll += w * q * q } if ll > 0.0 && xl * xl > best.0 * ll { best = (xl * xl / ll, xl / ll) } }
        *out = best.1
    }
}

/// The rows of a matrix in one of these formats.
pub fn press(f: Fmt, w: &[f32], cols: usize) -> Vec<u8> {
    assert!(w.len() % cols == 0); blocks(f, w.len() / cols, cols, |r, k, o| { let mut x = [0f32; S]; let w = &w[r * cols + k * S..(r * cols + k * S + S).min((r + 1) * cols)]; x[..w.len()].copy_from_slice(w); if f == Fmt::Q6K { six(&x, o) } else { few(&x, if f == Fmt::Q5K { 31.0 } else { 15.0 }, o) } })
}
fn few(x: &[f32; S], top: f32, o: &mut [u8]) {
    let (from, steps) = if top > 15.0 { (-0.5, 15) } else { (-1.0, 20) }; let mut s = [[0f32; 2]; 8]; for (x, s) in x.as_chunks::<32>().0.iter().zip(&mut s) { let mean = (x.iter().map(|x| x * x).sum::<f32>() / 32.0).sqrt(); both(x, &std::array::from_fn(|i| mean + x[i].abs()), top, from, steps, s) }
    let most = |i: usize| s.iter().fold(0f32, |a, s| a.max(s[i])); let (d, m) = (f32_to_f16(most(0) / 63.0), f32_to_f16(most(1) / 63.0)); o[..2].copy_from_slice(&d.to_le_bytes()); o[2..4].copy_from_slice(&m.to_le_bytes()); let (d, m) = (f16_to_f32(d), f16_to_f32(m)); let near = |x: f32, d: f32| if d > 0.0 { (x / d).round().clamp(0.0, 63.0) as u8 } else { 0 };
    let n = o.len(); for (g, x) in x.chunks_exact(32).enumerate() { let (a, b) = (near(s[g][0], d), near(s[g][1], m)); let j = g % 4; if g < 4 { o[4 + j] |= a; o[8 + j] |= b } else { o[4 + j] |= a >> 4 << 6; o[8 + j] |= b >> 4 << 6; o[12 + j] |= a & 15 | (b & 15) << 4 }
        let (a, b) = (d * a as f32, m * b as f32); for (i, x) in x.iter().enumerate() { let q = if a > 0.0 { ((x + b) / a).round().clamp(0.0, top) as u8 } else { 0 }; o[n - 128 + g / 2 * 32 + i] |= (q & 15) << (g % 2 * 4); if top > 15.0 { o[16 + i] |= (q >> 4) << g } } }
}
fn six(x: &[f32; S], o: &mut [u8]) {
    let mut s = [0f32; 16]; for (x, s) in x.as_chunks::<16>().0.iter().zip(&mut s) { even(x, s) } let most = s.iter().fold(0f32, |a, s| if s.abs() > a.abs() { *s } else { a }); let d = f32_to_f16(most / -128.0); o[208..].copy_from_slice(&d.to_le_bytes()); let d = f16_to_f32(d); if d == 0.0 { return }
    for (g, x) in x.chunks_exact(16).enumerate() { let a = (s[g] / d).round().clamp(-128.0, 127.0) as i8; o[192 + g] = a as u8; let a = d * a as f32; for (i, x) in x.iter().enumerate() { let q = if a != 0.0 { ((x / a).round().clamp(-32.0, 31.0) + 32.0) as u8 } else { 32 }; let (at, p) = (g % 2 * 16 + i, g % 8 / 2); let h = g / 8;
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
