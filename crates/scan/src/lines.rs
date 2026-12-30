//! From the map of the first network, where each point says how likely it is to be in the middle of a line, to the lines.
/// A line of text: its middle, how long and how high it is, and how much it leans.
#[derive(Clone, Debug)] pub struct Quad { pub x: f32, pub y: f32, pub wide: f32, pub high: f32, pub angle: f32 }
impl Quad {
    /// On a picture that is `kx` times as wide and `ky` times as high.
    pub fn stretched(&self, kx: f32, ky: f32) -> Quad { let (c, s) = (self.angle.cos(), self.angle.sin()); let (ux, uy) = (c * kx, s * ky); let l = (ux * ux + uy * uy).sqrt(); let (vx, vy) = (-s * kx, c * ky); Quad { x: self.x * kx, y: self.y * ky, wide: self.wide * l, high: self.high * (vx * vx + vy * vy).sqrt(), angle: uy.atan2(ux) } }
}
const INK: f32 = 0.2;
const SURE: f32 = 0.4;
const GROW: f32 = 1.5;

pub fn quads(m: &[f32], w: usize, h: usize) -> Vec<Quad> {
    let mut seen = vec![false; m.len()]; let mut out = vec![]; let mut stack = vec![];
    for i in 0..m.len() { if seen[i] || m[i] <= INK { continue } let (mut rim, mut n, mut sum) = (vec![], 0usize, 0f32); seen[i] = true; stack.push(i);
        while let Some(i) = stack.pop() { let (x, y) = (i % w, i / w); n += 1; sum += m[i]; let mut edge = x == 0 || y == 0 || x + 1 == w || y + 1 == h; for dy in -1i32..=1 { for dx in -1i32..=1 { let (a, b) = (x as i32 + dx, y as i32 + dy); if a < 0 || b < 0 || a >= w as i32 || b >= h as i32 { continue } let j = b as usize * w + a as usize; if m[j] <= INK { edge = true } else if !seen[j] { seen[j] = true; stack.push(j) } } } if edge { rim.push((x as f32 + 0.5, y as f32 + 0.5)) } }
        if n < 10 || sum / (n as f32) < SURE { continue } let Some((mut q, area)) = smallest(&rim) else { continue }; if q.wide.min(q.high) < 2.0 { continue }
        // the network marks the heart of a line: it is made larger by as much as it was made smaller
        let _ = area; let grow = q.wide * q.high * GROW / (2.0 * (q.wide + q.high)); q.wide += 2.0 * grow; q.high += 2.0 * grow; out.push(q) }
    out
}
/// The smallest box around these points, whichever way it leans, with the longest side along the reading.
fn smallest(p: &[(f32, f32)]) -> Option<(Quad, f32)> {
    let hull = hull(p); if hull.len() < 2 { return None } let mut best: Option<(f32, Quad)> = None; let n = hull.len();
    for i in 0..n { let (a, b) = (hull[i], hull[(i + 1) % n]); let (dx, dy) = (b.0 - a.0, b.1 - a.1); let l = (dx * dx + dy * dy).sqrt(); if l < 1e-3 { continue } let (c, s) = (dx / l, dy / l); let (mut u0, mut u1, mut v0, mut v1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN); for q in &hull { let (u, v) = (q.0 * c + q.1 * s, q.1 * c - q.0 * s); u0 = u0.min(u); u1 = u1.max(u); v0 = v0.min(v); v1 = v1.max(v) }
        let area = (u1 - u0 + 1.0) * (v1 - v0 + 1.0); if best.as_ref().map_or(true, |b| area < b.0) { let (u, v) = ((u0 + u1) / 2.0, (v0 + v1) / 2.0); best = Some((area, Quad { x: u * c - v * s, y: u * s + v * c, wide: u1 - u0 + 1.0, high: v1 - v0 + 1.0, angle: s.atan2(c) })) } }
    let (area, mut q) = best?; use std::f32::consts::{FRAC_PI_2, PI}; // between -45 and 45 degrees, unless it stands up
    while q.angle > FRAC_PI_2 / 2.0 { q.angle -= FRAC_PI_2; std::mem::swap(&mut q.wide, &mut q.high) } while q.angle <= -FRAC_PI_2 / 2.0 { q.angle += FRAC_PI_2; std::mem::swap(&mut q.wide, &mut q.high) } let _ = PI;
    if q.wide < 3.0 * q.high && q.angle.abs() < 0.12 { let (x0, x1, y0, y1) = p.iter().fold((f32::MAX, f32::MIN, f32::MAX, f32::MIN), |a, p| (a.0.min(p.0), a.1.max(p.0), a.2.min(p.1), a.3.max(p.1))); q = Quad { x: (x0 + x1) / 2.0, y: (y0 + y1) / 2.0, wide: x1 - x0 + 1.0, high: y1 - y0 + 1.0, angle: 0.0 } } // a short word does not say how it leans
    Some((q, area))
}
fn hull(p: &[(f32, f32)]) -> Vec<(f32, f32)> {
    let mut p = p.to_vec(); p.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1))); p.dedup(); if p.len() < 3 { return p } let turn = |a: (f32, f32), b: (f32, f32), c: (f32, f32)| (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0); let mut h: Vec<(f32, f32)> = vec![];
    for q in &p { while h.len() > 1 && turn(h[h.len() - 2], h[h.len() - 1], *q) <= 0.0 { h.pop(); } h.push(*q) } let low = h.len() + 1; for q in p.iter().rev().skip(1) { while h.len() >= low && turn(h[h.len() - 2], h[h.len() - 1], *q) <= 0.0 { h.pop(); } h.push(*q) } h.pop(); h
}
