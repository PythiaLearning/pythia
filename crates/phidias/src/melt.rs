//! Shapes that melt into one another, as in clay, and the fur that can grow on them.
//! Each shape is known by how far a point is from it; the distances are joined smoothly, and the surface is where the sum is zero.
use std::collections::HashMap;
use crate::{geom::*, math::*, scene::Mat};
use crate::trace::{noise, smooth};
use std::rc::Rc;

/// How far a point is from a shape, in the shape's own frame.
#[derive(Clone, Debug)]
pub enum Field { Ball(V3), Box(V3, f32), /** radius below, above, height, how round */ Cone(f32, f32, f32, f32), Tube(Vec<(V3, f32)>), Lathe(Vec<(f32, f32)>), Torus(f32, f32) }
#[derive(Clone, Debug)]
pub struct Part { pub f: Field, pub inv: M34, /** the smallest scale of its place */ pub k: f32, pub bounds: Aabb, pub mat: Rc<Mat>, /** takes away instead of adding */ pub cut: bool }
type Bare = (Field, M34, f32, Aabb);

fn segment(p: V3, a: (V3, f32), b: (V3, f32)) -> f32 { let ab = b.0 - a.0; let l = ab.dot(ab).max(1e-12); let t = ((p - a.0).dot(ab) / l).clamp(0.0, 1.0); (p - a.0 - ab * t).len() - (a.1 + (b.1 - a.1) * t) }
impl Field {
    pub fn at(&self, p: V3) -> f32 {
        match self {
            Field::Ball(r) => { let q = v3(p.x / r.x, p.y / r.y, p.z / r.z); let k0 = q.len(); let k1 = v3(q.x / r.x, q.y / r.y, q.z / r.z).len(); if k1 < 1e-9 { -r.x.min(r.y).min(r.z) } else { k0 * (k0 - 1.0) / k1 } }
            Field::Box(h, r) => { let q = v3(p.x.abs() - h.x + r, p.y.abs() - h.y + r, p.z.abs() - h.z + r); v3(q.x.max(0.0), q.y.max(0.0), q.z.max(0.0)).len() + q.top().min(0.0) - r }
            Field::Cone(r0, r1, h, rd) => { let q = ((p.x * p.x + p.z * p.z).sqrt(), p.y); let h2 = h * 0.5 - rd; let (a, b) = ((r0 - rd).max(0.0), (r1 - rd).max(0.0)); let ca = (q.0 - q.0.min(if q.1 < 0.0 { a } else { b }), q.1.abs() - h2); let k = (b - a, 2.0 * h2); let t = (((b - q.0) * k.0 + (h2 - q.1) * k.1) / (k.0 * k.0 + k.1 * k.1).max(1e-12)).clamp(0.0, 1.0); let cb = (q.0 - b + k.0 * t, q.1 - h2 + k.1 * t); let s = if cb.0 < 0.0 && ca.1 < 0.0 { -1.0 } else { 1.0 }; s * (ca.0 * ca.0 + ca.1 * ca.1).min(cb.0 * cb.0 + cb.1 * cb.1).sqrt() - rd }
            Field::Tube(v) => v.windows(2).map(|w| segment(p, w[0], w[1])).fold(f32::MAX, f32::min),
            Field::Torus(r, k) => (((p.x * p.x + p.z * p.z).sqrt() - r).powi(2) + p.y * p.y).sqrt() - k,
            Field::Lathe(v) => { let q = ((p.x * p.x + p.z * p.z).sqrt(), p.y); let n = v.len(); let mut d = f32::MAX; let mut inside = false; for i in 0..n { let (a, b) = (v[i], v[(i + 1) % n]); let e = (b.0 - a.0, b.1 - a.1); let w = (q.0 - a.0, q.1 - a.1); let t = ((w.0 * e.0 + w.1 * e.1) / (e.0 * e.0 + e.1 * e.1).max(1e-12)).clamp(0.0, 1.0); let c = (w.0 - e.0 * t, w.1 - e.1 * t); if !(a.0 <= 1e-6 && b.0 <= 1e-6) { d = d.min(c.0 * c.0 + c.1 * c.1) } if (a.1 > q.1) != (b.1 > q.1) && q.0 < e.0 * (q.1 - a.1) / e.1 + a.0 { inside = !inside } } if inside { -d.sqrt() } else { d.sqrt() } }
        }
    }
    /// The curve that a tube follows, in short steps.
    pub fn tube(pts: &[(V3, f32)]) -> Field {
        let n = pts.len(); let mut q = vec![]; let at = |i: isize| { let k = i.clamp(0, n as isize - 1) as usize; let p = pts[k]; if i < 0 { (pts[0].0 * 2.0 - pts[1].0, p.1) } else if i >= n as isize { (pts[n - 1].0 * 2.0 - pts[n - 2].0, p.1) } else { p } };
        if n == 2 { return Field::Tube(pts.to_vec()) } for i in 0..n - 1 { let (a, b, c, d) = (at(i as isize - 1), at(i as isize), at(i as isize + 1), at(i as isize + 2)); for s in 0..9 { let t = s as f32 / 9.0; let p = (b.0 * 2.0 + (c.0 - a.0) * t + (a.0 * 2.0 - b.0 * 5.0 + c.0 * 4.0 - d.0) * (t * t) + (b.0 * 3.0 - a.0 - c.0 * 3.0 + d.0) * (t * t * t)) * 0.5; q.push((p, b.1 + (c.1 - b.1) * t * t * (3.0 - 2.0 * t))) } } q.push(pts[n - 1]); Field::Tube(q)
    }
}

fn join(a: f32, b: f32, k: f32) -> f32 { let h = (k - (a - b).abs()).max(0.0) / k; a.min(b) - h * h * h * k / 6.0 }

/// One surface for all the parts, cut where the matter changes. `fur`: how long it is; `bare`: where there is none, a place and how far around.
pub fn melt(parts: &[Part], k: f32, cells: f32) -> Vec<(usize, Mesh)> {
    let (gone, parts): (Vec<Part>, Vec<Part>) = parts.iter().cloned().partition(|p| p.cut); if parts.is_empty() { return vec![] } let parts = &parts[..];
    let mut b = Aabb::NONE; for p in parts { b.join(&p.bounds) } let c = (b.hi - b.lo).top() / cells; let mats: Vec<Rc<Mat>> = { let mut v: Vec<Rc<Mat>> = vec![]; for p in parts { if !v.iter().any(|m| **m == *p.mat) { v.push(p.mat.clone()) } } v }; let of: Vec<usize> = parts.iter().map(|p| mats.iter().position(|m| **m == *p.mat).unwrap()).collect(); let k = k.max(c * 0.5);
    let bits: Vec<Bare> = parts.iter().map(|p| (p.f.clone(), p.inv, p.k, p.bounds)).collect(); let gone: Vec<Bare> = gone.iter().map(|p| (p.f.clone(), p.inv, p.k, p.bounds)).collect(); let to = |x: &Bare, p: V3| x.0.at(x.1.point(p)) * x.2;
    let near = |p: V3, x: &Bare| { let b = &x.3; let q = v3((b.lo.x - p.x).max(p.x - b.hi.x).max(0.0), (b.lo.y - p.y).max(p.y - b.hi.y).max(0.0), (b.lo.z - p.z).max(p.z - b.hi.z).max(0.0)); q.len() };
    let all = |p: V3| -> f32 { let mut d = f32::MAX; for x in &bits { let n = near(p, x); if n > d + k && d < f32::MAX { continue } let v = to(x, p).max(if n > k * 2.0 { n } else { -f32::MAX }); d = if d == f32::MAX { v } else { join(d, v, k) } } for x in &gone { if near(p, x) > c * 2.0 { continue } d = -join(-d, to(x, p), c * 1.5) } d };
    let whole = skin(&all, Aabb { lo: b.lo - V3::all(k * 0.3), hi: b.hi + V3::all(k * 0.3) }, c); if mats.len() == 1 { return vec![(0, whole)] }
    // each point belongs to the matter that is nearest, and the triangles in between are cut along the line
    let far: Vec<Vec<f32>> = whole.p.iter().map(|&p| { let mut v = vec![f32::MAX; mats.len()]; for (x, &m) in bits.iter().zip(&of) { v[m] = v[m].min(to(x, p)) } v }).collect(); let first = |v: &[f32]| (0..v.len()).min_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap(); let mut out: Vec<Mesh> = mats.iter().map(|_| Mesh::default()).collect(); let mut put = |m: usize, q: &[(V3, V3)]| { let o = &mut out[m]; let i: Vec<u32> = q.iter().map(|x| o.vert(x.0, x.1)).collect(); for j in 1..i.len().saturating_sub(1) { o.tri.push([i[0], i[j], i[j + 1]]) } };
    for t in &whole.tri { let v = t.map(|i| (whole.p[i as usize], whole.n[i as usize])); let own = t.map(|i| first(&far[i as usize])); if own[0] == own[1] && own[1] == own[2] { put(own[0], &v); continue } let (a, b) = if own[0] != own[1] { (own[0], own[1]) } else { (own[0], own[2]) }; if own.iter().any(|o| *o != a && *o != b) { put(own[0], &v); continue }
        let g = t.map(|i| far[i as usize][a] - far[i as usize][b]); for (m, s) in [(a, 1.0f32), (b, -1.0)] { let mut q = vec![]; for i in 0..3 { let j = (i + 1) % 3; let (x, y) = (g[i] * s, g[j] * s); if x <= 0.0 { q.push(v[i]) } if (x < 0.0) != (y < 0.0) && (x - y).abs() > 1e-12 { let t = (x / (x - y)).clamp(0.0, 1.0); q.push((v[i].0.mix(v[j].0, t), v[i].1.mix(v[j].1, t).norm())) } } if q.len() >= 3 { put(m, &q) } } }
    out.into_iter().enumerate().filter(|m| !m.1.tri.is_empty()).map(|(i, m)| (i, m.clean())).collect()
}
/// The matters of the parts, in the order that `melt` counts them.
pub fn matters(parts: &[Part]) -> Vec<Rc<Mat>> { let mut v: Vec<Rc<Mat>> = vec![]; for p in parts.iter().filter(|p| !p.cut) { if !v.iter().any(|m| **m == *p.mat) { v.push(p.mat.clone()) } } v }

struct Dice(u64);
impl Dice { fn one(&mut self) -> f32 { self.0 = self.0.wrapping_mul(0x5851f42d4c957f2d).wrapping_add(0x14057b7ef767814f); let x = (self.0 >> 33) as u32; (x ^ (x >> 15)) as f32 / 2147483648.0 % 1.0 } }
/// Hairs on a surface, in `tones` heaps so that they are not all of the same colour. They lie down and back, and are shorter near what is `bare`.
pub fn fur(m: &Mesh, long: f32, step: f32, tones: usize, bare: &[(V3, f32)], seed: u64) -> Vec<Mesh> {
    let mut o: Vec<Mesh> = (0..tones).map(|_| Mesh::default()).collect(); let mut d = Dice(seed.wrapping_mul(0x9e3779b97f4a7c15) | 1); let mut left = 0.0f32; let every = step * step;
    for t in &m.tri { let v = t.map(|i| m.p[i as usize]); let n = t.map(|i| m.n[i as usize]); let area = (v[1] - v[0]).cross(v[2] - v[0]).len() * 0.5; left += area / every; while left > 0.0 { left -= 1.0;
        if left < 0.0 && d.one() > left + 1.0 { continue } let (mut a, mut b) = (d.one(), d.one()); if a + b > 1.0 { a = 1.0 - a; b = 1.0 - b } let c = 1.0 - a - b; let p = v[0] * c + v[1] * a + v[2] * b; let nn = (n[0] * c + n[1] * a + n[2] * b).norm();
        let mut l = long * (0.65 + 0.5 * d.one()); for (q, r) in bare { let x = (p - *q).len(); l *= smooth(*r, *r * 1.9, x) } if l < long * 0.12 { continue }
        // which way it lies: down, a little to the back, and as its neighbours do
        let flow = v3(noise(p * 5.0) - 0.5, -0.9 + 0.5 * (noise(p * 4.0 + V3::all(9.0)) - 0.5), -0.35 + noise(p * 5.0 + V3::all(31.0)) - 0.5) + v3(d.one() - 0.5, d.one() - 0.5, d.one() - 0.5) * 0.7; let flat = flow - nn * flow.dot(nn); let flat = if flat.len() > 1e-4 { flat.norm() } else { basis(nn).0 };
        let up = nn * 0.62 + flat * 0.8; let mid = p + up.norm() * (l * 0.55); let end = mid + (up.norm() * 0.6 + flat * 0.6 + v3(0.0, -0.35, 0.0)).norm() * (l * 0.5); let w = up.cross(nn); let w = if w.len() > 1e-5 { w.norm() } else { basis(nn).0 }; let w = (w + nn * ((d.one() - 0.5) * 0.7)).norm() * (step * 0.62);
        let q = &mut o[(d.one() * tones as f32) as usize % tones]; let face = |x: V3, y: V3| { let f = w.cross(y - x).norm(); let f = if f.dot(nn) < 0.0 { -f } else { f }; (nn * 0.55 + f * 0.45).norm() }; let (f0, f1) = (face(p, mid), face(mid, end)); let base = p - nn * (step * 0.6);
        if long < 0.0225 { let i = [q.vert(base - w * 1.15, f0), q.vert(base + w * 1.15, f0), q.vert(end, f1)]; let g = (q.p[i[1] as usize] - q.p[i[0] as usize]).cross(q.p[i[2] as usize] - q.p[i[0] as usize]); q.tri.push(if g.dot(f0) >= 0.0 { i } else { [i[0], i[2], i[1]] }); continue } // a nap: one point is enough
        let i = [q.vert(base - w, f0), q.vert(base + w, f0), q.vert(mid + w * 0.8, f1), q.vert(mid - w * 0.8, f1), q.vert(end, f1)]; let g = (q.p[i[1] as usize] - q.p[i[0] as usize]).cross(q.p[i[2] as usize] - q.p[i[0] as usize]); if g.dot(f0) >= 0.0 { q.tri.push([i[0], i[1], i[2]]); q.tri.push([i[0], i[2], i[3]]); q.tri.push([i[3], i[2], i[4]]) } else { q.tri.push([i[0], i[2], i[1]]); q.tri.push([i[0], i[3], i[2]]); q.tri.push([i[3], i[4], i[2]]) } } }
    o.retain(|m| !m.tri.is_empty()); o
}
/// Scales on a skin, like tiles on a roof: one never sits on top of another, and each covers the root of the next towards the tail.
pub fn scales(m: &Mesh, size: f32, tones: usize, bare: &[(V3, f32)], seed: u64) -> Vec<Mesh> {
    let mut o: Vec<Mesh> = (0..tones).map(|_| Mesh::default()).collect(); let mut d = Dice(seed.wrapping_mul(0x9e3779b97f4a7c15) | 1); let far = size * 0.74; let mut grid: HashMap<[i32; 3], Vec<V3>> = HashMap::new(); let cell = |p: V3| [(p.x / far).floor() as i32, (p.y / far).floor() as i32, (p.z / far).floor() as i32]; let mut left = 0.0f32; let every = far * far / 9.0;
    for t in &m.tri { let v = t.map(|i| m.p[i as usize]); let n = t.map(|i| m.n[i as usize]); left += (v[1] - v[0]).cross(v[2] - v[0]).len() * 0.5 / every; while left > 0.0 { left -= 1.0;
        if left < 0.0 && d.one() > left + 1.0 { continue } let (mut a, mut b) = (d.one(), d.one()); if a + b > 1.0 { a = 1.0 - a; b = 1.0 - b } let c = 1.0 - a - b; let p = v[0] * c + v[1] * a + v[2] * b; let nn = (n[0] * c + n[1] * a + n[2] * b).norm();
        if bare.iter().any(|(q, r)| (p - *q).len() < *r * 1.25) { continue } let k = cell(p); if (0..27).any(|i| grid.get(&[k[0] + i % 3 - 1, k[1] + i / 3 % 3 - 1, k[2] + i / 9 - 1]).is_some_and(|l| l.iter().any(|q| (p - *q).len() < far))) { continue } grid.entry(k).or_default().push(p);
        let flow = v3(-1.0, -0.35, 0.0); let flat = flow - nn * flow.dot(nn); let flat = if flat.len() > 0.12 { flat.norm() } else { let f = v3(0.0, -1.0, 0.0) - nn * -nn.y; if f.len() > 1e-3 { f.norm() } else { basis(nn).0 } }; let w = flat.cross(nn).norm(); let (l, h) = (size * (0.95 + 0.12 * d.one()), size * 0.62);
        let q = &mut o[(d.one() * tones as f32) as usize % tones]; let rise = |x: f32| nn * (size * x); let edge = |x: f32, y: f32| (nn + w * (x * 0.6) + flat * (y * 0.45)).norm();
        let top = p + rise(0.17) + flat * (l * 0.12); let ring = [(0.0, -0.62, -0.02), (0.72, -0.3, -0.01), (1.0, 0.18, 0.04), (0.62, 0.66, 0.1), (0.0, 0.94, 0.13), (-0.62, 0.66, 0.1), (-1.0, 0.18, 0.04), (-0.72, -0.3, -0.01)].map(|(x, y, z)| q.vert(p + w * (x * h) + flat * (y * l) + rise(z), edge(x, y))); let mid = q.vert(top, nn);
        for i in 0..8 { let t = [mid, ring[i], ring[(i + 1) % 8]]; let g = (q.p[t[1] as usize] - q.p[t[0] as usize]).cross(q.p[t[2] as usize] - q.p[t[0] as usize]); q.tri.push(if g.dot(nn) >= 0.0 { t } else { [t[0], t[2], t[1]] }) } } }
    o.retain(|m| !m.tri.is_empty()); o
}
/// Whether a matter can melt: what shines, lights or lets light through keeps its edge.
pub fn soft(m: &Mat) -> bool { m.rough >= 0.44 && m.metal < 0.5 && m.glass <= 0.0 && m.glow.top() <= 0.0 }
/// Whether hair can grow on it: not on metal, glass, wood or marble, which make a statue.
pub fn hairy(m: &Mat) -> bool { soft(m) && !matches!(m.pat, crate::scene::Pattern::Wood(..) | crate::scene::Pattern::Marble(..)) }
