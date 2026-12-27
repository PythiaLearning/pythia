//! Shapes, as triangles. Every maker gives smooth normals where the shape is smooth and sharp ones on its edges.
use crate::math::*;
use i_triangle::float::triangulatable::Triangulatable;
use std::f32::consts::{PI, TAU};

#[derive(Clone, Debug, Default)]
pub struct Mesh { pub p: Vec<V3>, pub n: Vec<V3>, /** the shape's own coordinates, for the patterns */ pub tri: Vec<[u32; 3]> }
impl Mesh {
    pub fn vert(&mut self, p: V3, n: V3) -> u32 { self.p.push(p); self.n.push(n); self.p.len() as u32 - 1 }
    pub fn quad(&mut self, a: u32, b: u32, c: u32, d: u32) { self.tri.push([a, b, c]); self.tri.push([a, c, d]) }
    pub fn bounds(&self) -> Aabb { let mut b = Aabb::NONE; for &p in &self.p { b.add(p) } b }
    pub fn add(&mut self, o: &Mesh, m: &M34) {
        let k = self.p.len() as u32; let inv = m.inv(); let flip = m.det() < 0.0;
        self.p.extend(o.p.iter().map(|&p| m.point(p))); self.n.extend(o.n.iter().map(|&n| inv.dir_t(n).norm()));
        self.tri.extend(o.tri.iter().map(|t| if flip { [t[0] + k, t[2] + k, t[1] + k] } else { [t[0] + k, t[1] + k, t[2] + k] }));
    }
    /// Drop triangles without a surface, which only cost time.
    pub fn clean(mut self) -> Mesh { let p = &self.p; self.tri.retain(|t| { let (a, b, c) = (p[t[0] as usize], p[t[1] as usize], p[t[2] as usize]); let x = (b - a).cross(c - a); x.dot(x) > 1e-20 }); self }
    /// Volume inside a closed mesh; negative when its triangles face inwards.
    pub fn area(&self) -> f32 { self.tri.iter().map(|t| { let (a, b, c) = (self.p[t[0] as usize], self.p[t[1] as usize], self.p[t[2] as usize]); (b - a).cross(c - a).len() * 0.5 }).sum() }
    pub fn volume(&self) -> f32 { self.tri.iter().map(|t| { let (a, b, c) = (self.p[t[0] as usize], self.p[t[1] as usize], self.p[t[2] as usize]); a.dot(b.cross(c)) }).sum::<f32>() / 6.0 }
    /// Is every edge shared by exactly two triangles, once in each direction? Points at the same place count as one.
    pub fn closed(&self) -> bool {
        use std::collections::HashMap; let key = |v: V3| ((v.x * 1e4).round() as i64, (v.y * 1e4).round() as i64, (v.z * 1e4).round() as i64); let mut e: HashMap<_, i32> = HashMap::new();
        for t in &self.tri { let k = [key(self.p[t[0] as usize]), key(self.p[t[1] as usize]), key(self.p[t[2] as usize])]; if k[0] == k[1] || k[1] == k[2] || k[0] == k[2] { continue } for i in 0..3 { let (a, b) = (k[i], k[(i + 1) % 3]); if a < b { *e.entry((a, b)).or_default() += 1 } else { *e.entry((b, a)).or_default() -= 1 } } }
        e.values().all(|&v| v == 0)
    }
    /// New normals: smooth between faces that meet at less than `deg` degrees, sharp elsewhere.
    pub fn smooth(&self, deg: f32) -> Mesh {
        use std::collections::HashMap; let key = |v: V3| ((v.x * 1e4).round() as i64, (v.y * 1e4).round() as i64, (v.z * 1e4).round() as i64); let lim = deg.to_radians().cos(); let mut at: HashMap<_, Vec<(V3, f32)>> = HashMap::new(); let mut face = vec![];
        for t in &self.tri { let v = [self.p[t[0] as usize], self.p[t[1] as usize], self.p[t[2] as usize]]; let n = (v[1] - v[0]).cross(v[2] - v[0]).norm(); face.push(n); for i in 0..3 { let (a, b) = ((v[(i + 1) % 3] - v[i]).norm(), (v[(i + 2) % 3] - v[i]).norm()); at.entry(key(v[i])).or_default().push((n, a.dot(b).clamp(-1.0, 1.0).acos())) } }
        let mut o = Mesh::default(); for (t, &f) in self.tri.iter().zip(&face) { let q: Vec<u32> = t.iter().map(|&i| { let p = self.p[i as usize]; let mut s = ZERO; for &(n, w) in &at[&key(p)] { if n.dot(f) >= lim { s += n * w } } o.vert(p, if s.dot(s) > 1e-12 { s.norm() } else { f }) }).collect(); o.tri.push([q[0], q[1], q[2]]) } o
    }
}

/// A box of size `s` around its middle, its edges rounded with radius `r`.
pub fn cuboid(s: V3, r: f32, seg: usize) -> Mesh {
    let h = s * 0.5; let r = r.clamp(0.0, h.x.min(h.y).min(h.z)); let mut m = Mesh::default(); let seg = if r > 0.0 { seg.max(1) } else { 0 };
    // on each side, the flat part and the two bends: the places along one axis, as a place of the inner box and an angle
    let ticks: Vec<(f32, f32)> = (0..=seg).rev().map(|i| (-1.0, -(i as f32 / seg.max(1) as f32) * PI / 4.0)).chain((0..=seg).map(|i| (1.0, i as f32 / seg.max(1) as f32 * PI / 4.0))).collect(); let k = ticks.len() as u32;
    for a in 0..3 { for sg in [-1.0f32, 1.0] {
        let (u, v) = ((a + 1) % 3, (a + 2) % 3); let base = m.p.len() as u32;
        for &(su, au) in &ticks { for &(sv, av) in &ticks {
            let mut n = ZERO; n[a] = sg; n[u] = au.tan(); n[v] = av.tan(); let n = n.norm(); let mut c = ZERO; c[a] = sg * (h[a] - r); c[u] = su * (h[u] - r); c[v] = sv * (h[v] - r); m.vert(c + n * r, n);
        } }
        for i in 0..k - 1 { for j in 0..k - 1 { let (p, q, x, y) = (base + i * k + j, base + (i + 1) * k + j, base + (i + 1) * k + j + 1, base + i * k + j + 1); if sg > 0.0 { m.quad(p, q, x, y) } else { m.quad(p, y, x, q) } } }
    } }
    m.clean()
}

/// A profile (distance from the axis, height, and whether its corner is sharp) turned around the vertical axis.
pub fn lathe(pro: &[(f32, f32, bool)], seg: usize) -> Mesh {
    let mut m = Mesh::default(); let n = pro.len(); let dir = |i: usize| { let (a, b) = (pro[i], pro[i + 1]); let (dx, dy) = (b.0 - a.0, b.1 - a.1); let l = (dx * dx + dy * dy).sqrt().max(1e-12); (dy / l, -dx / l) };
    let ring = |m: &mut Mesh, (r, y): (f32, f32), (nx, ny): (f32, f32)| { let k = m.p.len() as u32; for j in 0..=seg { let (s, c) = (j as f32 / seg as f32 * TAU).sin_cos(); let (s, c) = if j == seg { (0.0, 1.0) } else { (s, c) }; m.vert(v3(r * c, y, r * s), v3(nx * c, ny, nx * s).norm()); } k };
    let soft = |i: usize| -> (f32, f32) { let (a, b) = (dir(i - 1), dir(i)); let v = (a.0 + b.0, a.1 + b.1); let l = (v.0 * v.0 + v.1 * v.1).sqrt(); if l < 1e-6 { b } else { (v.0 / l, v.1 / l) } };
    for i in 0..n - 1 {
        if (pro[i].0 - pro[i + 1].0).abs() + (pro[i].1 - pro[i + 1].1).abs() < 1e-9 { continue }
        let d = dir(i); let (na, nb) = (if i > 0 && !pro[i].2 { soft(i) } else { d }, if i + 2 < n && !pro[i + 1].2 { soft(i + 1) } else { d });
        let a = ring(&mut m, (pro[i].0, pro[i].1), na); let b = ring(&mut m, (pro[i + 1].0, pro[i + 1].1), nb);
        for j in 0..seg as u32 { m.quad(a + j, b + j, b + j + 1, a + j + 1) }
    }
    m.clean()
}
/// An arc of a profile, from one angle to another, without its first point when `skip`.
fn arc(o: &mut Vec<(f32, f32, bool)>, c: (f32, f32), r: f32, a0: f32, a1: f32, n: usize) { for i in 0..=n { let a = a0 + (a1 - a0) * i as f32 / n as f32; o.push(((c.0 + r * a.cos()).max(0.0), c.1 + r * a.sin(), false)) } }
pub fn sphere(r: f32, seg: usize) -> Mesh { let mut o = vec![]; arc(&mut o, (0.0, 0.0), r, -PI / 2.0, PI / 2.0, seg / 2); let mut m = lathe(&o, seg); for i in 0..m.p.len() { m.n[i] = m.p[i].norm() } m }
/// A cylinder, or a cone when the two radii differ, around its middle, its edges rounded.
pub fn cylinder(r0: f32, r1: f32, h: f32, round: f32, seg: usize) -> Mesh {
    let y = h * 0.5; let mut o = vec![(0.0, -y, true)]; let rd = |r: f32| round.min(r).min(y);
    if rd(r0) > 0.0 { let k = rd(r0); arc(&mut o, (r0 - k, -y + k), k, -PI / 2.0, 0.0, 6) } else { o.push((r0, -y, true)) }
    if rd(r1) > 0.0 { let k = rd(r1); arc(&mut o, (r1 - k, y - k), k, 0.0, PI / 2.0, 6) } else { o.push((r1, y, true)) }
    o.push((0.0, y, true)); if r0 != r1 && round > 0.0 { for p in &mut o { p.2 = p.2 && p.0 == 0.0 } } lathe(&o, seg)
}
pub fn capsule(r: f32, h: f32, seg: usize) -> Mesh { let y = (h * 0.5 - r).max(0.0); let mut o = vec![]; arc(&mut o, (0.0, -y), r, -PI / 2.0, 0.0, seg / 4); arc(&mut o, (0.0, y), r, 0.0, PI / 2.0, seg / 4); lathe(&o, seg) }
pub fn torus(r: f32, k: f32, seg: usize) -> Mesh {
    let mut m = Mesh::default(); let sm = (seg / 2).max(8); for i in 0..=seg { let (s, c) = ((i % seg) as f32 / seg as f32 * TAU).sin_cos(); for j in 0..=sm { let (sj, cj) = ((j % sm) as f32 / sm as f32 * TAU).sin_cos(); let n = v3(c * cj, sj, s * cj); m.vert(v3(c * r, 0.0, s * r) + n * k, n); } }
    let w = sm as u32 + 1; for i in 0..seg as u32 { for j in 0..sm as u32 { m.quad(i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j) } } m
}
pub fn plane(w: f32, d: f32) -> Mesh { let mut m = Mesh::default(); let n = v3(0.0, 1.0, 0.0); let (x, z) = (w * 0.5, d * 0.5); let a = m.vert(v3(-x, 0.0, -z), n); let b = m.vert(v3(-x, 0.0, z), n); let c = m.vert(v3(x, 0.0, z), n); let e = m.vert(v3(x, 0.0, -z), n); m.quad(a, b, c, e); m }

/// A round tube along points, thick as `r` says at each of them. The points become a smooth curve when `curve`.
pub fn tube(pts: &[(V3, f32)], curve: bool, seg: usize, shut: bool) -> Mesh {
    let mut q: Vec<(V3, f32)> = vec![]; let n = pts.len(); if n < 2 { return Mesh::default() }
    if curve { let at = |i: isize| if shut { pts[i.rem_euclid(n as isize) as usize] } else { let k = i.clamp(0, n as isize - 1) as usize; let p = pts[k]; if i < 0 { (pts[0].0 * 2.0 - pts[1].0, p.1) } else if i >= n as isize { (pts[n - 1].0 * 2.0 - pts[n - 2].0, p.1) } else { p } };
        let last = if shut { n } else { n - 1 }; for i in 0..last { let (a, b, c, d) = (at(i as isize - 1), at(i as isize), at(i as isize + 1), at(i as isize + 2)); let steps = 12; for s in 0..steps { let t = s as f32 / steps as f32; let f = |a: V3, b: V3, c: V3, d: V3| (b * 2.0 + (c - a) * t + (a * 2.0 - b * 5.0 + c * 4.0 - d) * (t * t) + (b * 3.0 - a - c * 3.0 + d) * (t * t * t)) * 0.5; q.push((f(a.0, b.0, c.0, d.0), b.1 + (c.1 - b.1) * t * t * (3.0 - 2.0 * t))) } } if !shut { q.push(pts[n - 1]) } else { q.push(q[0]) } }
    else { q = pts.to_vec(); if shut { q.push(pts[0]) } }
    let k = q.len(); let dir = |i: usize| -> V3 { let a = if i == 0 { if shut { q[k - 2].0 } else { q[0].0 } } else { q[i - 1].0 }; let b = if i == k - 1 { if shut { q[1].0 } else { q[i].0 } } else { q[i + 1].0 }; (b - a).norm() };
    // the frame is carried along the curve, so that the tube does not twist
    let mut m = Mesh::default(); let mut u = basis(dir(0)).0; let w = seg as u32 + 1; let mut fr = vec![]; for i in 0..k { let d = dir(i); u = (u - d * u.dot(d)).norm(); if u.len() < 0.5 { u = basis(d).0 } fr.push((d, u)); }
    for i in 0..k { let (d, u) = fr[i]; let v = d.cross(u); for j in 0..=seg { let (s, c) = ((j % seg) as f32 / seg as f32 * TAU).sin_cos(); let n = u * c + v * s; let slope = if i > 0 && i < k - 1 { let l = (q[i + 1].0 - q[i - 1].0).len().max(1e-6); (q[i + 1].1 - q[i - 1].1) / l } else { 0.0 }; m.vert(q[i].0 + n * q[i].1, (n - d * slope).norm()); } }
    for i in 0..k as u32 - 1 { for j in 0..seg as u32 { m.quad(i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j) } }
    if !shut { for (i, sg) in [(0usize, -1.0f32), (k - 1, 1.0)] { // round ends
        let (d, u) = fr[i]; let v = d.cross(u); let r = q[i].1; if r < 1e-6 { continue } let rows = (seg / 4).max(2); let base = m.p.len() as u32;
        for a in 0..=rows { let (sa, ca) = if a == rows { (1.0, 0.0) } else { (a as f32 / rows as f32 * PI / 2.0).sin_cos() }; for j in 0..=seg { let (s, c) = ((j % seg) as f32 / seg as f32 * TAU).sin_cos(); let n = (u * c + v * s) * ca + d * (sg * sa); m.vert(q[i].0 + n * r, n); } }
        for a in 0..rows as u32 { for j in 0..seg as u32 { let (p, x, y, z) = (base + a * w + j, base + a * w + j + 1, base + (a + 1) * w + j + 1, base + (a + 1) * w + j); if sg > 0.0 { m.quad(p, x, y, z) } else { m.quad(p, z, y, x) } } }
    } }
    m.clean()
}

// ---- flat shapes: outlines with holes, filled with triangles, then given a thickness

pub type P2 = [f32; 2];
fn area2(r: &[P2]) -> f32 { let n = r.len(); (0..n).map(|i| { let (a, b) = (r[i], r[(i + 1) % n]); a[0] * b[1] - b[0] * a[1] }).sum::<f32>() * 0.5 }
fn inside(r: &[P2], p: P2) -> bool { let n = r.len(); let mut c = false; for i in 0..n { let (a, b) = (r[i], r[(i + 1) % n]); if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] { c = !c } } c }
/// Sort outlines into shapes with their holes: an outline inside an odd number of others is a hole.
pub fn shapes(rings: Vec<Vec<P2>>) -> Vec<Vec<Vec<P2>>> {
    let rings: Vec<Vec<P2>> = rings.into_iter().map(|mut r| { r.dedup_by(|a, b| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() < 1e-6); while r.len() > 1 && (r[0][0] - r[r.len() - 1][0]).abs() + (r[0][1] - r[r.len() - 1][1]).abs() < 1e-6 { r.pop(); } r }).filter(|r| r.len() > 2 && area2(r).abs() > 1e-9).collect();
    let deep: Vec<usize> = (0..rings.len()).map(|i| (0..rings.len()).filter(|&j| j != i && inside(&rings[j], rings[i][0])).count()).collect(); let mut o: Vec<(usize, Vec<Vec<P2>>)> = vec![];
    for i in 0..rings.len() { if deep[i] % 2 == 0 { let mut r = rings[i].clone(); if area2(&r) < 0.0 { r.reverse() } o.push((i, vec![r])) } }
    for i in 0..rings.len() { if deep[i] % 2 == 1 { let mut r = rings[i].clone(); if area2(&r) > 0.0 { r.reverse() } if let Some(x) = o.iter_mut().filter(|x| deep[x.0] + 1 == deep[i] && inside(&rings[x.0], rings[i][0])).next() { x.1.push(r) } } }
    o.into_iter().map(|x| x.1).collect()
}
/// Triangles of an outline with holes. Indices count the points of all rings, one after the other.
pub fn fill(rings: &[Vec<P2>]) -> Vec<[u32; 3]> { sweep(rings).unwrap_or_else(|| ears(rings)) }
/// By a sweep on exact numbers, when the outlines do not cross each other: the sum of the triangles tells.
fn sweep(rings: &[Vec<P2>]) -> Option<Vec<[u32; 3]>> {
    let id = |p: P2| (p[0].to_bits(), p[1].to_bits()); let mut at = std::collections::HashMap::new(); let mut n = 0u32; for r in rings { for &p in r { if at.insert(id(p), n).is_some() { return None } n += 1 } } let want: f32 = rings.iter().map(|r| area2(r)).sum(); if want <= 0.0 { return None } let all: Vec<P2> = rings.iter().flatten().copied().collect();
    if !all.iter().all(|p| p[0].abs() + p[1].abs() < 1e9) { return None } let t = rings.to_vec().triangulate().into_delaunay().to_triangulation::<u32>(); if t.points.len() != all.len() { return None } let near: Vec<u32> = t.points.iter().map(|&p| at.get(&id(p)).copied().or_else(|| { let d = |i: usize| (all[i][0] - p[0]).abs() + (all[i][1] - p[1]).abs(); (0..all.len()).min_by(|&a, &b| d(a).total_cmp(&d(b))).filter(|&i| d(i) < want.sqrt() * 1e-3).map(|i| i as u32) })).collect::<Option<_>>()?;
    let mut o = vec![]; let mut got = 0.0; for q in t.indices.chunks_exact(3) { let q = [near[q[0] as usize], near[q[1] as usize], near[q[2] as usize]]; let [a, b, c] = q.map(|i| all[i as usize]); let x = ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) * 0.5; got += x.abs(); if x > 0.0 { o.push(q) } else if x < 0.0 { o.push([q[0], q[2], q[1]]) } }
    ((got - want).abs() < want * 1e-4).then_some(o)
}
/// By cutting ears, for outlines of any kind.
fn ears(rings: &[Vec<P2>]) -> Vec<[u32; 3]> {
    let all: Vec<P2> = rings.iter().flatten().copied().collect(); let x2 = |a: P2, b: P2, c: P2| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    let mut poly: Vec<u32> = (0..rings[0].len() as u32).collect(); let mut off = rings[0].len() as u32; let mut holes: Vec<Vec<u32>> = rings[1..].iter().map(|r| { let v = (off..off + r.len() as u32).collect(); off += r.len() as u32; v }).collect();
    // each hole is joined to the outline by a cut, from its rightmost point; the rightmost hole goes first
    let rm = |h: &Vec<u32>| h.iter().map(|&i| all[i as usize][0]).fold(f32::MIN, f32::max); holes.sort_by(|a, b| rm(b).total_cmp(&rm(a)));
    for h in holes {
        let k = (0..h.len()).max_by(|&a, &b| all[h[a] as usize][0].total_cmp(&all[h[b] as usize][0])).unwrap(); let p = all[h[k] as usize]; let n = poly.len(); let mut best: Option<(f32, usize)> = None;
        for i in 0..n { let (a, b) = (all[poly[i] as usize], all[poly[(i + 1) % n] as usize]); if a[1] <= p[1] && b[1] >= p[1] && a[1] != b[1] { let x = a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]); if x >= p[0] - 1e-7 && best.map_or(true, |q| x < q.0) { best = Some((x, if a[0] > b[0] { i } else { (i + 1) % n })) } } }
        let Some((x, mut v)) = best else { continue }; let hit = [x, p[1]]; let c = all[poly[v] as usize];
        // a corner inside the triangle hides the one found: take the nearest in angle
        let mut ang = f32::MAX; for i in 0..n { let q = all[poly[i] as usize]; if q[0] < p[0] || (q == c) { continue } let (s1, s2, s3) = (x2(p, hit, q), x2(hit, c, q), x2(c, p, q)); if (s1 >= 0.0 && s2 >= 0.0 && s3 >= 0.0) || (s1 <= 0.0 && s2 <= 0.0 && s3 <= 0.0) { let (u, w) = (all[poly[(i + n - 1) % n] as usize], all[poly[(i + 1) % n] as usize]); if x2(u, q, w) > 0.0 { continue } let t = ((q[1] - p[1]) / (q[0] - p[0]).max(1e-9)).abs(); if t < ang { ang = t; v = i } } }
        let mut j = vec![poly[v]]; j.extend((0..=h.len()).map(|i| h[(k + i) % h.len()])); j.push(poly[v]); poly.splice(v..v + 1, j);
    }
    let mut o = vec![]; let mut i = 0; let mut miss = 0;
    while poly.len() > 3 && miss <= poly.len() * 2 {
        let n = poly.len(); let (ia, ib, ic) = (poly[(i + n - 1) % n], poly[i % n], poly[(i + 1) % n]); let (a, b, c) = (all[ia as usize], all[ib as usize], all[ic as usize]); let ar = x2(a, b, c);
        let ear = (ar > 1e-12 && !poly.iter().any(|&q| { let p = all[q as usize]; p != a && p != b && p != c && x2(a, b, p) >= 0.0 && x2(b, c, p) >= 0.0 && x2(c, a, p) >= 0.0 })) || (ar.abs() <= 1e-12) || miss > n;
        if ear { if ar > 1e-12 { o.push([ia, ib, ic]) } poly.remove(i % n); miss = 0; if i >= poly.len() { i = 0 } } else { i = (i + 1) % n; miss += 1 }
    }
    if poly.len() == 3 { o.push([poly[0], poly[1], poly[2]]) } o
}
/// Give an outline a thickness `d` (around z = 0), its edges rounded by `bev`.
pub fn extrude(rings: &[Vec<P2>], d: f32, bev: f32, steps: usize) -> Mesh {
    let mut m = Mesh::default(); let h = d * 0.5; let bev = bev.min(h); let steps = if bev > 0.0 { steps.max(1) } else { 0 }; let t = fill(rings);
    // where each point goes when the outline is drawn in by one: along the bisector of its corner
    let inn: Vec<Vec<P2>> = rings.iter().map(|r| { let n = r.len(); (0..n).map(|i| { let (a, b, c) = (r[(i + n - 1) % n], r[i], r[(i + 1) % n]); let nm = |p: P2, q: P2| { let (x, y) = (q[0] - p[0], q[1] - p[1]); let l = (x * x + y * y).sqrt().max(1e-12); [-y / l, x / l] }; let (u, v) = (nm(a, b), nm(b, c)); let s = [u[0] + v[0], u[1] + v[1]]; let k = 2.0 / (s[0] * s[0] + s[1] * s[1]).max(0.5); [s[0] * k, s[1] * k] }).collect() }).collect();
    let mv = |ri: usize, i: usize, k: f32| { let (p, q) = (rings[ri][i], inn[ri][i]); [p[0] + q[0] * k, p[1] + q[1] * k] };
    for sg in [1.0f32, -1.0] { let base = m.p.len() as u32; for ri in 0..rings.len() { for i in 0..rings[ri].len() { let p = mv(ri, i, bev); m.vert(v3(p[0], p[1], sg * h), v3(0.0, 0.0, sg)); } } for q in &t { if sg > 0.0 { m.tri.push([base + q[0], base + q[1], base + q[2]]) } else { m.tri.push([base + q[0], base + q[2], base + q[1]]) } } }
    let pro: Vec<(f32, f32, f32, f32)> = if steps == 0 { vec![(0.0, h, 1.0, 0.0), (0.0, -h, 1.0, 0.0)] } else { (0..=steps).map(|i| { let (s, c) = (i as f32 / steps as f32 * PI / 2.0).sin_cos(); (bev * (1.0 - s), h - bev * (1.0 - c), s, c) }).chain((0..=steps).map(|i| { let (s, c) = (i as f32 / steps as f32 * PI / 2.0).sin_cos(); (bev * (1.0 - c), -h + bev * (1.0 - s), c, -s) })).collect() };
    for (ri, r) in rings.iter().enumerate() { let n = r.len(); let out: Vec<P2> = (0..n).map(|i| { let (a, b) = (r[i], r[(i + 1) % n]); let (x, y) = (b[0] - a[0], b[1] - a[1]); let l = (x * x + y * y).sqrt().max(1e-12); [y / l, -x / l] }).collect();
        for i in 0..n { let j = (i + 1) % n; let soft = |k: usize| { let (a, b) = (out[(k + n - 1) % n], out[k]); if a[0] * b[0] + a[1] * b[1] > 0.8 { let s = [a[0] + b[0], a[1] + b[1]]; let l = (s[0] * s[0] + s[1] * s[1]).sqrt(); Some([s[0] / l, s[1] / l]) } else { None } }; let (na, nb) = (soft(i).unwrap_or(out[i]), soft(j).unwrap_or(out[i])); let base = m.p.len() as u32;
            for &(k, z, a, b) in &pro { let (p, q) = (mv(ri, i, k), mv(ri, j, k)); m.vert(v3(p[0], p[1], z), v3(na[0] * a, na[1] * a, b).norm()); m.vert(v3(q[0], q[1], z), v3(nb[0] * a, nb[1] * a, b).norm()); }
            for s in 0..pro.len() as u32 - 1 { m.quad(base + s * 2, base + s * 2 + 2, base + s * 2 + 3, base + s * 2 + 1) } } }
    m.clean()
}

/// A surface where `f` is zero, inside where it is below, sampled on a grid of cells of size `c` (surface nets).
pub fn skin(f: &(dyn Fn(V3) -> f32 + Sync), b: Aabb, c: f32) -> Mesh {
    let lo = b.lo - V3::all(c * 1.5); let d = b.hi + V3::all(c * 1.5) - lo; let n = [(d.x / c).ceil() as usize + 1, (d.y / c).ceil() as usize + 1, (d.z / c).ceil() as usize + 1]; let at = |i: usize, j: usize, k: usize| lo + v3(i as f32, j as f32, k as f32) * c; let id = |i: usize, j: usize, k: usize| (k * n[1] + j) * n[0] + i;
    let w = 6; let nb = n.map(|x| x.div_ceil(w)); let reach = c * w as f32 * 0.5 * 1.7321 * 1.35 + c * 2.0; let mid = |i: usize, j: usize, k: usize| lo + (v3(i as f32, j as f32, k as f32) * w as f32 + V3::all(w as f32 * 0.5 - 0.5)) * c;
    let slab = |k: usize| -> Vec<f32> { let mut v = Vec::with_capacity(nb[0] * nb[1]); for j in 0..nb[1] { for i in 0..nb[0] { v.push(f(mid(i, j, k))) } } v };
    #[cfg(feature = "parallel")] let rough: Vec<f32> = { use rayon::prelude::*; (0..nb[2]).into_par_iter().flat_map_iter(slab).collect() };
    #[cfg(not(feature = "parallel"))] let rough: Vec<f32> = (0..nb[2]).flat_map(slab).collect();
    let row = |k: usize| -> Vec<f32> { let mut v = Vec::with_capacity(n[0] * n[1]); for j in 0..n[1] { for i in 0..n[0] { let r = rough[(k / w * nb[1] + j / w) * nb[0] + i / w]; v.push(if r.abs() > reach { r } else { f(at(i, j, k)) }) } } v };
    #[cfg(feature = "parallel")] let g: Vec<f32> = { use rayon::prelude::*; (0..n[2]).into_par_iter().flat_map_iter(|k| row(k)).collect() };
    #[cfg(not(feature = "parallel"))] let g: Vec<f32> = (0..n[2]).flat_map(row).collect();
    let mut m = Mesh::default(); let mut vid = vec![u32::MAX; g.len()];
    for k in 0..n[2] - 1 { for j in 0..n[1] - 1 { for i in 0..n[0] - 1 {
        let v: [f32; 8] = std::array::from_fn(|q| g[id(i + (q & 1), j + (q >> 1 & 1), k + (q >> 2))]); let neg = v.iter().filter(|x| **x < 0.0).count(); if neg == 0 || neg == 8 { continue }
        let (mut s, mut w) = (ZERO, 0.0); for (a, b) in [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)] { if (v[a] < 0.0) != (v[b] < 0.0) { let t = v[a] / (v[a] - v[b]); let q = |x: usize| v3((x & 1) as f32, (x >> 1 & 1) as f32, (x >> 2) as f32); s += q(a).mix(q(b), t); w += 1.0 } }
        let mut p = at(i, j, k) + s * (c / w); let e = c * 0.02; let grad = |p: V3| v3(f(p + v3(e, 0.0, 0.0)) - f(p - v3(e, 0.0, 0.0)), f(p + v3(0.0, e, 0.0)) - f(p - v3(0.0, e, 0.0)), f(p + v3(0.0, 0.0, e)) - f(p - v3(0.0, 0.0, e))) * (0.5 / e);
        // two steps down to the true surface
        for _ in 0..2 { let q = grad(p); let l = q.dot(q); if l > 1e-6 { let s = q * (f(p) / l); let k = (c * 0.5 / s.len().max(1e-9)).min(1.0); p = p - s * k } } vid[id(i, j, k)] = m.vert(p, grad(p).norm());
    } } }
    for k in 1..n[2] - 1 { for j in 1..n[1] - 1 { for i in 1..n[0] - 1 { let a = g[id(i, j, k)] < 0.0;
        for (o, q) in [(id(i + 1, j, k), [id(i, j - 1, k - 1), id(i, j, k - 1), id(i, j, k), id(i, j - 1, k)]), (id(i, j + 1, k), [id(i - 1, j, k - 1), id(i - 1, j, k), id(i, j, k), id(i, j, k - 1)]), (id(i, j, k + 1), [id(i - 1, j - 1, k), id(i, j - 1, k), id(i, j, k), id(i - 1, j, k)])] {
            if (g[o] < 0.0) == a { continue } let v = q.map(|x| vid[x]); if v.contains(&u32::MAX) { continue } if a { m.quad(v[0], v[1], v[2], v[3]) } else { m.quad(v[0], v[3], v[2], v[1]) } }
    } } }
    m.clean()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn near(a: f32, b: f32, k: f32, what: &str) { assert!((a - b).abs() <= k * b.abs(), "{what}: {a}, not {b}") }
    fn outwards(m: &Mesh, what: &str) { for t in &m.tri { let v = t.map(|i| m.p[i as usize]); let g = (v[1] - v[0]).cross(v[2] - v[0]); for i in t { assert!(g.dot(m.n[*i as usize]) > 0.0, "{what}: a normal looks inwards") } } }
    #[test]
    fn shapes_are_closed_and_face_outwards() {
        for (what, m, vol) in [("box", cuboid(v3(1.0, 2.0, 3.0), 0.0, 4), 6.0), ("round box", cuboid(v3(2.0, 2.0, 2.0), 1.0, 12), 4.0 / 3.0 * PI), ("sphere", sphere(1.0, 96), 4.0 / 3.0 * PI), ("cylinder", cylinder(1.0, 1.0, 2.0, 0.0, 96), TAU), ("cone", cylinder(1.0, 0.0, 3.0, 0.0, 96), PI),
            ("round cylinder", cylinder(1.0, 1.0, 2.0, 0.1, 96), TAU * 0.985), ("capsule", capsule(0.5, 3.0, 64), PI * 0.25 * 2.0 + 4.0 / 3.0 * PI * 0.125), ("torus", torus(2.0, 0.5, 128), TAU * 2.0 * PI * 0.25), ("tube", tube(&[(ZERO, 0.5), (v3(0.0, 3.0, 0.0), 0.5)], false, 64, false), PI * 0.25 * 3.0 + 4.0 / 3.0 * PI * 0.125)] {
            assert!(m.closed(), "{what} is open"); near(m.volume(), vol, 0.02, what); outwards(&m, what);
        }
    }
    #[test]
    fn outlines_with_holes() {
        let sq = |r: f32| vec![[-r, -r], [r, -r], [r, r], [-r, r]]; let s = shapes(vec![sq(2.0), sq(1.0), sq(0.5)]); assert_eq!(s.len(), 2); assert_eq!(s[0].len(), 2);
        let ar: f32 = { let all: Vec<P2> = s[0].iter().flatten().copied().collect(); fill(&s[0]).iter().map(|t| area2(&t.map(|i| all[i as usize]))).sum() }; near(ar, 12.0, 1e-4, "a square with a hole");
        let m = extrude(&s[0], 1.0, 0.0, 0); assert!(m.closed()); near(m.volume(), 12.0, 1e-3, "its volume"); outwards(&m, "extruded"); let m = extrude(&s[0], 1.0, 0.1, 8); assert!(m.closed()); outwards(&m, "with a bevel"); near(m.volume(), 12.0 - 24.0 * 2.0 * 0.01 * (1.0 - PI / 4.0), 0.002, "its volume, without the edges");
        let ring = |r: f32, n: usize| (0..n).map(|i| { let a = i as f32 / n as f32 * TAU; [r * a.cos(), r * a.sin()] }).collect::<Vec<_>>(); let mut h = vec![ring(3.0, 200)]; for k in 0..5 { h.push(ring(0.4, 40).iter().map(|p| [p[0] + 1.8 * (k as f32 * 1.2566).cos(), p[1] + 1.8 * (k as f32 * 1.2566).sin()]).collect()) }
        let s = shapes(h); let m = extrude(&s[0], 0.5, 0.0, 0); assert!(m.closed()); near(m.volume(), (PI * 9.0 - 5.0 * PI * 0.16) * 0.5, 0.01, "a disc with five holes");
    }
    #[test]
    fn a_surface_from_a_function() { let m = skin(&|p| p.len() - 1.0, Aabb { lo: V3::all(-1.0), hi: V3::all(1.0) }, 0.1); assert!(m.closed()); near(m.volume(), 4.0 / 3.0 * PI, 0.01, "a ball"); outwards(&m, "a ball") }
}
