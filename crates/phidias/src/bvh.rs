//! Finding what a ray meets: a tree of boxes over the triangles of each shape, and one over the objects of the scene.
use crate::{geom::Mesh, math::*};

/// Two boxes and what is in them: another node, or `n` triangles (or objects) from `at` on. 64 bytes, as on a graphics card.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Node { pub lo0: V3, pub at0: u32, pub hi0: V3, pub n0: u32, pub lo1: V3, pub at1: u32, pub hi1: V3, pub n1: u32 }
/// A triangle ready to be met: a corner and two sides, the numbers of its normals.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Tri { pub a: V3, pub i: u32, pub u: V3, pub j: u32, pub v: V3, pub k: u32 }

fn half(b: &Aabb) -> f32 { b.half_area() }
/// A tree over boxes. Returns the order the things were put in; `at` of a leaf counts in that order.
pub fn tree(boxes: &[Aabb], most: usize, nodes: &mut Vec<Node>, base: u32) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..boxes.len() as u32).collect(); let mid: Vec<V3> = boxes.iter().map(|b| b.mid()).collect();
    let none = Node { lo0: Aabb::NONE.lo, at0: 0, hi0: Aabb::NONE.hi, n0: 0, lo1: Aabb::NONE.lo, at1: 0, hi1: Aabb::NONE.hi, n1: 0 }; let whole = |r: &[u32]| { let mut b = Aabb::NONE; for &i in r { b.join(&boxes[i as usize]) } b };
    let root = nodes.len(); nodes.push(none); if boxes.is_empty() { return idx }
    // where to cut a range in two, or nothing when it is better kept whole
    let cut = |r: &mut [u32], b: &Aabb| -> Option<usize> {
        let n = r.len(); if n <= 1 { return None } let mut c = Aabb::NONE; for &i in r.iter() { c.add(mid[i as usize]) } let d = c.hi - c.lo; const B: usize = 16; let mut best = (f32::INFINITY, 0usize, 0usize);
        for a in 0..3 { if d[a] <= 1e-12 { continue } let k = B as f32 * 0.9999 / d[a]; let mut bin = [(Aabb::NONE, 0u32); B]; for &i in r.iter() { let q = ((mid[i as usize][a] - c.lo[a]) * k) as usize; bin[q].0.join(&boxes[i as usize]); bin[q].1 += 1 }
            let mut right = [(0.0f32, 0u32); B]; let (mut s, mut m) = (Aabb::NONE, 0); for q in (1..B).rev() { s.join(&bin[q].0); m += bin[q].1; right[q] = (half(&s), m) }
            let (mut s, mut m) = (Aabb::NONE, 0); for q in 0..B - 1 { s.join(&bin[q].0); m += bin[q].1; let cost = half(&s) * m as f32 + right[q + 1].0 * right[q + 1].1 as f32; if m > 0 && right[q + 1].1 > 0 && cost < best.0 { best = (cost, a, q + 1) } } }
        if best.0 == f32::INFINITY { return if n <= most { None } else { Some(n / 2) } } if n <= most && best.0 >= half(b) * (n as f32 - 1.2) { return None }
        let (_, a, q) = best; let k = B as f32 * 0.9999 / d[a]; let (mut i, mut j) = (0, n); while i < j { if (((mid[r[i] as usize][a] - c.lo[a]) * k) as usize) < q { i += 1 } else { j -= 1; r.swap(i, j) } } Some(i)
    };
    let b = whole(&idx); let mut todo = vec![]; match cut(&mut idx, &b) { None => { let n = &mut nodes[root]; (n.lo0, n.hi0, n.at0, n.n0) = (b.lo, b.hi, base, boxes.len() as u32); return idx } Some(m) => todo.push((root, 0usize, m, boxes.len())) }
    while let Some((at, s, m, e)) = todo.pop() {
        for (side, (s, e)) in [(s, m), (m, e)].into_iter().enumerate() {
            let b = whole(&idx[s..e]); let (to, n) = match cut(&mut idx[s..e], &b) { None => (base + s as u32, (e - s) as u32), Some(k) => { let c = nodes.len(); nodes.push(none); todo.push((c, s, s + k, e)); (c as u32, 0) } };
            let q = &mut nodes[at]; if side == 0 { (q.lo0, q.hi0, q.at0, q.n0) = (b.lo, b.hi, to, n) } else { (q.lo1, q.hi1, q.at1, q.n1) = (b.lo, b.hi, to, n) }
        }
    } idx
}

/// All shapes of a scene, one after the other in the same lists.
#[derive(Default)]
pub struct Shapes { pub nodes: Vec<Node>, pub tris: Vec<Tri>, pub normals: Vec<V3>, pub roots: Vec<u32>, pub bounds: Vec<Aabb>, /** the triangles of shape i are `span[i]` */ pub span: Vec<(u32, u32)> }
impl Shapes {
    pub fn add(&mut self, m: &Mesh) -> usize {
        let p = |i: u32| m.p[i as usize]; let boxes: Vec<Aabb> = m.tri.iter().map(|t| { let mut b = Aabb::NONE; for &i in t { b.add(p(i)) } let e = (b.hi - b.lo).top() * 1e-6 + 1e-9; b.lo = b.lo - V3::all(e); b.hi = b.hi + V3::all(e); b }).collect();
        let (base, nb, root) = (self.tris.len() as u32, self.normals.len() as u32, self.nodes.len() as u32); let order = tree(&boxes, 4, &mut self.nodes, base);
        self.tris.extend(order.iter().map(|&i| { let t = m.tri[i as usize]; Tri { a: p(t[0]), u: p(t[1]) - p(t[0]), v: p(t[2]) - p(t[0]), i: t[0] + nb, j: t[1] + nb, k: t[2] + nb } })); self.normals.extend_from_slice(&m.n);
        self.roots.push(root); self.bounds.push(m.bounds()); self.span.push((base, self.tris.len() as u32)); self.roots.len() - 1
    }
    /// The first shape of another list, with its tree already made.
    pub fn take(&mut self, o: &Shapes) -> usize {
        let (base, nb, root) = (self.tris.len() as u32, self.normals.len() as u32, self.nodes.len() as u32); let to = |at: u32, n: u32| if n > 0 { at + base } else if at > 0 { at + root } else { 0 };
        self.nodes.extend(o.nodes.iter().map(|q| Node { at0: to(q.at0, q.n0), at1: to(q.at1, q.n1), ..*q })); self.tris.extend(o.tris.iter().map(|t| Tri { i: t.i + nb, j: t.j + nb, k: t.k + nb, ..*t })); self.normals.extend_from_slice(&o.normals);
        self.roots.push(root); self.bounds.push(o.bounds[0]); self.span.push((base, self.tris.len() as u32)); self.roots.len() - 1
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Hit { pub t: f32, pub u: f32, pub v: f32, pub tri: u32, pub obj: u32 }

/// Distances at which a ray enters the two boxes of a node, or infinity. The way out is a little further than the numbers say: a flat box seen from afar would let rays through.
#[inline(always)]
fn boxes(n: &Node, o: V3, i: V3, far: f32) -> (f32, f32) {
    let f = |lo: V3, hi: V3| { let (a, b) = ((lo - o) * i, (hi - o) * i); let (l, h) = (a.min(b), a.max(b)); let (l, h) = (l.x.max(l.y).max(l.z).max(0.0), (h.x.min(h.y).min(h.z) * 1.000002).min(far)); if l <= h { l } else { f32::INFINITY } }; (if n.at0 | n.n0 == 0 && n.lo0.x > n.hi0.x { f32::INFINITY } else { f(n.lo0, n.hi0) }, if n.at1 | n.n1 == 0 { f32::INFINITY } else { f(n.lo1, n.hi1) }) // a side with nothing in it: no node is under the first one
}
#[inline(always)] pub fn safe_inv(d: V3) -> V3 { d.map(|x| 1.0 / if x.abs() < 1e-20 { 1e-20f32.copysign(x) } else { x }) }

/// Walk a tree. `leaf` is given a range and the distance so far; it returns the new distance, and true to stop at once.
#[inline(always)]
pub fn walk(nodes: &[Node], root: u32, o: V3, d: V3, mut far: f32, mut leaf: impl FnMut(u32, u32, f32) -> (f32, bool)) -> f32 {
    let inv = safe_inv(d); let mut st = [(0u32, 0u32, 0f32); 48]; let mut n = 0; let mut at = (root, 0u32);
    loop {
        if at.1 > 0 { let (f, stop) = leaf(at.0, at.1, far); far = f; if stop { return far } }
        else { let q = unsafe { nodes.get_unchecked(at.0 as usize) }; let (a, b) = boxes(q, o, inv, far); let (x, y) = ((q.at0, q.n0), (q.at1, q.n1));
            if a.is_finite() || b.is_finite() { let (first, second, sd) = if a <= b { (x, y, b) } else { (y, x, a) }; if sd.is_finite() && n < 48 { st[n] = (second.0, second.1, sd); n += 1 } at = first; continue } }
        loop { if n == 0 { return far } n -= 1; if st[n].2 <= far { at = (st[n].0, st[n].1); break } }
    }
}
#[inline(always)]
pub fn meet(t: &Tri, o: V3, d: V3, far: f32) -> Option<(f32, f32, f32)> {
    let p = d.cross(t.v); let det = t.u.dot(p); if det == 0.0 { return None } let k = 1.0 / det; let s = o - t.a; let u = s.dot(p) * k; if !(0.0..=1.0).contains(&u) { return None } let q = s.cross(t.u); let v = d.dot(q) * k; if v < 0.0 || u + v > 1.0 { return None } let r = t.v.dot(q) * k; if r > 0.0 && r < far { Some((r, u, v)) } else { None }
}
