//! A scene, laid out for trace.wgsl.
use crate::{math::*, scene::*};

pub static TRACE: &str = include_str!("trace.wgsl");
pub static DEVELOP: &str = include_str!("develop.wgsl");
pub static SHOW: &str = include_str!("show.wgsl");

struct Out(Vec<u8>);
impl Out {
    fn f(&mut self, v: &[f32]) { for x in v { self.0.extend(x.to_le_bytes()) } }
    fn u(&mut self, v: &[u32]) { for x in v { self.0.extend(x.to_le_bytes()) } }
    fn v(&mut self, v: V3, w: f32) { self.f(&[v.x, v.y, v.z, w]) }
    fn m(&mut self, m: &M34) { for r in &m.0 { self.f(r) } }
}
/// Everything trace.wgsl reads, and where each list starts and how long it is. `shapes`: false leaves
/// out the triangles, when the card already has them.
pub fn pack(s: &Scene, t: f32, w: usize, h: usize, no_shapes: bool) -> (Vec<u8>, Vec<(&'static str, usize, usize)>) {
    let mut o = Out(vec![]); let mut at: Vec<(&'static str, usize, usize)> = vec![]; let sh = &s.shapes; let nb = sh.nodes.len() as u32;
    // the tree over the objects comes after those of the shapes
    let (c, ratio) = (&s.cam, w as f32 / h as f32); let f = (c.look - c.at).norm(); let r = f.cross(c.up).norm(); let u = r.cross(f); let parts = [if s.env.total > 0.0 { 1.0f32 } else { 0.0 }, if s.lamp_total > 0.0 { 1.0 } else { 0.0 }, if s.sky.sun.is_some() { 1.0 } else { 0.0 }]; let k = parts.iter().sum::<f32>().max(1.0); let far = c.reach();
    o.u(&[w as u32, h as u32, 0, 8, (t * 1000.0) as u32, s.lamps.len() as u32]); o.f(&[s.lamp_total, 12.0]); o.v(c.at, c.blur); o.v(f, far); o.v(r, 18.0 / c.lens); o.v(u, ratio);
    let sun = s.sky.sun.unwrap_or((v3(0.0, 1.0, 0.0), ZERO, 1.0)); o.v(sun.0, (sun.2.to_radians() * 0.5).cos()); o.v(sun.1, parts[2]); let back = s.sky.back.unwrap_or_default(); o.v(back.0, s.sky.back.is_some() as u8 as f32); o.v(back.1, s.env.total); o.u(&[s.env.w as u32, s.env.h as u32, nb, 0]); o.v(v3(parts[0] / k, parts[1] / k, parts[2] / k), 0.0); at.push(("look", 0, o.0.len()));
    let mut part = |o: &mut Out, n: &'static str, f: &mut dyn FnMut(&mut Out)| { while o.0.len() % 256 != 0 { o.0.push(0) } let a = o.0.len(); f(o); at.push((n, a, o.0.len() - a)) };
    part(&mut o, "nodes", &mut |o| { let mut node = |n: &crate::bvh::Node, add: u32| { let q = |at: u32, k: u32| if k == 0 && at != 0 { at + add } else { at }; o.f(&n.lo0.arr()); o.u(&[q(n.at0, n.n0)]); o.f(&n.hi0.arr()); o.u(&[n.n0]); o.f(&n.lo1.arr()); o.u(&[q(n.at1, n.n1)]); o.f(&n.hi1.arr()); o.u(&[n.n1]) }; for n in &sh.nodes { node(n, 0) } for n in &s.nodes { node(n, nb) } });
    if !no_shapes { part(&mut o, "tris", &mut |o| for t in &sh.tris { o.f(&t.a.arr()); o.u(&[t.i]); o.f(&t.u.arr()); o.u(&[t.j]); o.f(&t.v.arr()); o.u(&[t.k]) }); part(&mut o, "normals", &mut |o| for n in &sh.normals { o.v(*n, 0.0) }) }
    part(&mut o, "objs", &mut |o| for &i in &s.order { let b = &s.objs[i as usize]; for m in [&b.inv[0], &b.inv[1], &b.m[0], &b.m[1]] { o.m(m) } o.u(&[sh.roots[b.shape as usize], b.mat, b.moving as u32 | (b.hidden as u32) << 1 | ((b.m[0].det() < 0.0) as u32) << 2, b.tag]); o.v(b.grain, 0.0) });
    part(&mut o, "mats", &mut |o| for m in &s.mats { o.v(m.color, m.metal); o.f(&[m.rough, m.ior, m.glass, m.deep, m.coat, m.coat_rough, m.soft, m.velvet]); o.v(m.glow, m.fade); let (c, k, a, b) = match m.pat { Pattern::None => (ZERO, 0.0, 1.0, 0.0), Pattern::Checker(c, s) => (c, 1.0, s, 0.0), Pattern::Noise(c, s, k) => (c, 2.0, s, k), Pattern::Wood(c, s) => (c, 3.0, s, 0.0), Pattern::Marble(c, s) => (c, 4.0, s, 0.0), Pattern::Lines(c, s, w) => (c, 5.0, s, w) }; o.v(c, k); o.f(&[a, b, 0.0, 0.0]) });
    part(&mut o, "env", &mut |o| { let e = &s.env; for j in 0..e.h { for i in 0..e.w { o.v(e.px[j * e.w + i], e.cols[j * (e.w + 1) + i + 1]) } } for r in &e.rows { o.f(&[*r, 0.0, 0.0, 0.0]) } });
    part(&mut o, "lamps", &mut |o| { for l in &s.lamps { o.v(l.a, l.sum); o.v(l.u, 0.0); o.v(l.v, 0.0); o.v(l.n, 0.0); o.v(l.glow, 0.0) } if s.lamps.is_empty() { o.f(&[0.0; 20]) } });
    (o.0, at)
}
