//! What there is to see: objects with their matter, the light, the sky and the camera.
use crate::{bvh::*, geom::Mesh, math::*};
use std::f32::consts::PI;

/// Colour from sRGB numbers between 0 and 1 to light.
pub fn light(c: V3) -> V3 { c.map(|x| if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }) }

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pattern { None, /** a second colour, and the size of a square */ Checker(V3, f32), /** a second colour, the size, how much the surface moves with it */ Noise(V3, f32, f32), /** rings of wood */ Wood(V3, f32), Marble(V3, f32), /** a second colour every so far, on the floor: the size of a cell and the width of the line */ Lines(V3, f32, f32) }
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat { pub color: V3, pub metal: f32, pub rough: f32, pub ior: f32, pub glass: f32, /** how far light goes in coloured glass before it takes its colour */ pub deep: f32, pub coat: f32, pub coat_rough: f32, pub glow: V3, /** how far light travels under the surface */ pub soft: f32, pub velvet: f32, pub bump: f32, /** how far from the middle of the stage it melts into what is behind */ pub fade: f32, pub pat: Pattern }
impl Default for Mat { fn default() -> Mat { Mat { color: V3::all(0.8), metal: 0.0, rough: 0.5, ior: 1.5, glass: 0.0, deep: 1.0, coat: 0.0, coat_rough: 0.05, glow: ZERO, soft: 0.0, velvet: 0.0, bump: 0.0, fade: 0.0, pat: Pattern::None } } }

#[derive(Clone, Copy, Debug)]
pub struct Obj { pub shape: u32, pub mat: u32, /** from the shape to the world, when the shutter opens and when it closes */ pub m: [M34; 2], pub inv: [M34; 2], pub moving: bool, /** not seen by the camera itself, only in reflections and as light */ pub hidden: bool, /** the line of the text that made it */ pub tag: u32, /** the size of one unit of the shape, so that patterns keep theirs */ pub grain: V3 }
impl Obj {
    pub fn new(shape: usize, mat: usize, m: M34) -> Obj { let i = m.inv(); Obj { shape: shape as u32, mat: mat as u32, m: [m, m], inv: [i, i], moving: false, hidden: false, tag: 0, grain: ONE } }
    pub fn to(mut self, m: M34) -> Obj { self.moving = m != self.m[0]; self.m[1] = m; self.inv[1] = m.inv(); self }
    #[inline(always)] pub fn inv_at(&self, t: f32) -> M34 { if self.moving { self.inv[0].mix(&self.inv[1], t) } else { self.inv[0] } }
}

#[derive(Clone, Copy, Debug)]
pub struct Camera { pub at: V3, pub look: V3, pub up: V3, /** in mm, on a frame 36 mm wide */ pub lens: f32, /** width of the opening, in the units of the scene */ pub blur: f32, pub focus: Option<f32> }
impl Camera { /** the way to what is sharp */ pub fn reach(&self) -> f32 { self.focus.unwrap_or((self.look - self.at).len()) } }
impl Default for Camera { fn default() -> Camera { Camera { at: v3(5.0, 3.5, 8.0), look: v3(0.0, 0.8, 0.0), up: v3(0.0, 1.0, 0.0), lens: 50.0, blur: 0.0, focus: None } } }

/// A lamp far away: a panel in the sky, only seen in what reflects it.
#[derive(Clone, Copy, Debug)]
pub struct Panel { pub dir: V3, pub w: f32, pub h: f32, pub color: V3 }
#[derive(Clone, Debug)]
pub struct Sky { pub top: V3, pub side: V3, pub below: V3, pub panels: Vec<Panel>, /** direction, light, size in degrees */ pub sun: Option<(V3, V3, f32)>, /** what the camera sees behind everything, when it is not the sky */ pub back: Option<(V3, V3)> }
impl Default for Sky { fn default() -> Sky { Sky { top: V3::all(0.9), side: V3::all(0.7), below: V3::all(0.3), panels: vec![], sun: None, back: None } } }
impl Sky {
    pub fn at(&self, d: V3) -> V3 {
        let k = d.y.clamp(-1.0, 1.0); let mut c = if k >= 0.0 { self.side.mix(self.top, k.powf(0.6)) } else { self.side.mix(self.below, (-k * 4.0).min(1.0)) };
        for p in &self.panels { let z = p.dir; let (x, y) = { let r = if z.y.abs() > 0.99 { v3(1.0, 0.0, 0.0) } else { v3(0.0, 1.0, 0.0).cross(z).norm() }; (r, z.cross(r)) }; let q = d.dot(z); if q <= 0.05 { continue } let (a, b) = ((d.dot(x) / q).abs() / p.w, (d.dot(y) / q).abs() / p.h); let e = |v: f32| { let t = ((1.0 - v) / 0.12).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }; c += p.color * (e(a) * e(b)) } c
    }
    /// A photographer's room: a large soft lamp above, one on each side, darkness elsewhere.
    pub fn studio(k: f32) -> Sky {
        let p = |x: f32, y: f32, z: f32, w: f32, h: f32, c: f32| Panel { dir: v3(x, y, z).norm(), w, h, color: V3::all(c * k * 0.32) };
        Sky { top: V3::all(0.05 * k), side: V3::all(0.035 * k), below: V3::all(0.02 * k), panels: vec![p(-0.7, 0.75, 0.6, 0.75, 0.5, 9.0), p(1.0, 0.35, 0.25, 0.22, 0.9, 7.0), p(0.15, 0.5, -1.0, 1.1, 0.14, 8.0)], sun: None, back: None }
    }
}

/// The sky as a picture, with how much light comes from each place, so that the bright ones are looked at more often.
pub struct Env { pub w: usize, pub h: usize, pub px: Vec<V3>, pub rows: Vec<f32>, pub cols: Vec<f32>, pub total: f32 }
impl Env {
    pub fn new(s: &Sky, w: usize) -> Env {
        let h = w / 2; let mut px = Vec::with_capacity(w * h); for j in 0..h { for i in 0..w { px.push(s.at(Env::dir((i as f32 + 0.5) / w as f32, (j as f32 + 0.5) / h as f32))) } } let mut e = Env { w, h, px, rows: vec![], cols: vec![], total: 0.0 }; e.sums(); e
    }
    fn sums(&mut self) {
        let (w, h) = (self.w, self.h); self.rows = vec![0.0; h + 1]; self.cols = vec![0.0; (w + 1) * h];
        for j in 0..h { let st = ((j as f32 + 0.5) / h as f32 * PI).sin(); let mut s = 0.0; for i in 0..w { s += self.px[j * w + i].lum().max(0.0) * st; self.cols[j * (w + 1) + i + 1] = s } if s > 0.0 { for i in 0..w { self.cols[j * (w + 1) + i + 1] /= s } } self.rows[j + 1] = self.rows[j] + s }
        self.total = self.rows[h]; if self.total > 0.0 { for r in &mut self.rows { *r /= self.total } }
    }
    pub fn dir(u: f32, v: f32) -> V3 { let (sp, cp) = (u * 2.0 * PI).sin_cos(); let (st, ct) = (v * PI).sin_cos(); v3(st * cp, ct, st * sp) }
    #[inline] fn uv(d: V3) -> (f32, f32) { let u = d.z.atan2(d.x) / (2.0 * PI); (if u < 0.0 { u + 1.0 } else { u }, d.y.clamp(-1.0, 1.0).acos() / PI) }
    #[inline] pub fn look(&self, d: V3) -> V3 { let (u, v) = Env::uv(d); let (x, y) = (u * self.w as f32 - 0.5, (v * self.h as f32 - 0.5).clamp(0.0, self.h as f32 - 1.0)); let (i, j) = (x.floor(), y.floor()); let (a, b) = (x - i, y - j); let (i0, j0) = ((i as i32).rem_euclid(self.w as i32) as usize, j as usize); let (i1, j1) = ((i0 + 1) % self.w, (j0 + 1).min(self.h - 1)); let p = |i: usize, j: usize| self.px[j * self.w + i]; p(i0, j0).mix(p(i1, j0), a).mix(p(i0, j1).mix(p(i1, j1), a), b) }
    /// How likely `pick` is to give this direction.
    #[inline] pub fn pdf(&self, d: V3) -> f32 { if self.total <= 0.0 { return 0.0 } let (u, v) = Env::uv(d); let (i, j) = (((u * self.w as f32) as usize).min(self.w - 1), ((v * self.h as f32) as usize).min(self.h - 1)); let r = self.rows[j + 1] - self.rows[j]; let c = self.cols[j * (self.w + 1) + i + 1] - self.cols[j * (self.w + 1) + i]; r * c * (self.w * self.h) as f32 / (2.0 * PI * PI * (v * PI).sin().max(1e-5)) }
    pub fn pick(&self, a: f32, b: f32) -> V3 { let f = |c: &[f32], x: f32| { let i = c.partition_point(|&v| v <= x).clamp(1, c.len() - 1) - 1; let w = c[i + 1] - c[i]; (i, if w > 0.0 { ((x - c[i]) / w).clamp(0.0, 0.9999) } else { 0.5 }) }; let (j, y) = f(&self.rows, a); let (i, x) = f(&self.cols[j * (self.w + 1)..(j + 1) * (self.w + 1)], b); Env::dir((i as f32 + x) / self.w as f32, (j as f32 + y) / self.h as f32) }
}

/// A triangle that gives light, in the world.
#[derive(Clone, Copy, Debug)]
pub struct Lamp { pub a: V3, pub u: V3, pub v: V3, pub n: V3, pub glow: V3, pub sum: f32 }

pub struct Scene { pub shapes: Shapes, pub mats: Vec<Mat>, pub objs: Vec<Obj>, pub cam: Camera, pub sky: Sky, pub env: Env, pub lamps: Vec<Lamp>, pub lamp_total: f32, pub nodes: Vec<Node>, pub order: Vec<u32> }
impl Scene {
    pub fn new(shapes: Shapes, mats: Vec<Mat>, objs: Vec<Obj>, cam: Camera, sky: Sky) -> Scene {
        let env = Env::new(&sky, 512); let mut s = Scene { shapes, mats, objs: vec![], cam, sky, env, lamps: vec![], lamp_total: 0.0, nodes: vec![], order: vec![] }; s.place(objs); s
    }
    pub fn from_meshes(list: Vec<(Mesh, Mat, M34)>, cam: Camera, sky: Sky) -> Scene { let mut sh = Shapes::default(); let (mut mats, mut objs) = (vec![], vec![]); for (m, a, t) in list { mats.push(a); objs.push(Obj::new(sh.add(&m), mats.len() - 1, t)) } Scene::new(sh, mats, objs, cam, sky) }
    /// Put the objects where they are in this frame: only the small tree over them is made again.
    pub fn place(&mut self, objs: Vec<Obj>) {
        let boxes: Vec<Aabb> = objs.iter().map(|o| { let b = &self.shapes.bounds[o.shape as usize]; let mut q = b.through(&o.m[0]); if o.moving { q.join(&b.through(&o.m[1])) } let e = (q.hi - q.lo).top() * 1e-5; q.lo = q.lo - V3::all(e); q.hi = q.hi + V3::all(e); q }).collect(); self.nodes.clear(); self.order = tree(&boxes, 1, &mut self.nodes, 0); self.objs = objs; self.lamps.clear(); let mut sum = 0.0;
        for o in &self.objs { let g = self.mats[o.mat as usize].glow; if g.lum() <= 0.0 { continue } let (a, b) = self.shapes.span[o.shape as usize]; let m = &o.m[0]; for t in &self.shapes.tris[a as usize..b as usize] { let (u, v) = (m.dir(t.u), m.dir(t.v)); let x = u.cross(v); let area = x.len() * 0.5; if area <= 0.0 { continue } sum += area * g.lum(); self.lamps.push(Lamp { a: m.point(t.a), u, v, n: x.norm(), glow: g, sum }) } } self.lamp_total = sum;
    }
    /// The nearest thing along a ray.
    pub fn hit(&self, o: V3, d: V3, far: f32, time: f32, eye: bool) -> Option<Hit> {
        let mut h = Hit { t: far, u: 0.0, v: 0.0, tri: u32::MAX, obj: 0 };
        walk(&self.nodes, 0, o, d, far, |at, n, mut far| { for i in at..at + n { let k = self.order[i as usize]; let b = &self.objs[k as usize]; if eye && b.hidden { continue } let m = b.inv_at(time); let (lo, ld) = (m.point(o), m.dir(d));
            far = walk(&self.shapes.nodes, self.shapes.roots[b.shape as usize], lo, ld, far, |at, n, mut far| { for q in at..at + n { if let Some((t, u, v)) = meet(unsafe { self.shapes.tris.get_unchecked(q as usize) }, lo, ld, far) { far = t; h = Hit { t, u, v, tri: q, obj: k } } } (far, false) }); } (far, false) });
        (h.tri != u32::MAX).then_some(h)
    }
    /// Is anything in the way?
    pub fn dark(&self, o: V3, d: V3, far: f32, time: f32) -> bool {
        let mut hit = false; walk(&self.nodes, 0, o, d, far, |at, n, far| { for i in at..at + n { let b = &self.objs[self.order[i as usize] as usize]; if b.hidden { continue } let m = b.inv_at(time); let (lo, ld) = (m.point(o), m.dir(d));
            walk(&self.shapes.nodes, self.shapes.roots[b.shape as usize], lo, ld, far, |at, n, far| { for q in at..at + n { if meet(unsafe { self.shapes.tris.get_unchecked(q as usize) }, lo, ld, far).is_some() { hit = true; return (far, true) } } (far, false) }); if hit { return (far, true) } } (far, false) }); hit
    }
}
