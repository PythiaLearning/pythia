//! Light: paths from the camera through the scene, each matter answering as it would.
use crate::{bvh::Hit, math::*, scene::*};
use std::f32::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct Opt { pub w: usize, pub h: usize, /** paths for each pixel */ pub spp: u32, /** how many paths a pixel had before these */ pub from: u32, pub bounces: u32, pub frame: u32, /** the most one path may add after its first bounce */ pub clamp: f32 }
impl Default for Opt { fn default() -> Opt { Opt { w: 960, h: 540, spp: 64, from: 0, bounces: 8, frame: 0, clamp: 12.0 } } }

/// What came back: light in two halves (their difference says how sure it is), and what each pixel looks at.
#[derive(Clone, Default)]
pub struct Film { pub w: usize, pub h: usize, pub a: Vec<V3>, pub b: Vec<V3>, pub albedo: Vec<V3>, pub normal: Vec<V3>, pub depth: Vec<f32>, pub alpha: Vec<f32>, pub n: u32, /** twice the way to what is looked at: the measure of what is near and far */ pub far: f32 }
impl Film {
    pub fn new(w: usize, h: usize) -> Film { let n = w * h; Film { w, h, a: vec![ZERO; n], b: vec![ZERO; n], albedo: vec![ZERO; n], normal: vec![ZERO; n], depth: vec![0.0; n], alpha: vec![0.0; n], n: 0, far: 1.0 } }
    pub fn color(&self) -> Vec<V3> { self.a.iter().zip(&self.b).map(|(&a, &b)| (a + b) * 0.5).collect() }
}

#[inline(always)] fn schlick(c: f32) -> f32 { let x = (1.0 - c).clamp(0.0, 1.0); let y = x * x; y * y * x }
/// How much light a clear surface sends back. `eta`: the index on the other side over the one here.
#[inline] fn fresnel(c: f32, eta: f32) -> f32 { let g = eta * eta - 1.0 + c * c; if g <= 0.0 { return 1.0 } let g = g.sqrt(); let a = (g - c) / (g + c); let b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0); 0.5 * a * a * (1.0 + b * b) }
#[inline(always)] fn ggx(a: f32, hz: f32) -> f32 { let a2 = a * a; let d = hz * hz * (a2 - 1.0) + 1.0; a2 / (PI * d * d) }
#[inline(always)] fn lam(a: f32, z: f32) -> f32 { let z2 = (z * z).max(1e-8); 0.5 * ((1.0 + a * a * (1.0 / z2 - 1.0)).sqrt() - 1.0) }
/// A small mirror among those that `o` can see (Dupuy and Benyoub).
#[inline] fn facet(o: V3, a: f32, u: f32, v: f32) -> V3 { let w = v3(o.x * a, o.y * a, o.z).norm(); let z = (1.0 - v) * (1.0 + w.z) - w.z; let s = (1.0 - z * z).max(0.0).sqrt(); let (sp, cp) = (2.0 * PI * u).sin_cos(); let h = v3(s * cp, s * sp, z) + w; v3(h.x * a, h.y * a, h.z.max(1e-6)).norm() }
#[inline] fn cosine(u: f32, v: f32) -> V3 { let (s, c) = (2.0 * PI * u).sin_cos(); let r = v.sqrt(); v3(r * c, r * s, (1.0 - v).max(0.0).sqrt()) }
fn ball(u: f32, v: f32) -> V3 { let z = 1.0 - 2.0 * u; let r = (1.0 - z * z).max(0.0).sqrt(); let (s, c) = (2.0 * PI * v).sin_cos(); v3(r * c, r * s, z) }

// ---- patterns, in the shape's own space
fn lattice(x: i32, y: i32, z: i32) -> f32 { (hash(x as u32 ^ hash(y as u32 ^ hash(z as u32 ^ 0x51ed270b))) >> 8) as f32 / 16_777_216.0 }
pub fn noise(p: V3) -> f32 {
    let f = p.map(f32::floor); let d = p - f; let k = d.map(|t| t * t * t * (t * (t * 6.0 - 15.0) + 10.0)); let (x, y, z) = (f.x as i32, f.y as i32, f.z as i32); let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    l(l(l(lattice(x, y, z), lattice(x + 1, y, z), k.x), l(lattice(x, y + 1, z), lattice(x + 1, y + 1, z), k.x), k.y), l(l(lattice(x, y, z + 1), lattice(x + 1, y, z + 1), k.x), l(lattice(x, y + 1, z + 1), lattice(x + 1, y + 1, z + 1), k.x), k.y), k.z)
}
pub fn fbm(mut p: V3, n: usize) -> f32 { let (mut s, mut a, mut t) = (0.0, 0.5, 0.0); for _ in 0..n { s += a * noise(p); t += a; a *= 0.5; p = v3(p.y + 17.3, p.z - 4.1, p.x + 9.7) * 2.03 } s / t }
pub fn smooth(a: f32, b: f32, x: f32) -> f32 { let t = ((x - a) / (b - a)).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }
fn paint(m: &Mat, p: V3) -> V3 {
    match m.pat {
        Pattern::None => m.color,
        Pattern::Checker(c, s) => { let q = (p / s + V3::all(1e-3)).map(f32::floor); if (q.x + q.y + q.z).rem_euclid(2.0) < 0.5 { m.color } else { c } }
        Pattern::Noise(c, s, _) => m.color.mix(c, smooth(0.35, 0.65, fbm(p / s, 5))),
        Pattern::Wood(c, s) => { let q = p / s; let r = (q.x * q.x + q.z * q.z).sqrt() * 3.0 + fbm(v3(q.x, q.y * 0.15, q.z), 4) * 2.2; let g = fbm(v3(q.x * 14.0, q.y * 0.6, q.z * 14.0), 3); let f = r - r.floor(); m.color.mix(c, (smooth(0.0, 0.75, f) - smooth(0.88, 1.0, f)) * 0.75 + g * 0.25) }
        Pattern::Marble(c, s) => { let q = p / s; let v = (q.x * 1.3 + q.y * 0.8 + q.z + fbm(q * 1.4, 6) * 5.0).sin().abs(); m.color.mix(c, (1.0 - smooth(0.0, 0.22, v)) * 0.85 + fbm(q * 0.7, 4) * 0.12) }
        Pattern::Lines(c, s, w) => { let e = |x: f32| { let f = (x / s - (x / s).round()).abs() * s; f < w * 0.5 }; if e(p.x) || e(p.z) { c } else { m.color } }
    }
}

/// How a point of a surface answers, seen from `o` in its own frame (z is outwards).
struct Bs { color: V3, f0: V3, metal: f32, a: f32, coat: f32, ca: f32, velvet: f32, o: V3, wd: f32, ws: f32, wc: f32 }
impl Bs {
    fn new(m: &Mat, color: V3, o: V3, blunt: f32) -> Bs {
        let r = m.rough.max(blunt); let a = (r * r).max(0.0012); let c = m.coat_rough.max(blunt); let ca = (c * c).max(0.0012); let k = ((m.ior - 1.0) / (m.ior + 1.0)).powi(2); let f0 = V3::all(k).mix(color, m.metal); let s = schlick(o.z);
        let wc = m.coat * (0.04 + 0.96 * s); let ws = (f0 + (ONE - f0) * s).lum() * (1.0 - wc); let wd = (color.lum() * 0.9 + m.velvet * 0.1) * (1.0 - m.metal) * (1.0 - wc); let t = (wc + ws + wd).max(1e-6); Bs { color, f0, metal: m.metal, a, coat: m.coat, ca, velvet: m.velvet, o, wd: wd / t, ws: ws / t, wc: wc / t }
    }
    /// Light sent from `i` to `o`, times the cosine, and how likely `pick` is to choose `i`.
    fn eval(&self, i: V3) -> (V3, f32) {
        let o = self.o; if i.z <= 0.0 || o.z <= 0.0 { return (ZERO, 0.0) } let h = (i + o).norm(); let c = o.dot(h).max(0.0); let s = schlick(c); let (lo, li) = (lam(self.a, o.z), lam(self.a, i.z)); let d = ggx(self.a, h.z);
        let fr = self.f0 + (ONE - self.f0) * s; let mut f = fr * (d / ((1.0 + lo + li) * 4.0 * o.z)); let mut pdf = self.ws * d / ((1.0 + lo) * 4.0 * o.z);
        if self.metal < 1.0 { let k = (1.0 - self.f0.x * (1.0 - self.metal) - 0.96 * schlick(o.z)) * (1.0 - 0.96 * schlick(i.z)) * 1.04; f += self.color * ((1.0 - self.metal) * k.max(0.0) * i.z / PI) + V3::all(self.velvet * s * i.z * (1.0 - self.metal)).mix(self.color * (self.velvet * s * i.z), 0.5) } pdf += self.wd * i.z / PI;
        if self.coat > 0.0 { let (lo, li) = (lam(self.ca, o.z), lam(self.ca, i.z)); let d = ggx(self.ca, h.z); let fc = self.coat * (0.04 + 0.96 * s); let keep = (1.0 - self.coat * (0.04 + 0.96 * schlick(o.z))) * (1.0 - self.coat * (0.04 + 0.96 * schlick(i.z))); f = f * keep + V3::all(fc * d / ((1.0 + lo + li) * 4.0 * o.z)); pdf += self.wc * d / ((1.0 + lo) * 4.0 * o.z) }
        (f, pdf)
    }
    fn pick(&self, l: f32, u: f32, v: f32) -> V3 { if l < self.wd { cosine(u, v) } else { let h = facet(self.o, if l < self.wd + self.ws { self.a } else { self.ca }, u, v); h * (2.0 * self.o.dot(h)) - self.o } }
}

struct Spot { p: V3, /** where rays leave from: a little off the flat triangle, so that round things are not shaded like their triangles */ leave: V3, n: V3, ng: V3, out: bool, local: V3 }
fn spot(s: &Scene, h: &Hit, o: V3, d: V3, time: f32) -> Spot {
    let b = &s.objs[h.obj as usize]; let inv = b.inv_at(time); let m = if b.moving { b.m[0].mix(&b.m[1], time) } else { b.m[0] }; let t = &s.shapes.tris[h.tri as usize]; let w = 1.0 - h.u - h.v; let (na, nb, nc) = (s.shapes.normals[t.i as usize], s.shapes.normals[t.j as usize], s.shapes.normals[t.k as usize]);
    let local = t.a + t.u * h.u + t.v * h.v; let mut ng = inv.dir_t(t.u.cross(t.v)).norm(); if m.det() < 0.0 { ng = -ng } let mut n = inv.dir_t(na * w + nb * h.u + nc * h.v).norm(); let out = d.dot(ng) < 0.0;
    let sg = if out { 1.0 } else { -1.0 }; let off = |q: V3, a: V3| { let k = (q - a).dot(if a == t.a { na } else if a == t.a + t.u { nb } else { nc }) * sg; if k < 0.0 { q - if a == t.a { na } else if a == t.a + t.u { nb } else { nc } * (k * sg) } else { q } }; let (a, bb, c) = (t.a, t.a + t.u, t.a + t.v);
    let lift = off(local, a) * w + off(local, bb) * h.u + off(local, c) * h.v; let p = m.point(local); if !out { ng = -ng; n = -n }
    let v = -d; if n.dot(v) < 1e-3 { n = (n + v * (1e-3 - n.dot(v) + 1e-3)).norm() } let e = (p.abs().top().max((p - o).len()) * 2e-6).max(2e-6);
    Spot { p, leave: m.point(lift) + ng * e, n, ng, out, local: local * b.grain }
}

fn mis(a: f32, b: f32) -> f32 { let (x, y) = (a * a, b * b); if x + y > 0.0 { x / (x + y) } else { 0.0 } }

/// The light that reaches a point straight from what shines, weighed by `f`.
fn direct(s: &Scene, sh: &[f32; 3], p: V3, ng: V3, time: f32, l: f32, u: f32, v: f32, f: &mut dyn FnMut(V3) -> (V3, f32)) -> V3 {
    let (d, far, li, pdf) = if l < sh[0] { let d = s.env.pick(u, v); (d, f32::MAX, s.env.look(d), s.env.pdf(d) * sh[0]) }
        else if l < sh[0] + sh[1] { // a lamp: brighter and larger ones more often
            let x = ((l - sh[0]) / sh[1]).min(0.9999) * s.lamp_total; let q = &s.lamps[s.lamps.partition_point(|q| q.sum <= x).min(s.lamps.len() - 1)]; let r = u.sqrt(); let (a, b) = (1.0 - r, v * r); let at = q.a + q.u * a + q.v * b; let w = at - p; let d2 = w.dot(w); let dist = d2.sqrt(); let d = w / dist; let c = -q.n.dot(d); if c <= 1e-4 { return ZERO } (d, dist * 0.9998, q.glow, q.glow.lum() / s.lamp_total * d2 / c * sh[1]) }
        else if let Some((dir, c, deg)) = s.sky.sun { let k = (deg.to_radians() * 0.5).cos(); let z = 1.0 - u * (1.0 - k); let r = (1.0 - z * z).max(0.0).sqrt(); let (sn, cs) = (2.0 * PI * v).sin_cos(); let (x, y) = basis(dir); let om = 2.0 * PI * (1.0 - k); (x * (r * cs) + y * (r * sn) + dir * z, f32::MAX, c / om, sh[2] / om) } else { return ZERO };
    if pdf <= 0.0 || d.dot(ng) <= 0.0 || li.lum() <= 0.0 { return ZERO } let (w, q) = f(d); if w.top() <= 0.0 || s.dark(p, d, far, time) { return ZERO } w * li * (mis(pdf, q) / pdf)
}

/// Follow one path. Returns its light, and what its first surface looks like.
pub fn path(s: &Scene, mut o: V3, mut d: V3, r: &mut Draw, time: f32, opt: &Opt) -> (V3, V3, V3, f32, f32) {
    let (mut sum, mut thr) = (ZERO, ONE); let (mut albedo, mut normal, mut depth, mut alpha, mut told) = (ZERO, ZERO, 0.0f32, 1.0f32, false); let (mut pdf, mut mirror) = (0.0f32, true); let mut fog: Option<V3> = None; let mut blunt = 0.0f32; let mut gone = 0.0f32;
    let parts = [if s.env.total > 0.0 { 1.0f32 } else { 0.0 }, if s.lamp_total > 0.0 { 1.0 } else { 0.0 }, if s.sky.sun.is_some() { 1.0 } else { 0.0 }]; let t = parts.iter().sum::<f32>().max(1.0); let sh = parts.map(|x| x / t);
    for b in 0..=opt.bounces {
        let cut = |c: V3| if b > 1 { let t = c.top(); if t > opt.clamp { c * (opt.clamp / t) } else { c } } else { c };
        let Some(h) = s.hit(o, d, f32::MAX, time, b == 0) else {
            if b == 0 { alpha = 0.0; if let Some((top, low)) = s.sky.back { let k = (d.y * 0.9 + 0.5).clamp(0.0, 1.0); let c = low.mix(top, k); return (c, c, ZERO, 0.0, 0.0) } }
            let mut c = s.env.look(d) * if mirror { 1.0 } else { mis(pdf, s.env.pdf(d) * sh[0]) }; if let Some((dir, l, deg)) = s.sky.sun { let k = (deg.to_radians() * 0.5).cos(); if d.dot(dir) > k { let om = 2.0 * PI * (1.0 - k); c += l / om * if mirror { 1.0 } else { mis(pdf, sh[2] / om) } } }
            sum += cut(thr * c); if !told { albedo = c.min(ONE) } break
        };
        let q = spot(s, &h, o, d, time); let ob = &s.objs[h.obj as usize]; let m = &s.mats[ob.mat as usize]; gone += h.t; if let Some(f) = fog { thr *= f.map(|x| (-x * h.t).exp()) }
        let (l1, l2) = r.two(); let (u1, u2) = r.two(); let (e1, e2) = r.two(); let (z1, z2) = r.two();
        if b == 0 && m.fade > 0.0 { let k = smooth(m.fade * 0.35, m.fade, (q.p.x * q.p.x + q.p.z * q.p.z).sqrt()); if e2 < k { let c = match s.sky.back { Some((top, low)) => low.mix(top, (d.y * 0.9 + 0.5).clamp(0.0, 1.0)), None => s.env.look(d) }; return (c, c, ZERO, 0.0, 0.0) } }
        if m.glow.lum() > 0.0 { if q.out { let w = if mirror { 1.0 } else { mis(pdf, m.glow.lum() / s.lamp_total * h.t * h.t / (-d.dot(q.ng)).abs().max(1e-4) * sh[1]) }; sum += cut(thr * m.glow * if b == 0 { (1.35 / m.glow.top()).min(1.0) } else { w }) } if !told { albedo = (m.glow / m.glow.top()).min(ONE); normal = q.n; depth = gone } break }
        let color = paint(m, q.local); let mut n = q.n; if let Pattern::Noise(_, sz, k) = m.pat { if k > 0.0 { let e = sz * 0.02; let f = |p: V3| fbm(p / sz, 4); let c = f(q.local); let g = v3(f(q.local + v3(e, 0.0, 0.0)) - c, f(q.local + v3(0.0, e, 0.0)) - c, f(q.local + v3(0.0, 0.0, e)) - c) * (k * sz / e); n = (n - (g - n * g.dot(n))).norm(); if n.dot(-d) < 1e-3 { n = q.n } } }
        if !told && (m.rough > 0.12 && m.glass < 0.5 || b >= 2 || m.metal < 0.5 && m.glass < 0.5) { told = true; albedo = if m.metal > 0.5 && m.rough < 0.3 { color.mix(ONE, 0.5) } else { color }; normal = n; depth = gone }
        let (x, y) = basis(n); let v = -d; let lo = v3(v.dot(x), v.dot(y), v.dot(n)); let world = |w: V3| x * w.x + y * w.y + n * w.z;
        if m.glass > 0.0 && l2 < m.glass * (1.0 - m.metal) || !q.out && m.glass > 0.0 { // clear matter: one ray goes on, thrown back or through
            let a = m.rough.max(blunt * 0.5); let a = a * a; let mh = if a < 1e-3 { v3(0.0, 0.0, 1.0) } else { facet(lo, a, u1, u2) }; let eta = if q.out { m.ior } else { 1.0 / m.ior }; let c = lo.dot(mh).max(0.0); let f = fresnel(c, eta);
            let w = if l1 < f { mh * (2.0 * c) - lo } else { let k = 1.0 - (1.0 - c * c) / (eta * eta); mh * (c / eta - k.max(0.0).sqrt()) - lo / eta }; if a >= 1e-3 { let (x, y) = (lam(a, lo.z), lam(a, w.z.abs())); thr *= (1.0 + x) / (1.0 + x + y) }
            let wd = world(w).norm(); let through = l1 >= f; if through { fog = if q.out && m.color != ONE { Some(color.map(|c| -c.clamp(1e-4, 1.0).ln() / m.deep)) } else { None } } if (wd.dot(q.ng) > 0.0) == through { break } o = if through { q.p - q.ng * (q.leave - q.p).len().max(2e-6) } else { q.p + q.ng * (q.p.abs().top() * 2e-6).max(2e-6) }; d = wd; mirror = true; if a > 0.02 { blunt = blunt.max(m.rough * 0.5) }
        } else {
            let mut k = Bs::new(m, color, lo, blunt); let mut l1 = l1; if m.soft > 0.0 && l1 < k.wd { // light goes in, wanders under the surface and comes out somewhere else
                let t = color.map(|a| 1.0 - (-5.09406 * a + 2.61188 * a * a - 4.31805 * a * a * a).exp()); let a = color.lum(); let st = 1.0 / (m.soft * (1.9 - a + 3.5 * (a - 0.8) * (a - 0.8))); thr *= (1.0 - k.f0.x - 0.96 * schlick(lo.z)).max(0.0) / k.wd; let mut p = q.p - q.ng * (q.leave - q.p).len().max(2e-6); let c = cosine(u1, u2); let (gx, gy) = basis(q.ng); let mut w = gx * c.x + gy * c.y - q.ng * c.z; let mut end = None;
                for i in 0..96 { let (a, c) = r.two(); let far = -(1.0 - a).max(1e-9).ln() / st; if let Some(h2) = s.hit(p, w, far, time, false) { end = Some((h2, p, w)); break } p += w * far; thr *= t; if i > 6 { let k = thr.top().clamp(0.05, 0.97); if c > k { thr = ZERO; break } thr *= 1.0 / k } let (e, g) = r.two(); w = ball(e, g) }
                let Some((h2, p, w)) = end else { break }; if thr.top() <= 0.0 { break } let z = spot(s, &h2, p, w, time); let ng = -z.ng; let n = -z.n; let leave = z.p + ng * (z.leave - z.p).len().max(4e-6); let (x, y) = basis(n);
                sum += cut(thr * direct(s, &sh, leave, ng, time, z1, e1, e2, &mut |i| { let c = i.dot(n).max(0.0); (V3::all(c / PI), c / PI) })); let c = cosine(z2, l2); let nd = (x * c.x + y * c.y + n * c.z).norm(); if nd.dot(ng) <= 0.0 { break } o = leave; d = nd; pdf = c.z / PI; mirror = false; blunt = 0.6; continue
            }
            if m.soft > 0.0 { let q = 1.0 / (1.0 - k.wd).max(1e-3); thr *= q; l1 = (l1 - k.wd) * q; (k.ws, k.wc, k.wd, k.color) = (k.ws * q, k.wc * q, 0.0, ZERO) } // its colour comes from below
            sum += cut(thr * direct(s, &sh, q.leave, q.ng, time, z1, e1, e2, &mut |i| k.eval(v3(i.dot(x), i.dot(y), i.dot(n))))); let w = k.pick(l1, u1, u2); let (f, p) = k.eval(w); if p <= 0.0 { break } let wd = world(w).norm(); if wd.dot(q.ng) <= 0.0 { break } thr = thr * f / p; pdf = p; mirror = false; o = q.leave; d = wd; if l1 < k.wd { blunt = blunt.max(0.35) }
        }
        if b >= 3 { let k = thr.top().clamp(0.05, 0.97); if z2 > k { break } thr *= 1.0 / k } if !thr.finite() { break }
    }
    (if sum.finite() { sum } else { ZERO }, albedo, normal, depth, alpha)
}

/// A ray through a place of the picture (0..1 from the top left).
pub fn eye(c: &Camera, x: f32, y: f32, ratio: f32, lens: (f32, f32)) -> (V3, V3) {
    let f = (c.look - c.at).norm(); let r = f.cross(c.up).norm(); let u = r.cross(f); let k = 18.0 / c.lens; let d = (f + r * ((x * 2.0 - 1.0) * k) + u * ((1.0 - y * 2.0) * k / ratio)).norm(); if c.blur <= 0.0 { return (c.at, d) }
    let far = c.focus.unwrap_or((c.look - c.at).len()); let p = c.at + d * (far / d.dot(f)); let (s, q) = (2.0 * PI * lens.0).sin_cos(); let a = lens.1.sqrt() * c.blur * 0.5; let o = c.at + r * (a * q) + u * (a * s); (o, (p - o).norm())
}

/// Add `opt.spp` paths to every pixel of `film`.
pub fn render(s: &Scene, opt: &Opt, film: &mut Film, on: &(dyn Fn() + Sync)) {
    let (w, h) = (opt.w, opt.h); film.far = s.cam.reach() * 2.0; let ratio = w as f32 / h as f32; let k0 = film.n as f32 / (film.n + opt.spp) as f32;
    let line = |y: usize, (((((a, b), al), no), de), ap): (((((&mut [V3], &mut [V3]), &mut [V3]), &mut [V3]), &mut [f32]), &mut [f32])| {
        for x in 0..w { let (mut sa, mut sb, mut l, mut n, mut z, mut q) = (ZERO, ZERO, ZERO, ZERO, 0.0f32, 0.0f32);
            for i in 0..opt.spp { let mut r = Draw::new(x as u32, y as u32, opt.from + i, opt.frame); let (fx, fy) = r.two(); let lens = r.two(); let time = r.one(); // the filter: a bell two pixels wide
                let bell = |u: f32| { let t = u * 2.0 - 1.0; 0.5 + if t < 0.0 { (1.0 + t).sqrt() - 1.0 } else { 1.0 - (1.0 - t).sqrt() } }; let (o, d) = eye(&s.cam, (x as f32 + bell(fx)) / w as f32, (y as f32 + bell(fy)) / h as f32, ratio, lens); let c = path(s, o, d, &mut r, time, opt); if (opt.from + i) & 1 == 0 { sa += c.0 } else { sb += c.0 } l += c.1; n += c.2; z += c.3; q += c.4 }
            let k = 1.0 / opt.spp as f32; let half = if opt.spp > 1 { 2.0 * k } else { k }; let mx = |o: V3, n: V3, k: f32| o * k0 + n * (k * (1.0 - k0)); if opt.spp == 1 { sb = sa } a[x] = mx(a[x], sa, half); b[x] = mx(b[x], sb, half); al[x] = mx(al[x], l, k); no[x] = mx(no[x], n, k); de[x] = de[x] * k0 + z * k * (1.0 - k0); ap[x] = ap[x] * k0 + q * k * (1.0 - k0) } on();
    };
    #[cfg(feature = "parallel")] { use rayon::prelude::*; film.a.par_chunks_mut(w).zip(film.b.par_chunks_mut(w)).zip(film.albedo.par_chunks_mut(w)).zip(film.normal.par_chunks_mut(w)).zip(film.depth.par_chunks_mut(w)).zip(film.alpha.par_chunks_mut(w)).enumerate().for_each(|(y, c)| line(y, c)) }
    #[cfg(not(feature = "parallel"))] film.a.chunks_mut(w).zip(film.b.chunks_mut(w)).zip(film.albedo.chunks_mut(w)).zip(film.normal.chunks_mut(w)).zip(film.depth.chunks_mut(w)).zip(film.alpha.chunks_mut(w)).enumerate().for_each(|(y, c)| line(y, c));
    film.n += opt.spp;
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A ball under a sky that is the same everywhere: white matter must send back all that it gets, and never more.
    fn oven(m: Mat, sky: f32, spp: u32) -> V3 {
        let s = Scene::from_meshes(vec![(crate::geom::sphere(1.0, 96), m, M34::ID)], Camera { at: v3(0.0, 0.0, 6.0), look: ZERO, lens: 120.0, ..Default::default() }, Sky { top: V3::all(sky), side: V3::all(sky), below: V3::all(sky), ..Default::default() });
        let o = Opt { w: 24, h: 24, spp, bounces: 64, clamp: 1e9, ..Default::default() }; let mut f = Film::new(24, 24); render(&s, &o, &mut f, &|| {}); let c = f.color(); let mut t = ZERO; for y in 8..16 { for x in 8..16 { t += c[y * 24 + x] } } t / 64.0
    }
    #[test]
    fn no_light_is_made_or_lost() {
        let d = Mat { color: ONE, ..Mat::default() }; for (what, m, lo) in [("mirror", Mat { metal: 1.0, rough: 0.0, ..d }, 0.995), ("brushed metal", Mat { metal: 1.0, rough: 0.4, ..d }, 0.93), ("clear glass", Mat { glass: 1.0, rough: 0.0, ..d }, 0.985), ("frosted glass", Mat { glass: 1.0, rough: 0.3, ..d }, 0.85), ("plaster", Mat { rough: 1.0, ..d }, 0.9), ("plastic", Mat { rough: 0.3, ..d }, 0.93), ("lacquer", Mat { coat: 1.0, ..d }, 0.88), ("wax", Mat { soft: 0.2, ..d }, 0.8)] {
            let c = oven(m, 1.0, 256); println!("{what}: {:.4} {:.4} {:.4}", c.x, c.y, c.z); assert!(c.top() < 1.02 && c.x.min(c.y).min(c.z) > lo, "{what} sends back {c:?}")
        }
    }
    /// The same light, looked for in two ways: by aiming at the lamps, or by waiting to fall on them.
    #[test]
    fn a_lamp_lights_as_the_sums_say() {
        let lamp = Mat { glow: V3::all(10.0), ..Mat::default() }; let s = Scene::from_meshes(vec![(crate::geom::plane(40.0, 40.0), Mat { color: V3::all(0.5), rough: 1.0, ior: 1.0001, ..Mat::default() }, M34::ID), (crate::geom::plane(1.0, 1.0), lamp, M34::mov(v3(0.0, 3.0, 0.0)).mul(&M34::turn(v3(1.0, 0.0, 0.0), 180.0)))], Camera { at: v3(0.0, 1.5, 0.01), look: ZERO, up: v3(0.0, 0.0, -1.0), lens: 200.0, ..Default::default() }, Sky { top: ZERO, side: ZERO, below: ZERO, ..Default::default() });
        // right under a square of side 1 at height 3: its form factor is 0.0341 (both halves of the table for parallel plates)
        let f = { let (a, b) = (0.5f32 / 3.0, 0.5f32 / 3.0); let q = |x: f32, y: f32| x / (1.0 + x * x).sqrt() * (y / (1.0 + x * x).sqrt()).atan(); 4.0 * (q(a, b) + q(b, a)) / (2.0 * PI) }; let want = 10.0 * f * 0.5;
        let o = Opt { w: 8, h: 8, spp: 1024, bounces: 1, clamp: 1e9, ..Default::default() }; let mut film = Film::new(8, 8); render(&s, &o, &mut film, &|| {}); let c = film.color(); let got = c[8 * 4 + 4].x; assert!((got - want).abs() < want * 0.05, "{got}, not {want}");
    }
}
