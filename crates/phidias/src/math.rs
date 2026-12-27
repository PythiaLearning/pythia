//! Vectors, affine transforms, and the numbers the sampler draws from.
use std::ops::*;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct V3 { pub x: f32, pub y: f32, pub z: f32 }
pub const fn v3(x: f32, y: f32, z: f32) -> V3 { V3 { x, y, z } }
pub const ZERO: V3 = v3(0.0, 0.0, 0.0);
pub const ONE: V3 = v3(1.0, 1.0, 1.0);
macro_rules! op { ($t:ident, $f:ident, $o:tt) => {
    impl $t for V3 { type Output = V3; #[inline(always)] fn $f(self, b: V3) -> V3 { v3(self.x $o b.x, self.y $o b.y, self.z $o b.z) } }
    impl $t<f32> for V3 { type Output = V3; #[inline(always)] fn $f(self, b: f32) -> V3 { v3(self.x $o b, self.y $o b, self.z $o b) } }
} }
op!(Add, add, +); op!(Sub, sub, -); op!(Mul, mul, *); op!(Div, div, /);
impl Neg for V3 { type Output = V3; #[inline(always)] fn neg(self) -> V3 { v3(-self.x, -self.y, -self.z) } }
impl AddAssign for V3 { #[inline(always)] fn add_assign(&mut self, b: V3) { *self = *self + b } }
impl MulAssign for V3 { #[inline(always)] fn mul_assign(&mut self, b: V3) { *self = *self * b } }
impl MulAssign<f32> for V3 { #[inline(always)] fn mul_assign(&mut self, b: f32) { *self = *self * b } }
impl Index<usize> for V3 { type Output = f32; #[inline(always)] fn index(&self, i: usize) -> &f32 { match i { 0 => &self.x, 1 => &self.y, _ => &self.z } } }
impl IndexMut<usize> for V3 { #[inline(always)] fn index_mut(&mut self, i: usize) -> &mut f32 { match i { 0 => &mut self.x, 1 => &mut self.y, _ => &mut self.z } } }
impl V3 {
    pub const fn all(a: f32) -> V3 { v3(a, a, a) }
    #[inline(always)] pub fn dot(self, b: V3) -> f32 { self.x * b.x + self.y * b.y + self.z * b.z }
    #[inline(always)] pub fn cross(self, b: V3) -> V3 { v3(self.y * b.z - self.z * b.y, self.z * b.x - self.x * b.z, self.x * b.y - self.y * b.x) }
    #[inline(always)] pub fn len(self) -> f32 { self.dot(self).sqrt() }
    #[inline(always)] pub fn norm(self) -> V3 { let l = self.dot(self); if l > 0.0 { self * (1.0 / l.sqrt()) } else { self } }
    #[inline(always)] pub fn min(self, b: V3) -> V3 { v3(self.x.min(b.x), self.y.min(b.y), self.z.min(b.z)) }
    #[inline(always)] pub fn max(self, b: V3) -> V3 { v3(self.x.max(b.x), self.y.max(b.y), self.z.max(b.z)) }
    #[inline(always)] pub fn abs(self) -> V3 { v3(self.x.abs(), self.y.abs(), self.z.abs()) }
    #[inline(always)] pub fn top(self) -> f32 { self.x.max(self.y).max(self.z) }
    #[inline(always)] pub fn lum(self) -> f32 { 0.2126 * self.x + 0.7152 * self.y + 0.0722 * self.z }
    #[inline(always)] pub fn mix(self, b: V3, k: f32) -> V3 { self + (b - self) * k }
    pub fn map(self, f: impl Fn(f32) -> f32) -> V3 { v3(f(self.x), f(self.y), f(self.z)) }
    pub fn finite(self) -> bool { self.x.is_finite() && self.y.is_finite() && self.z.is_finite() }
    #[inline(always)] pub fn arr(self) -> [f32; 3] { [self.x, self.y, self.z] }
}
impl From<[f32; 3]> for V3 { fn from(a: [f32; 3]) -> V3 { v3(a[0], a[1], a[2]) } }

/// Two directions that make a frame with `n` (Duff et al.).
#[inline(always)]
pub fn basis(n: V3) -> (V3, V3) {
    let s = if n.z >= 0.0 { 1.0 } else { -1.0 }; let a = -1.0 / (s + n.z); let b = n.x * n.y * a;
    (v3(1.0 + s * n.x * n.x * a, s * b, -s * n.x), v3(b, s + n.y * n.y * a, -n.y))
}

/// An affine transform, by rows: three of the matrix, and the move in the fourth column.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct M34(pub [[f32; 4]; 3]);
impl Default for M34 { fn default() -> M34 { M34::ID } }
impl M34 {
    pub const ID: M34 = M34([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]);
    #[inline(always)] pub fn point(&self, p: V3) -> V3 { let m = &self.0; v3(m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3], m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3], m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3]) }
    #[inline(always)] pub fn dir(&self, p: V3) -> V3 { let m = &self.0; v3(m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z, m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z, m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z) }
    /// The transpose applied to a direction: with the inverse of a transform, how a normal follows it.
    #[inline(always)] pub fn dir_t(&self, p: V3) -> V3 { let m = &self.0; v3(m[0][0] * p.x + m[1][0] * p.y + m[2][0] * p.z, m[0][1] * p.x + m[1][1] * p.y + m[2][1] * p.z, m[0][2] * p.x + m[1][2] * p.y + m[2][2] * p.z) }
    pub fn mul(&self, b: &M34) -> M34 {
        let mut r = [[0.0; 4]; 3];
        for i in 0..3 { for j in 0..4 { r[i][j] = (0..3).map(|k| self.0[i][k] * b.0[k][j]).sum::<f32>() + if j == 3 { self.0[i][3] } else { 0.0 } } } M34(r)
    }
    pub fn mov(v: V3) -> M34 { let mut m = M34::ID; for i in 0..3 { m.0[i][3] = v[i] } m }
    pub fn scale(v: V3) -> M34 { let mut m = M34::ID; for i in 0..3 { m.0[i][i] = v[i] } m }
    /// Turn by `deg` degrees around an axis.
    pub fn turn(axis: V3, deg: f32) -> M34 {
        let a = axis.norm(); let (s, c) = deg.to_radians().sin_cos(); let k = 1.0 - c;
        M34([[c + a.x * a.x * k, a.x * a.y * k - a.z * s, a.x * a.z * k + a.y * s, 0.0], [a.y * a.x * k + a.z * s, c + a.y * a.y * k, a.y * a.z * k - a.x * s, 0.0], [a.z * a.x * k - a.y * s, a.z * a.y * k + a.x * s, c + a.z * a.z * k, 0.0]])
    }
    pub fn det(&self) -> f32 { let c = |j: usize| v3(self.0[0][j], self.0[1][j], self.0[2][j]); c(0).dot(c(1).cross(c(2))) }
    pub fn inv(&self) -> M34 {
        let m = &self.0; let r = |i: usize| v3(m[i][0], m[i][1], m[i][2]); let (a, b, c) = (r(0), r(1), r(2)); let d = a.dot(b.cross(c)); let k = if d.abs() < 1e-30 { 0.0 } else { 1.0 / d };
        let (x, y, z) = (b.cross(c) * k, c.cross(a) * k, a.cross(b) * k); let t = v3(m[0][3], m[1][3], m[2][3]);
        let mut o = M34([[x.x, y.x, z.x, 0.0], [x.y, y.y, z.y, 0.0], [x.z, y.z, z.z, 0.0]]); let q = o.dir(t); for i in 0..3 { o.0[i][3] = -q[i] } o
    }
    pub fn mix(&self, b: &M34, k: f32) -> M34 { let mut o = *self; for i in 0..3 { for j in 0..4 { o.0[i][j] += (b.0[i][j] - o.0[i][j]) * k } } o }
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Aabb { pub lo: V3, pub hi: V3 }
impl Aabb {
    pub const NONE: Aabb = Aabb { lo: V3::all(f32::INFINITY), hi: V3::all(f32::NEG_INFINITY) };
    #[inline(always)] pub fn add(&mut self, p: V3) { self.lo = self.lo.min(p); self.hi = self.hi.max(p) }
    #[inline(always)] pub fn join(&mut self, b: &Aabb) { self.lo = self.lo.min(b.lo); self.hi = self.hi.max(b.hi) }
    pub fn half_area(&self) -> f32 { let d = self.hi - self.lo; if d.x < 0.0 { 0.0 } else { d.x * d.y + d.y * d.z + d.z * d.x } }
    pub fn mid(&self) -> V3 { (self.lo + self.hi) * 0.5 }
    pub fn through(&self, m: &M34) -> Aabb { let mut b = Aabb::NONE; if self.lo.x > self.hi.x { return b } for i in 0..8 { b.add(m.point(v3(if i & 1 == 0 { self.lo.x } else { self.hi.x }, if i & 2 == 0 { self.lo.y } else { self.hi.y }, if i & 4 == 0 { self.lo.z } else { self.hi.z }))) } b }
}

// ---- numbers for the sampler: a Sobol sequence, shuffled and scrambled by hashes (Burley 2020), the same on a graphics card
#[inline(always)] pub fn hash(mut x: u32) -> u32 { x ^= x >> 16; x = x.wrapping_mul(0x7feb352d); x ^= x >> 15; x = x.wrapping_mul(0x846ca68b); x ^ (x >> 16) }
#[inline(always)] pub fn hash2(a: u32, b: u32) -> u32 { hash(a ^ b.wrapping_mul(0x9e3779b9).wrapping_add(0x7f4a7c15).wrapping_add(a << 6).wrapping_add(a >> 2)) }
#[inline(always)] fn owen(mut x: u32, seed: u32) -> u32 { x = x.reverse_bits(); x ^= x.wrapping_mul(0x3d20adea); x = x.wrapping_add(seed); x = x.wrapping_mul((seed >> 16) | 1); x ^= x.wrapping_mul(0x05526c56); x ^= x.wrapping_mul(0x53a22864); x.reverse_bits() }
#[inline(always)] fn sobol1(mut i: u32) -> u32 { let (mut r, mut v) = (0u32, 1u32 << 31); while i != 0 { if i & 1 != 0 { r ^= v } i >>= 1; v ^= v >> 1 } r }
#[inline(always)] fn unit(x: u32) -> f32 { (x >> 8) as f32 * (1.0 / 16_777_216.0) }

/// The random numbers of one path: well spread over the samples of a pixel, and unlike those of its neighbours.
#[derive(Clone, Copy)]
pub struct Draw { pub seed: u32, pub n: u32, pub dim: u32 }
impl Draw {
    pub fn new(px: u32, py: u32, n: u32, frame: u32) -> Draw { Draw { seed: hash2(hash2(px, py), frame), n, dim: 0 } }
    #[inline(always)] pub fn two(&mut self) -> (f32, f32) {
        let s = hash2(self.seed, self.dim); self.dim += 1; let i = owen(self.n, s);
        (unit(owen(i.reverse_bits(), hash(s ^ 0xa511e9b3))), unit(owen(sobol1(i), hash(s ^ 0x63d83595))))
    }
    #[inline(always)] pub fn one(&mut self) -> f32 { self.two().0 }
}
