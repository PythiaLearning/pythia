// The light of trace.rs, on a graphics card: the same paths, drawn with the same numbers.
struct Node { lo0: vec3f, at0: u32, hi0: vec3f, n0: u32, lo1: vec3f, at1: u32, hi1: vec3f, n1: u32 }
struct Tri { a: vec3f, i: u32, u: vec3f, j: u32, v: vec3f, k: u32 }
struct Obj { inv0: mat3x4f, inv1: mat3x4f, m0: mat3x4f, m1: mat3x4f, root: u32, mat: u32, flags: u32, tag: u32, grain: vec4f } // flags: 1 moving, 2 hidden, 4 turned inside out
struct Mat { color: vec3f, metal: f32, rough: f32, ior: f32, glass: f32, deep: f32, coat: f32, coat_rough: f32, soft: f32, velvet: f32, glow: vec3f, fade: f32, pcol: vec3f, kind: f32, ps: f32, pw: f32, x0: f32, x1: f32 }
struct Lamp { a: vec3f, sum: f32, u: vec3f, x0: f32, v: vec3f, x1: f32, n: vec3f, x2: f32, glow: vec3f, x3: f32 }
struct Look { w: u32, h: u32, sample: u32, bounces: u32, frame: u32, lamps: u32, lamp_total: f32, clamp_: f32, at: vec3f, blur: f32, f: vec3f, focus: f32, r: vec3f, k: f32, u: vec3f, ratio: f32,
  sun: vec3f, sun_cos: f32, sunlight: vec3f, sun_on: f32, back0: vec3f, back_on: f32, back1: vec3f, env_total: f32, ew: u32, eh: u32, root: u32, y0: u32, sh: vec3f, y1: u32 }
@group(0) @binding(0) var<uniform> L: Look;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> tris: array<Tri>;
@group(0) @binding(3) var<storage, read> normals: array<vec4f>;
@group(0) @binding(4) var<storage, read> objs: array<Obj>;
@group(0) @binding(5) var<storage, read> mats: array<Mat>;
@group(0) @binding(6) var<storage, read> env: array<vec4f>; // the sky: light, and the sums of its row; then the sums of the rows
@group(0) @binding(7) var<storage, read> lamps: array<Lamp>;
@group(0) @binding(8) var<storage, read_write> film: array<vec4f>; // four for each pixel
const PI = 3.14159265358979;
const FAR = 3.4e38;

// ---- numbers
var<private> seed: u32; var<private> dim: u32; var<private> num: u32;
fn hash(a: u32) -> u32 { var x = a; x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; return x ^ (x >> 16u); }
fn hash2(a: u32, b: u32) -> u32 { return hash(a ^ (b * 0x9e3779b9u + 0x7f4a7c15u + (a << 6u) + (a >> 2u))); }
fn owen(a: u32, s: u32) -> u32 { var x = reverseBits(a); x ^= x * 0x3d20adeau; x += s; x *= (s >> 16u) | 1u; x ^= x * 0x05526c56u; x ^= x * 0x53a22864u; return reverseBits(x); }
fn sobol1(a: u32) -> u32 { var i = a; var r = 0u; var v = 1u << 31u; while (i != 0u) { if ((i & 1u) != 0u) { r ^= v; } i >>= 1u; v ^= v >> 1u; } return r; }
fn unit(x: u32) -> f32 { return f32(x >> 8u) * (1.0 / 16777216.0); }
fn two() -> vec2f { let s = hash2(seed, dim); dim++; let i = owen(num, s); return vec2f(unit(owen(reverseBits(i), hash(s ^ 0xa511e9b3u))), unit(owen(sobol1(i), hash(s ^ 0x63d83595u)))); }

// ---- the ray tree
struct Hit { t: f32, u: f32, v: f32, tri: u32, obj: u32 }
fn pt(m: mat3x4f, p: vec3f) -> vec3f { return vec4f(p, 1.0) * m; }
fn dr(m: mat3x4f, p: vec3f) -> vec3f { return vec4f(p, 0.0) * m; }
fn drt(m: mat3x4f, p: vec3f) -> vec3f { return m[0].xyz * p.x + m[1].xyz * p.y + m[2].xyz * p.z; }
fn mixm(a: mat3x4f, b: mat3x4f, t: f32) -> mat3x4f { return a * (1.0 - t) + b * t; }
fn slab(lo: vec3f, hi: vec3f, o: vec3f, i: vec3f, far: f32) -> f32 { let a = (lo - o) * i; let b = (hi - o) * i; let l = min(a, b); let h = max(a, b); let n = max(max(l.x, l.y), max(l.z, 0.0)); let f = min(min(h.x, min(h.y, h.z)) * 1.000002, far); return select(FAR, n, n <= f); }
fn sinv(d: vec3f) -> vec3f { return 1.0 / select(d, select(vec3f(1e-20), vec3f(-1e-20), d < vec3f(0.0)), abs(d) < vec3f(1e-20)); }
var<private> st: array<u32, 44>; var<private> sd: array<f32, 44>;
/// The nearest thing along a ray; with `any`, whatever is first in the way.
fn hit(o: vec3f, d: vec3f, far0: f32, time: f32, eye: bool, any: bool) -> Hit {
  var h = Hit(far0, 0.0, 0.0, 0xffffffffu, 0u); var far = far0; var n = 0; var base = -1; var ro = o; var rd = d; var ri = sinv(d); var at = L.root; var cnt = 0u; var obj = 0u;
  loop {
    var pop = true;
    if (cnt > 0u) {
      if (base < 0) { // an object of the scene: go into its own space
        let hid = (objs[at].flags & 2u) != 0u;
        if (!(hid && (eye || any))) { obj = at; base = n; var m = objs[at].inv0; if ((objs[at].flags & 1u) != 0u) { m = mixm(m, objs[at].inv1, time); } ro = pt(m, o); rd = dr(m, d); ri = sinv(rd); at = objs[obj].root; cnt = 0u; pop = false; }
      } else { for (var q = at; q < at + cnt; q++) { let ta = tris[q].a; let tu = tris[q].u; let tv = tris[q].v; let p = cross(rd, tv); let det = dot(tu, p); if (det == 0.0) { continue; } let k = 1.0 / det; let s = ro - ta; let u = dot(s, p) * k; if (u < 0.0 || u > 1.0) { continue; } let c = cross(s, tu); let v = dot(rd, c) * k; if (v < 0.0 || u + v > 1.0) { continue; } let r = dot(tv, c) * k; if (r > 0.0 && r < far) { far = r; h = Hit(r, u, v, q, obj); if (any) { return h; } } } }
    } else {
      let q = nodes[at]; var a = slab(q.lo0, q.hi0, ro, ri, far); var b = slab(q.lo1, q.hi1, ro, ri, far); if ((q.at1 | q.n1) == 0u) { b = FAR; } if ((q.at0 | q.n0) == 0u && q.lo0.x > q.hi0.x) { a = FAR; }
      if (a < FAR || b < FAR) { pop = false; let s0 = q.at0 | (q.n0 << 28u); let s1 = q.at1 | (q.n1 << 28u); var f = s0; if (a <= b) { if (b < FAR && n < 44) { st[n] = s1; sd[n] = b; n++; } } else { f = s1; if (a < FAR && n < 44) { st[n] = s0; sd[n] = a; n++; } } at = f & 0x0fffffffu; cnt = f >> 28u; }
    }
    if (pop) { loop { if (base >= 0 && n == base) { base = -1; ro = o; rd = d; ri = sinv(d); } if (n == 0) { return h; } n--; if (sd[n] <= far) { at = st[n] & 0x0fffffffu; cnt = st[n] >> 28u; break; } } }
  }
  return h;
}

// ---- patterns
fn lattice(p: vec3i) -> f32 { return f32(hash(u32(p.x) ^ hash(u32(p.y) ^ hash(u32(p.z) ^ 0x51ed270bu))) >> 8u) / 16777216.0; }
fn noise(p: vec3f) -> f32 { let f = floor(p); let d = p - f; let k = d * d * d * (d * (d * 6.0 - 15.0) + 10.0); let i = vec3i(f); let e = vec2i(0, 1);
  return mix(mix(mix(lattice(i), lattice(i + e.yxx), k.x), mix(lattice(i + e.xyx), lattice(i + e.yyx), k.x), k.y), mix(mix(lattice(i + e.xxy), lattice(i + e.yxy), k.x), mix(lattice(i + e.xyy), lattice(i + e.yyy), k.x), k.y), k.z); }
fn fbm(q: vec3f, n: i32) -> f32 { var p = q; var s = 0.0; var a = 0.5; var t = 0.0; for (var i = 0; i < n; i++) { s += a * noise(p); t += a; a *= 0.5; p = vec3f(p.y + 17.3, p.z - 4.1, p.x + 9.7) * 2.03; } return s / t; }
fn ease(a: f32, b: f32, x: f32) -> f32 { let t = clamp((x - a) / (b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }
fn line(x: f32, s: f32, w: f32) -> bool { return abs(x / s - round(x / s)) * s < w * 0.5; }
fn paint(m: Mat, p: vec3f) -> vec3f {
  let k = i32(m.kind); let q = p / m.ps; if (k == 0) { return m.color; }
  if (k == 1) { let f = floor(q + 1e-3); let s = f.x + f.y + f.z; return select(m.pcol, m.color, s - 2.0 * floor(s * 0.5) < 0.5); }
  if (k == 2) { return mix(m.color, m.pcol, ease(0.35, 0.65, fbm(q, 5))); }
  if (k == 3) { let r = sqrt(q.x * q.x + q.z * q.z) * 3.0 + fbm(vec3f(q.x, q.y * 0.15, q.z), 4) * 2.2; let g = fbm(vec3f(q.x * 14.0, q.y * 0.6, q.z * 14.0), 3); let f = fract(r); return mix(m.color, m.pcol, (ease(0.0, 0.75, f) - ease(0.88, 1.0, f)) * 0.75 + g * 0.25); }
  if (k == 4) { let v = abs(sin(q.x * 1.3 + q.y * 0.8 + q.z + fbm(q * 1.4, 6) * 5.0)); return mix(m.color, m.pcol, (1.0 - ease(0.0, 0.22, v)) * 0.85 + fbm(q * 0.7, 4) * 0.12); }
  return select(m.color, m.pcol, line(p.x, m.ps, m.pw) || line(p.z, m.ps, m.pw));
}

// ---- how matter answers
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn top(c: vec3f) -> f32 { return max(c.x, max(c.y, c.z)); }
fn schlick(c: f32) -> f32 { let x = clamp(1.0 - c, 0.0, 1.0); let y = x * x; return y * y * x; }
fn fresnel(c: f32, eta: f32) -> f32 { let q = eta * eta - 1.0 + c * c; if (q <= 0.0) { return 1.0; } let g = sqrt(q); let a = (g - c) / (g + c); let b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0); return 0.5 * a * a * (1.0 + b * b); }
fn ggx(a: f32, z: f32) -> f32 { let a2 = a * a; let d = z * z * (a2 - 1.0) + 1.0; return a2 / (PI * d * d); }
fn lam(a: f32, z: f32) -> f32 { return 0.5 * (sqrt(1.0 + a * a * (1.0 / max(z * z, 1e-8) - 1.0)) - 1.0); }
fn facet(o: vec3f, a: f32, u: f32, v: f32) -> vec3f { let w = normalize(vec3f(o.x * a, o.y * a, o.z)); let z = (1.0 - v) * (1.0 + w.z) - w.z; let s = sqrt(max(1.0 - z * z, 0.0)); let p = 2.0 * PI * u; let h = vec3f(s * cos(p), s * sin(p), z) + w; return normalize(vec3f(h.x * a, h.y * a, max(h.z, 1e-6))); }
fn cosine(u: f32, v: f32) -> vec3f { let p = 2.0 * PI * u; let r = sqrt(v); return vec3f(r * cos(p), r * sin(p), sqrt(max(1.0 - v, 0.0))); }
fn ball(u: f32, v: f32) -> vec3f { let z = 1.0 - 2.0 * u; let r = sqrt(max(1.0 - z * z, 0.0)); let p = 2.0 * PI * v; return vec3f(r * cos(p), r * sin(p), z); }
struct Fr { x: vec3f, y: vec3f }
fn basis(n: vec3f) -> Fr { let s = select(-1.0, 1.0, n.z >= 0.0); let a = -1.0 / (s + n.z); let b = n.x * n.y * a; return Fr(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y)); }
struct Bs { color: vec3f, metal: f32, f0: vec3f, a: f32, o: vec3f, coat: f32, ca: f32, velvet: f32, wd: f32, ws: f32, wc: f32 }
fn bsnew(m: Mat, color: vec3f, o: vec3f, blunt: f32) -> Bs { let r = max(m.rough, blunt); let c = max(m.coat_rough, blunt); let q = (m.ior - 1.0) / (m.ior + 1.0); let f0 = mix(vec3f(q * q), color, m.metal); let s = schlick(o.z); let wc = m.coat * (0.04 + 0.96 * s); let ws = lum(f0 + (1.0 - f0) * s) * (1.0 - wc); let wd = (lum(color) * 0.9 + m.velvet * 0.1) * (1.0 - m.metal) * (1.0 - wc); let t = max(wc + ws + wd, 1e-6); return Bs(color, m.metal, f0, max(r * r, 0.0012), o, m.coat, max(c * c, 0.0012), m.velvet, wd / t, ws / t, wc / t); }
fn eval(b: Bs, i: vec3f) -> vec4f {
  let o = b.o; if (i.z <= 0.0 || o.z <= 0.0) { return vec4f(0.0); } let h = normalize(i + o); let s = schlick(max(dot(o, h), 0.0)); let lo = lam(b.a, o.z); let li = lam(b.a, i.z); let d = ggx(b.a, h.z); var f = (b.f0 + (1.0 - b.f0) * s) * (d / ((1.0 + lo + li) * 4.0 * o.z)); var pdf = b.ws * d / ((1.0 + lo) * 4.0 * o.z);
  if (b.metal < 1.0) { let k = (1.0 - b.f0.x * (1.0 - b.metal) - 0.96 * schlick(o.z)) * (1.0 - 0.96 * schlick(i.z)) * 1.04; f += b.color * ((1.0 - b.metal) * max(k, 0.0) * i.z / PI) + mix(vec3f(b.velvet * s * i.z * (1.0 - b.metal)), b.color * (b.velvet * s * i.z), 0.5); } pdf += b.wd * i.z / PI;
  if (b.coat > 0.0) { let lo = lam(b.ca, o.z); let li = lam(b.ca, i.z); let d = ggx(b.ca, h.z); let fc = b.coat * (0.04 + 0.96 * s); f = f * ((1.0 - b.coat * (0.04 + 0.96 * schlick(o.z))) * (1.0 - b.coat * (0.04 + 0.96 * schlick(i.z)))) + vec3f(fc * d / ((1.0 + lo + li) * 4.0 * o.z)); pdf += b.wc * d / ((1.0 + lo) * 4.0 * o.z); } return vec4f(f, pdf);
}
fn pick(b: Bs, l: f32, u: f32, v: f32) -> vec3f { if (l < b.wd) { return cosine(u, v); } let h = facet(b.o, select(b.ca, b.a, l < b.wd + b.ws), u, v); return h * (2.0 * dot(b.o, h)) - b.o; }

// ---- the sky
fn envuv(d: vec3f) -> vec2f { let u = atan2(d.z, d.x) / (2.0 * PI); return vec2f(select(u, u + 1.0, u < 0.0), acos(clamp(d.y, -1.0, 1.0)) / PI); }
fn envat(d: vec3f) -> vec3f { let w = f32(L.ew); let h = f32(L.eh); let q = envuv(d); let x = q.x * w - 0.5; let y = clamp(q.y * h - 0.5, 0.0, h - 1.0); let i = floor(x); let j = floor(y); let i0 = u32(i + w) % L.ew; let i1 = (i0 + 1u) % L.ew; let j0 = u32(j); let j1 = min(j0 + 1u, L.eh - 1u); return mix(mix(env[j0 * L.ew + i0].xyz, env[j0 * L.ew + i1].xyz, x - i), mix(env[j1 * L.ew + i0].xyz, env[j1 * L.ew + i1].xyz, x - i), y - j); }
fn rowsum(j: u32) -> f32 { return env[L.ew * L.eh + j].x; }
fn colsum(j: u32, i: u32) -> f32 { return select(env[j * L.ew + i - 1u].w, 0.0, i == 0u); }
fn envpdf(d: vec3f) -> f32 { if (L.env_total <= 0.0) { return 0.0; } let q = envuv(d); let i = min(u32(q.x * f32(L.ew)), L.ew - 1u); let j = min(u32(q.y * f32(L.eh)), L.eh - 1u); return (rowsum(j + 1u) - rowsum(j)) * (colsum(j, i + 1u) - colsum(j, i)) * f32(L.ew * L.eh) / (2.0 * PI * PI * max(sin(q.y * PI), 1e-5)); }
fn envpick(a: f32, b: f32) -> vec3f {
  var lo = 0u; var hi = L.eh; while (hi - lo > 1u) { let m = (lo + hi) / 2u; if (rowsum(m) <= a) { lo = m; } else { hi = m; } } let j = lo; let rw = rowsum(j + 1u) - rowsum(j); var y = 0.5; if (rw > 0.0) { y = clamp((a - rowsum(j)) / rw, 0.0, 0.9999); }
  lo = 0u; hi = L.ew; while (hi - lo > 1u) { let m = (lo + hi) / 2u; if (colsum(j, m) <= b) { lo = m; } else { hi = m; } } let cwd = colsum(j, lo + 1u) - colsum(j, lo); var x = 0.5; if (cwd > 0.0) { x = clamp((b - colsum(j, lo)) / cwd, 0.0, 0.9999); }
  let p = (f32(lo) + x) / f32(L.ew) * 2.0 * PI; let t = (f32(j) + y) / f32(L.eh) * PI; return vec3f(sin(t) * cos(p), cos(t), sin(t) * sin(p));
}
fn mis(a: f32, b: f32) -> f32 { let x = a * a; let y = b * b; return select(0.0, x / (x + y), x + y > 0.0); }
struct Aim { d: vec3f, far: f32, li: vec3f, pdf: f32 }
/// Choose a place that shines, seen from `p`.
fn aim(p: vec3f, l: f32, u: f32, v: f32) -> Aim {
  if (l < L.sh.x) { let d = envpick(u, v); return Aim(d, FAR, envat(d), envpdf(d) * L.sh.x); }
  if (l < L.sh.x + L.sh.y) { let x = min((l - L.sh.x) / L.sh.y, 0.9999) * L.lamp_total; var lo = 0u; var hi = L.lamps; while (lo < hi) { let m = (lo + hi) / 2u; if (lamps[m].sum <= x) { lo = m + 1u; } else { hi = m; } } let q = lamps[min(lo, L.lamps - 1u)]; let r = sqrt(u); let at = q.a + q.u * (1.0 - r) + q.v * (v * r); let w = at - p; let d2 = dot(w, w); let dist = sqrt(d2); let d = w / dist; let c = -dot(q.n, d); if (c <= 1e-4) { return Aim(d, 0.0, vec3f(0.0), 0.0); } return Aim(d, dist * 0.9998, q.glow, lum(q.glow) / L.lamp_total * d2 / c * L.sh.y); }
  let z = 1.0 - u * (1.0 - L.sun_cos); let r = sqrt(max(1.0 - z * z, 0.0)); let f = basis(L.sun); let ph = 2.0 * PI * v; let om = 2.0 * PI * (1.0 - L.sun_cos); return Aim(f.x * (r * cos(ph)) + f.y * (r * sin(ph)) + L.sun * z, FAR, L.sunlight / om, L.sh.z / om);
}
fn capped(c: vec3f, b: u32) -> vec3f { let t = top(c); return select(c, c * (L.clamp_ / max(t, 1e-9)), b > 1u && t > L.clamp_); }

struct Spot { p: vec3f, out: bool, leave: vec3f, n: vec3f, ng: vec3f, local: vec3f }
fn lift(q: vec3f, a: vec3f, n: vec3f, sg: f32) -> vec3f { let k = dot(q - a, n) * sg; return select(q, q - n * (k * sg), k < 0.0); }
fn spot(h: Hit, o: vec3f, d: vec3f, time: f32) -> Spot {
  let fl = objs[h.obj].flags; var inv = objs[h.obj].inv0; var m = objs[h.obj].m0; if ((fl & 1u) != 0u) { inv = mixm(inv, objs[h.obj].inv1, time); m = mixm(m, objs[h.obj].m1, time); } let t = tris[h.tri]; let w = 1.0 - h.u - h.v; let na = normals[t.i].xyz; let nb = normals[t.j].xyz; let nc = normals[t.k].xyz;
  let local = t.a + t.u * h.u + t.v * h.v; var ng = normalize(drt(inv, cross(t.u, t.v))); if ((fl & 4u) != 0u) { ng = -ng; } var n = normalize(drt(inv, na * w + nb * h.u + nc * h.v)); let out = dot(d, ng) < 0.0; let sg = select(-1.0, 1.0, out);
  let lf = lift(local, t.a, na, sg) * w + lift(local, t.a + t.u, nb, sg) * h.u + lift(local, t.a + t.v, nc, sg) * h.v; let p = pt(m, local); if (!out) { ng = -ng; n = -n; } let v = -d; if (dot(n, v) < 1e-3) { n = normalize(n + v * (2e-3 - dot(n, v))); } let e = max(max(top(abs(p)), length(p - o)) * 2e-6, 2e-6); return Spot(p, out, pt(m, lf) + ng * e, n, ng, local * objs[h.obj].grain.xyz);
}

var<private> albedo: vec3f; var<private> guide: vec3f; var<private> depth: f32; var<private> alpha: f32;
fn path(o0: vec3f, d0: vec3f, time: f32) -> vec3f {
  var o = o0; var d = d0; var sum = vec3f(0.0); var thr = vec3f(1.0); albedo = vec3f(0.0); guide = vec3f(0.0); depth = 0.0; alpha = 1.0; var told = false; var pdf = 0.0; var mirror = true; var fog = vec3f(0.0); var blunt = 0.0; var gone = 0.0;
  for (var b = 0u; b <= L.bounces; b++) {
    let h = hit(o, d, FAR, time, b == 0u, false);
    if (h.tri == 0xffffffffu) {
      if (b == 0u) { alpha = 0.0; if (L.back_on > 0.0) { let c = mix(L.back1, L.back0, clamp(d.y * 0.9 + 0.5, 0.0, 1.0)); albedo = c; return c; } }
      var c = envat(d); if (!mirror) { c *= mis(pdf, envpdf(d) * L.sh.x); } if (L.sun_on > 0.0 && dot(d, L.sun) > L.sun_cos) { let om = 2.0 * PI * (1.0 - L.sun_cos); c += L.sunlight / om * select(mis(pdf, L.sh.z / om), 1.0, mirror); }
      sum += capped(thr * c, b); if (!told) { albedo = min(c, vec3f(1.0)); } break;
    }
    let q = spot(h, o, d, time); let m = mats[objs[h.obj].mat]; gone += h.t; thr *= exp(-fog * h.t); let l = two(); let e = two(); let j = two(); let z = two();
    if (b == 0u && m.fade > 0.0) { let k = ease(m.fade * 0.35, m.fade, length(q.p.xz)); if (j.y < k) { var c = envat(d); if (L.back_on > 0.0) { c = mix(L.back1, L.back0, clamp(d.y * 0.9 + 0.5, 0.0, 1.0)); } albedo = c; guide = vec3f(0.0); alpha = 0.0; return c; } }
    if (lum(m.glow) > 0.0) { if (q.out) { var w = 1.0; if (b == 0u) { w = min(1.35 / top(m.glow), 1.0); } else if (!mirror) { w = mis(pdf, lum(m.glow) / L.lamp_total * h.t * h.t / max(abs(dot(d, q.ng)), 1e-4) * L.sh.y); } sum += capped(thr * m.glow * w, b); } if (!told) { albedo = min(m.glow / top(m.glow), vec3f(1.0)); guide = q.n; depth = gone; } break; }
    let color = paint(m, q.local); var n = q.n; if (i32(m.kind) == 2 && m.pw > 0.0) { let ep = m.ps * 0.02; let c = fbm(q.local / m.ps, 4); let g = vec3f(fbm((q.local + vec3f(ep, 0.0, 0.0)) / m.ps, 4) - c, fbm((q.local + vec3f(0.0, ep, 0.0)) / m.ps, 4) - c, fbm((q.local + vec3f(0.0, 0.0, ep)) / m.ps, 4) - c) * (m.pw * m.ps / ep); n = normalize(n - (g - n * dot(g, n))); if (dot(n, -d) < 1e-3) { n = q.n; } }
    if (!told && ((m.rough > 0.12 && m.glass < 0.5) || b >= 2u || (m.metal < 0.5 && m.glass < 0.5))) { told = true; albedo = select(color, mix(color, vec3f(1.0), 0.5), m.metal > 0.5 && m.rough < 0.3); guide = n; depth = gone; }
    let f = basis(n); let v = -d; let lo = vec3f(dot(v, f.x), dot(v, f.y), dot(v, n));
    if (m.glass > 0.0 && (l.y < m.glass * (1.0 - m.metal) || !q.out)) {
      let r = max(m.rough, blunt * 0.5); let a = r * r; var mh = vec3f(0.0, 0.0, 1.0); if (a >= 1e-3) { mh = facet(lo, a, e.x, e.y); } let eta = select(1.0 / m.ior, m.ior, q.out); let c = max(dot(lo, mh), 0.0); let fr = fresnel(c, eta); let through = l.x >= fr;
      var w = mh * (2.0 * c) - lo; if (through) { let k = 1.0 - (1.0 - c * c) / (eta * eta); w = mh * (c / eta - sqrt(max(k, 0.0))) - lo / eta; } if (a >= 1e-3) { let x = lam(a, lo.z); let y = lam(a, abs(w.z)); thr *= (1.0 + x) / (1.0 + x + y); }
      let wd = normalize(f.x * w.x + f.y * w.y + n * w.z); if (through) { fog = select(vec3f(0.0), -log(clamp(m.color, vec3f(1e-4), vec3f(1.0))) / m.deep, q.out); } if ((dot(wd, q.ng) > 0.0) == through) { break; } o = select(q.p + q.ng * max(top(abs(q.p)) * 2e-6, 2e-6), q.p - q.ng * max(length(q.leave - q.p), 2e-6), through); d = wd; mirror = true; if (a > 0.02) { blunt = max(blunt, m.rough * 0.5); }
    } else {
      var k = bsnew(m, color, lo, blunt); var l1 = l.x;
      if (m.soft > 0.0 && l1 < k.wd) {
        let t = 1.0 - exp(-5.09406 * color + 2.61188 * color * color - 4.31805 * color * color * color); let a = lum(color); let sg = 1.0 / (m.soft * (1.9 - a + 3.5 * (a - 0.8) * (a - 0.8))); thr *= max(1.0 - k.f0.x - 0.96 * schlick(lo.z), 0.0) / k.wd; var p = q.p - q.ng * max(length(q.leave - q.p), 2e-6); let c = cosine(e.x, e.y); let g = basis(q.ng); var w = g.x * c.x + g.y * c.y - q.ng * c.z; var end = false; var h2 = h;
        for (var i = 0; i < 64; i++) { let r = two(); let far = -log(max(1.0 - r.x, 1e-9)) / sg; h2 = hit(p, w, far, time, false, false); if (h2.tri != 0xffffffffu) { end = true; break; } p += w * far; thr *= t; if (i > 6) { let s = clamp(top(thr), 0.05, 0.97); if (r.y > s) { break; } thr /= s; } let x = two(); w = ball(x.x, x.y); }
        if (!end) { break; } let y = spot(h2, p, w, time); let ng = -y.ng; let nn = -y.n; let leave = y.p + ng * max(length(y.leave - y.p), 4e-6); let fr = basis(nn);
        let s = aim(leave, z.x, j.x, j.y); if (s.pdf > 0.0 && dot(s.d, ng) > 0.0) { let c = max(dot(s.d, nn), 0.0) / PI; if (c > 0.0 && hit(leave, s.d, s.far, time, false, true).tri == 0xffffffffu) { sum += capped(thr * s.li * (c * mis(s.pdf, c) / s.pdf), b); } }
        let cs = cosine(z.y, l.y); let nd = normalize(fr.x * cs.x + fr.y * cs.y + nn * cs.z); if (dot(nd, ng) <= 0.0) { break; } o = leave; d = nd; pdf = cs.z / PI; mirror = false; blunt = 0.6; continue;
      }
      if (m.soft > 0.0) { let s = 1.0 / max(1.0 - k.wd, 1e-3); thr *= s; l1 = (l1 - k.wd) * s; k.ws *= s; k.wc *= s; k.wd = 0.0; k.color = vec3f(0.0); }
      let s = aim(q.leave, z.x, j.x, j.y); if (s.pdf > 0.0 && dot(s.d, q.ng) > 0.0 && lum(s.li) > 0.0) { let w = eval(k, vec3f(dot(s.d, f.x), dot(s.d, f.y), dot(s.d, n))); if (top(w.xyz) > 0.0 && hit(q.leave, s.d, s.far, time, false, true).tri == 0xffffffffu) { sum += capped(thr * w.xyz * s.li * (mis(s.pdf, w.w) / s.pdf), b); } }
      let w = pick(k, l1, e.x, e.y); let r = eval(k, w); if (r.w <= 0.0) { break; } let wd = normalize(f.x * w.x + f.y * w.y + n * w.z); if (dot(wd, q.ng) <= 0.0) { break; } thr *= r.xyz / r.w; pdf = r.w; mirror = false; o = q.leave; d = wd; if (l1 < k.wd) { blunt = max(blunt, 0.35); }
    }
    if (b >= 3u) { let s = clamp(top(thr), 0.05, 0.97); if (z.y > s) { break; } thr /= s; }
  }
  return sum;
}
fn bell(u: f32) -> f32 { let t = u * 2.0 - 1.0; return 0.5 + select(1.0 - sqrt(1.0 - t), sqrt(1.0 + t) - 1.0, t < 0.0); }
@compute @workgroup_size(8, 4)
fn trace(@builtin(global_invocation_id) g: vec3u) {
  let x = g.x; let y = g.y + L.y0; if (x >= L.w || y >= L.y1) { return; } seed = hash2(hash2(x, y), L.frame); num = L.sample; dim = 0u;
  let f = two(); let lens = two(); let time = two().x; let px = (f32(x) + bell(f.x)) / f32(L.w); let py = (f32(y) + bell(f.y)) / f32(L.h); var d = normalize(L.f + L.r * ((px * 2.0 - 1.0) * L.k) + L.u * ((1.0 - py * 2.0) * L.k / L.ratio)); var o = L.at;
  if (L.blur > 0.0) { let p = o + d * (L.focus / dot(d, L.f)); let a = sqrt(lens.y) * L.blur * 0.5; let t = 2.0 * PI * lens.x; o += L.r * (a * cos(t)) + L.u * (a * sin(t)); d = normalize(p - o); }
  var c = path(o, d, time); if (!(top(abs(c)) < 1e9)) { c = vec3f(0.0); } let i = (y * L.w + x) * 4u; let h = (L.sample & 1u); film[i + h] += vec4f(c, 0.0); film[i + 2u] += vec4f(albedo, depth); film[i + 3u] += vec4f(guide, alpha);
}
