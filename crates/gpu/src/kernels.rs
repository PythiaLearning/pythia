//! WGSL compute kernels. Everything computes in f32; weights used as the B operand of a
//! matmul (and the embedding table) may be stored as f32, f16, Q8 or Q4 and are dequantized
//! on load, so a quantized model never needs a full-precision copy in VRAM.

/// Matmul template. `LOADB(e)` reads element e of B in the chosen format.
pub const MATMUL: &str = r#"
struct P { m: u32, n: u32, k: u32, acc: u32, ars: u32, acs: u32, brs: u32, bcs: u32,
           ldc: u32, nbh: u32, rep: u32, alpha: f32, aoff: u32, boff: u32, coff: u32, qoff: u32,
           asb: u32, ash: u32, bsb: u32, bsh: u32, csb: u32, csh: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<BTYPE>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
const TS: u32 = 64u;
const BK: u32 = 16u;
var<workgroup> As: array<f32, 1024>;
var<workgroup> Bs: array<f32, 1024>;
LOADB_FN
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let zb = wg.z / p.nbh; let h = wg.z % p.nbh;
    let ao = p.aoff + zb * p.asb + h * p.ash;
    let bo = p.boff + zb * p.bsb + (h / p.rep) * p.bsh;
    let co = p.coff + zb * p.csb + h * p.csh;
    let row0 = wg.y * TS; let col0 = wg.x * TS; let tid = lid.y * 16u + lid.x;
    var acc: array<f32, 16>;
    for (var i = 0u; i < 16u; i++) { acc[i] = 0.0; }
    for (var k0 = 0u; k0 < p.k; k0 += BK) {
        for (var i = 0u; i < 4u; i++) {
            let e = tid + i * 256u; let r = e / BK; let c = e % BK; let gr = row0 + r; let gc = k0 + c;
            var va = 0.0; if (gr < p.m && gc < p.k) { va = A[ao + gr * p.ars + gc * p.acs]; }
            As[c * TS + r] = va;
            let r2 = e / TS; let c2 = e % TS; let gr2 = k0 + r2; let gc2 = col0 + c2;
            var vb = 0.0; if (gr2 < p.k && gc2 < p.n) { vb = loadb(bo + gr2 * p.brs + gc2 * p.bcs); }
            Bs[r2 * TS + c2] = vb;
        }
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk++) {
            var a: array<f32, 4>; var b: array<f32, 4>;
            for (var i = 0u; i < 4u; i++) { a[i] = As[kk * TS + lid.y * 4u + i]; b[i] = Bs[kk * TS + lid.x * 4u + i]; }
            for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) { acc[i * 4u + j] += a[i] * b[j]; } }
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < 4u; i++) {
        let r = row0 + lid.y * 4u + i;
        if (r >= p.m) { continue; }
        for (var j = 0u; j < 4u; j++) {
            let c = col0 + lid.x * 4u + j;
            if (c < p.n) {
                let idx = co + r * p.ldc + c; let v = p.alpha * acc[i * 4u + j];
                if (p.acc == 1u) { C[idx] = C[idx] + v; } else { C[idx] = v; }
            }
        }
    }
}
"#;

/// The same for one row of A, which is all there is when a model writes: y = [y +] alpha a W', where MATMUL would do the work of 64 rows.
/// The columns are shared out among the workers of a group, 32 at a time, and eight rows of W are done together.
pub const VECMAT: &str = r#"
struct P { n: u32, k: u32, acc: u32, qoff: u32, alpha: f32, a: u32, b: u32, c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<BTYPE>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
var<workgroup> sh: array<array<f32, 8>, 32>;
LOADB_FN
FOUR_FN
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let r0 = g.x * 8u; var s: array<f32, 8>; for (var i = 0u; i < 8u; i++) { s[i] = 0.0; }
    if ((p.k & 31u) == 0u) {
        for (var c = l.x * 32u; c < p.k; c += 1024u) {
            var x: array<vec4<f32>, 8>; for (var j = 0u; j < 8u; j++) { let o = c + 4u * j; x[j] = vec4<f32>(A[o], A[o + 1u], A[o + 2u], A[o + 3u]); }
            for (var r = 0u; r < 8u; r++) { if (r0 + r >= p.n) { break; } let e = (r0 + r) * p.k + c; let by = scale(e); var v = 0.0; for (var j = 0u; j < 8u; j++) { v += dot(four(e + 4u * j), x[j]); } s[r] += v * by; }
        }
    } else { for (var c = l.x; c < p.k; c += 32u) { let x = A[c]; for (var r = 0u; r < 8u; r++) { if (r0 + r >= p.n) { break; } s[r] += loadb((r0 + r) * p.k + c) * x; } } }
    sh[l.x] = s; workgroupBarrier();
    if (l.x < 8u && r0 + l.x < p.n) { var v = 0.0; for (var j = 0u; j < 32u; j++) { v += sh[j][l.x]; } v *= p.alpha; let i = r0 + l.x; if (p.acc == 1u) { C[i] = C[i] + v; } else { C[i] = v; } }
}
"#;
/// One row again, in plain numbers, for each head of attention: one worker to a column, whichever way B lies.
pub const VECHEADS: &str = r#"
struct P { n: u32, k: u32, brs: u32, bcs: u32, nbh: u32, rep: u32, ash: u32, bsh: u32, csh: u32, acs: u32, alpha: f32, a: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let c = g.x * 64u + l.x; if (c >= p.n) { return; } let a = g.y * p.ash; let b = (g.y / p.rep) * p.bsh + c * p.bcs; var v = 0.0;
    for (var i = 0u; i < p.k; i++) { v += A[a + i * p.acs] * B[b + i * p.brs]; }
    C[g.y * p.csh + c] = v * p.alpha;
}
"#;
/// Four weights in a row before their scale, and the scale.
pub fn vecmat(fmt: &str) -> String {
    let f = match fmt {
        "f32" => "fn scale(e: u32) -> f32 { return 1.0; } fn four(e: u32) -> vec4<f32> { return vec4<f32>(B[e], B[e + 1u], B[e + 2u], B[e + 3u]); }",
        "f16" => "fn scale(e: u32) -> f32 { return 1.0; } fn four(e: u32) -> vec4<f32> { return vec4<f32>(unpack2x16float(B[e >> 1u]), unpack2x16float(B[(e >> 1u) + 1u])); }",
        "q8" => "fn scale(e: u32) -> f32 { let b = e >> 5u; return unpack2x16float(B[b >> 1u])[b & 1u]; } fn four(e: u32) -> vec4<f32> { return vec4<f32>(vec4<i32>(vec4<u32>(B[p.qoff + (e >> 2u)]) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u)); }",
        _ => "fn scale(e: u32) -> f32 { let b = e >> 5u; return unpack2x16float(B[b >> 1u])[b & 1u]; } fn four(e: u32) -> vec4<f32> { let w = B[p.qoff + (e >> 3u)] >> (4u * (e & 4u)); return vec4<f32>((vec4<u32>(w) >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(15u)) - 8.0; }",
    };
    with_format(VECMAT, fmt).replace("FOUR_FN", f)
}

/// Embedding gather: out[r] = scale * W[ids[r]].
pub const GATHER: &str = r#"
struct P { n: u32, d: u32, qoff: u32, sc: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read> B: array<BTYPE>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
LOADB_FN
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u; if (i >= p.n * p.d) { return; }
    let r = i / p.d; let j = i % p.d; o[i] = p.sc * loadb(ids[r] * p.d + j);
}
"#;

pub fn with_format(src: &str, fmt: &str) -> String {
    let (ty, f) = match fmt {
        "f32" => ("f32", "fn loadb(e: u32) -> f32 { return B[e]; }"),
        "f16" => ("u32", "fn loadb(e: u32) -> f32 { return unpack2x16float(B[e >> 1u])[e & 1u]; }"),
        "q8" => ("u32", "fn loadb(e: u32) -> f32 { let b = e >> 5u; let s = unpack2x16float(B[b >> 1u])[b & 1u];
            let w = B[p.qoff + (e >> 2u)]; let q = i32(w << (24u - 8u * (e & 3u))) >> 24u; return f32(q) * s; }"),
        _ => ("u32", "fn loadb(e: u32) -> f32 { let b = e >> 5u; let s = unpack2x16float(B[b >> 1u])[b & 1u];
            let w = B[p.qoff + (e >> 3u)]; let q = (w >> (4u * (e & 7u))) & 15u; return (f32(q) - 8.0) * s; }"),
    };
    src.replace("BTYPE", ty).replace("LOADB_FN", f)
}

pub const RMS_FWD: &str = r#"
struct P { n: u32, d: u32, eps: f32, p0: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> xh: array<f32>;
@group(0) @binding(4) var<storage, read_write> rs: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
var<workgroup> sh: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let r = wg.x + wg.y * nw.x; if (r >= p.n) { return; }
    let o = r * p.d; var s = 0.0;
    for (var j = l.x; j < p.d; j += 64u) { s += x[o + j] * x[o + j]; }
    sh[l.x] = s; workgroupBarrier();
    for (var k = 32u; k > 0u; k >>= 1u) { if (l.x < k) { sh[l.x] += sh[l.x + k]; } workgroupBarrier(); }
    let inv = 1.0 / sqrt(sh[0] / f32(p.d) + p.eps);
    if (l.x == 0u) { rs[r] = inv; }
    for (var j = l.x; j < p.d; j += 64u) { let v = x[o + j] * inv; xh[o + j] = v; y[o + j] = v * w[j]; }
}
"#;

/// dx += d rms / dx (input gradient only; the norm weights are frozen).
pub const RMS_BWD: &str = r#"
struct P { n: u32, d: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> xh: array<f32>;
@group(0) @binding(2) var<storage, read> rs: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read> dy: array<f32>;
@group(0) @binding(5) var<storage, read_write> dx: array<f32>;
var<workgroup> sh: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let r = wg.x + wg.y * nw.x; if (r >= p.n) { return; }
    let o = r * p.d; var s = 0.0;
    for (var j = l.x; j < p.d; j += 64u) { s += dy[o + j] * w[j] * xh[o + j]; }
    sh[l.x] = s; workgroupBarrier();
    for (var k = 32u; k > 0u; k >>= 1u) { if (l.x < k) { sh[l.x] += sh[l.x + k]; } workgroupBarrier(); }
    let m = sh[0] / f32(p.d); let q = rs[r];
    for (var j = l.x; j < p.d; j += 64u) { dx[o + j] += q * (dy[o + j] * w[j] - m * xh[o + j]); }
}
"#;

pub const ROPE: &str = r#"
struct P { n: u32, t: u32, nh: u32, hd: u32, pos0: u32, back: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> cs: array<f32>;
@group(0) @binding(3) var<storage, read> sn: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let h2 = p.hd / 2u; let i = g.x + g.y * nw.x * 256u; if (i >= p.n * p.nh * h2) { return; }
    let r = i / (p.nh * h2); let hh = (i / h2) % p.nh; let k = i % h2;
    let pos = p.pos0 + r % p.t; let c = cs[pos * h2 + k]; let s = sn[pos * h2 + k];
    let o = r * p.nh * p.hd + hh * p.hd + k; let x1 = x[o]; let x2 = x[o + h2];
    if (p.back == 1u) { x[o] = x1 * c + x2 * s; x[o + h2] = x2 * c - x1 * s; }
    else { x[o] = x1 * c - x2 * s; x[o + h2] = x2 * c + x1 * s; }
}
"#;

pub const ADD_BIAS: &str = r#"
struct P { n: u32, d: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u; if (i >= p.n * p.d) { return; } y[i] += b[i % p.d];
}
"#;

/// Causal softmax over rows of S in place; row r is query (r % t) at position p0 + r % t.
/// `win`: how many of the last tokens it sees, itself included (0: all of them).
pub const SOFTMAX: &str = r#"
struct P { rows: u32, cols: u32, ld: u32, t: u32, p0: u32, win: u32, b: u32, c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> lse: array<f32>;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let r = wg.x + wg.y * nw.x; if (r >= p.rows) { return; }
    let o = r * p.ld; let lim = min(p.p0 + r % p.t + 1u, p.cols); var lo = 0u; if (p.win > 0u && lim > p.win) { lo = lim - p.win; }
    var m = -3.0e38;
    for (var j = l.x; j < lim; j += 256u) { if (j >= lo) { m = max(m, S[o + j]); } }
    sh[l.x] = m; workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) { if (l.x < k) { sh[l.x] = max(sh[l.x], sh[l.x + k]); } workgroupBarrier(); }
    let mx = sh[0]; workgroupBarrier();
    var s = 0.0;
    for (var j = l.x; j < lim; j += 256u) { if (j >= lo) { let e = exp(S[o + j] - mx); S[o + j] = e; s += e; } }
    sh[l.x] = s; workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) { if (l.x < k) { sh[l.x] += sh[l.x + k]; } workgroupBarrier(); }
    let z = sh[0]; let iz = 1.0 / z;
    for (var j = l.x; j < p.cols; j += 256u) { if (j < lim && j >= lo) { S[o + j] *= iz; } else { S[o + j] = 0.0; } }
    if (l.x == 0u) { lse[r] = mx + log(z); }
}
"#;

/// Recompute probabilities from scores: P = exp(S - lse), zero outside what the token sees.
pub const ATTN_P: &str = r#"
struct P { rows: u32, cols: u32, ld: u32, t: u32, p0: u32, win: u32, b: u32, c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> S: array<f32>;
@group(0) @binding(2) var<storage, read> lse: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u; if (i >= p.rows * p.cols) { return; }
    let r = i / p.cols; let j = i % p.cols; let o = r * p.ld + j;
    let q = p.p0 + r % p.t; if (j <= q && (p.win == 0u || j + p.win > q)) { S[o] = exp(S[o] - lse[r]); } else { S[o] = 0.0; }
}
"#;

/// D[(b,h,i)] = dO_i . O_i over one head.
pub const ROWDOT: &str = r#"
struct P { b: u32, t: u32, h: u32, hd: u32, qd: u32, a: u32, c: u32, d: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> dO: array<f32>;
@group(0) @binding(2) var<storage, read> O: array<f32>;
@group(0) @binding(3) var<storage, read_write> D: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u; if (i >= p.b * p.h * p.t) { return; }
    let ti = i % p.t; let hh = (i / p.t) % p.h; let bb = i / (p.t * p.h);
    let o = (bb * p.t + ti) * p.qd + hh * p.hd; var s = 0.0;
    for (var e = 0u; e < p.hd; e++) { s += dO[o + e] * O[o + e]; }
    D[i] = s;
}
"#;

/// dS = P * (dP - D_row), in place in dP.
pub const ATTN_DS: &str = r#"
struct P { rows: u32, cols: u32, ld: u32, t: u32, p0: u32, win: u32, b: u32, c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Pm: array<f32>;
@group(0) @binding(2) var<storage, read> D: array<f32>;
@group(0) @binding(3) var<storage, read_write> dP: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u; if (i >= p.rows * p.cols) { return; }
    let r = i / p.cols; let j = i % p.cols; let o = r * p.ld + j;
    let q = p.p0 + r % p.t; if (j <= q && (p.win == 0u || j + p.win > q)) { dP[o] = Pm[o] * (dP[o] - D[r]); } else { dP[o] = 0.0; }
}
"#;

/// Gated MLP: SiLU, or with `gelu` = 1 the tanh GELU, written as g * sigmoid(gz(g)).
pub const SWIGLU_FWD: &str = r#"
struct P { n: u32, gelu: u32, b: u32, c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> gt: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> s: array<f32>;
@group(0) @binding(4) var<storage, read_write> sg: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u; if (i >= p.n) { return; }
    var z = gt[i]; if (p.gelu == 1u) { z = clamp(z, -10.0, 10.0); z = 1.5957691 * (z + 0.044715 * z * z * z); }
    let v = 1.0 / (1.0 + exp(-z)); sg[i] = v; s[i] = gt[i] * v * up[i];
}
"#;

pub const SWIGLU_BWD: &str = r#"
struct P { n: u32, gelu: u32, b: u32, c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> ds: array<f32>;
@group(0) @binding(2) var<storage, read> gt: array<f32>;
@group(0) @binding(3) var<storage, read> up: array<f32>;
@group(0) @binding(4) var<storage, read> sg: array<f32>;
@group(0) @binding(5) var<storage, read_write> dg: array<f32>;
@group(0) @binding(6) var<storage, read_write> du: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * 256u; if (i >= p.n) { return; }
    let v = gt[i]; let s = sg[i];
    var k = 1.0; if (p.gelu == 1u) { let z = clamp(v, -10.0, 10.0); k = 1.5957691 * (1.0 + 0.134145 * z * z); }
    dg[i] = ds[i] * up[i] * s * (1.0 + v * (1.0 - s) * k); du[i] = ds[i] * v * s;
}
"#;

/// Cross-entropy per row of a logits chunk; with grad, logits become dlogits (mean over `inv`).
pub const CE: &str = r#"
struct P { rows: u32, v: u32, r0: u32, grad: u32, inv: f32, a: u32, b: u32, c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> L: array<f32>;
@group(0) @binding(2) var<storage, read> tg: array<i32>;
@group(0) @binding(3) var<storage, read_write> loss: array<f32>;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let r = wg.x + wg.y * nw.x; if (r >= p.rows) { return; }
    let o = r * p.v; let t = tg[p.r0 + r];
    var m = -3.0e38;
    for (var j = l.x; j < p.v; j += 256u) { m = max(m, L[o + j]); }
    sh[l.x] = m; workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) { if (l.x < k) { sh[l.x] = max(sh[l.x], sh[l.x + k]); } workgroupBarrier(); }
    let mx = sh[0]; workgroupBarrier();
    var s = 0.0;
    for (var j = l.x; j < p.v; j += 256u) { s += exp(L[o + j] - mx); }
    sh[l.x] = s; workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) { if (l.x < k) { sh[l.x] += sh[l.x + k]; } workgroupBarrier(); }
    let z = sh[0]; let tt = u32(max(t, 0)); let lt = L[o + tt];
    workgroupBarrier();
    if (t < 0) {
        if (l.x == 0u) { loss[p.r0 + r] = 0.0; }
        if (p.grad == 1u) { for (var j = l.x; j < p.v; j += 256u) { L[o + j] = 0.0; } }
        return;
    }
    if (l.x == 0u) { loss[p.r0 + r] = mx + log(z) - lt; }
    if (p.grad == 1u) {
        let f = p.inv / z;
        for (var j = l.x; j < p.v; j += 256u) { var g = exp(L[o + j] - mx) * f; if (j == tt) { g -= p.inv; } L[o + j] = g; }
    }
}
"#;

pub const SUMSQ: &str = r#"
struct P { n: u32, slot: u32, a: u32, b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) l: vec3<u32>) {
    var s = 0.0;
    for (var j = l.x; j < p.n; j += 256u) { s += x[j] * x[j]; }
    sh[l.x] = s; workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) { if (l.x < k) { sh[l.x] += sh[l.x + k]; } workgroupBarrier(); }
    if (l.x == 0u) { o[p.slot] = sh[0]; }
}
"#;

pub const ADAM: &str = r#"
struct P { n: u32, a: u32, b: u32, c: u32, lr: f32, b1: f32, b2: f32, c1: f32, c2: f32, eps: f32, wd: f32, clip: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> w: array<f32>;
@group(0) @binding(2) var<storage, read> g: array<f32>;
@group(0) @binding(3) var<storage, read_write> m: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gi: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = gi.x + gi.y * nw.x * 256u; if (i >= p.n) { return; }
    let gg = g[i] * p.clip;
    m[i] = p.b1 * m[i] + (1.0 - p.b1) * gg; v[i] = p.b2 * v[i] + (1.0 - p.b2) * gg * gg;
    w[i] -= p.lr * (m[i] * p.c1 / (sqrt(v[i] * p.c2) + p.eps) + p.wd * w[i]);
}
"#;
