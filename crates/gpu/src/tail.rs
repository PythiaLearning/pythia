//! The last layers of a model on the graphics card, the first ones on the processor: for a model that is larger than the card,
//! a mixture of experts above all. The matrices keep the bits they have in the file, so nothing is rounded twice, and each word
//! crosses from one to the other once. What the card takes is memory the computer gets back.
//!
//! These kernels are made for answering: one word at a time costs one word, where those of `kernels.rs` take 64 together.
use crate::Gpu;
use pythia_core::{big::{Big, Tail, Talk}, block::Fmt, model::Model, Res};
use std::sync::{Arc, Mutex};

/// How many tokens go through the card in one go.
const MANY: usize = 128;
/// A conversation begins with room for this many tokens, and grows.
const FIRST: usize = 2048;
/// The longest one that is counted when we look at what the card has room for.
pub const PLAN: usize = 16384;
/// The longest one there can be.
const LONGEST: usize = 32768;

/// How the weights of a block are read. `at` is the first word of the block, `h` which 64 of its 256 weights, `s` which 32 of those, `w` which four:
/// `take` gives them as whole numbers, `by` what they are multiplied with, `less` what is then taken off each.
fn reader(f: Fmt, b: &str) -> String {
    let four = "fn low(w: u32, s: u32) -> vec4<f32> { return vec4<f32>((vec4<u32>(w >> (4u * s)) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(15u)); }";
    let halves = "fn lo(w: u32, i: u32) -> f32 { return f32((w >> (8u * i)) & 255u); }";
    // eight scales of six bits and eight minimums of six bits in twelve bytes
    let six = "fn by_(at: u32, h: u32, s: u32) -> f32 { let g = 2u * h + s; var v = B_[at + 1u] & 0x3f3f3f3fu; if (g >= 4u) { v = (B_[at + 3u] & 0x0f0f0f0fu) | ((B_[at + 1u] >> 2u) & 0x30303030u); } return lo(v, g & 3u) * unpack2x16float(B_[at]).x; }
fn less_B(at: u32, h: u32, s: u32) -> f32 { let g = 2u * h + s; var v = B_[at + 2u] & 0x3f3f3f3fu; if (g >= 4u) { v = ((B_[at + 3u] >> 4u) & 0x0f0f0f0fu) | ((B_[at + 2u] >> 2u) & 0x30303030u); } return lo(v, g & 3u) * unpack2x16float(B_[at]).y; }
fn by_B(at: u32, h: u32, s: u32, w: u32) -> f32 { return by_(at, h, s); }";
    let none = "fn less_B(at: u32, h: u32, s: u32) -> f32 { return 0.0; }";
    let body = match f {
        Fmt::Q4K => format!("{six}\nfn take_B(at: u32, h: u32, s: u32, w: u32) -> vec4<f32> {{ return low(B_[at + 4u + 8u * h + w], s); }}"),
        Fmt::Q5K => format!("{six}\nfn take_B(at: u32, h: u32, s: u32, w: u32) -> vec4<f32> {{ let t = (vec4<u32>(B_[at + 4u + w] >> (2u * h + s)) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(1u); return low(B_[at + 12u + 8u * h + w], s) + 16.0 * vec4<f32>(t); }}"),
        // in words here: 128 bytes of four bits, 64 of two, sixteen scales, and what they are all multiplied with
        Fmt::Q6K => format!("{none}\nfn take_B(at: u32, h: u32, s: u32, w: u32) -> vec4<f32> {{ let l = low(B_[at + 16u * (h >> 1u) + 8u * s + w], h & 1u); let t = (vec4<u32>(B_[at + 32u + 8u * (h >> 1u) + w] >> (2u * (2u * (h & 1u) + s))) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(3u); return l + 16.0 * vec4<f32>(t) - 32.0; }}
fn by_B(at: u32, h: u32, s: u32, w: u32) -> f32 {{ let k = 4u * h + 2u * s + (w >> 2u); return f32(i32(B_[at + 48u + (k >> 2u)] << (24u - 8u * (k & 3u))) >> 24u) * unpack2x16float(B_[at + 52u]).x; }}"),
        Fmt::Q7 => format!("{none}\nfn take_B(at: u32, h: u32, s: u32, w: u32) -> vec4<f32> {{ let v = B_[at + 16u * h + 8u * s + w]; return vec4<f32>((vec4<u32>(v) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u)) - 64.0; }}
fn by_B(at: u32, h: u32, s: u32, w: u32) -> f32 {{ let k = 4u * h + 2u * s + (w >> 2u); return lo(B_[at + 64u + (k >> 2u)], k & 3u) * bitcast<f32>(B_[at + 68u]); }}"),
        Fmt::Q4 => format!("{none}\nfn take_B(at: u32, h: u32, s: u32, w: u32) -> vec4<f32> {{ return low(B_[at + 5u + 8u * h + w], s) - 8.0; }}
fn by_B(at: u32, h: u32, s: u32, w: u32) -> f32 {{ return f32(i32(B_[at + h] << (16u - 16u * s)) >> 16u) * bitcast<f32>(B_[at + 4u]); }}"),
    };
    format!("const WORDS_{b}: u32 = {}u;\n{}", words(f), body.replace("by_(", &format!("by6{b}(")).replace("_B", &format!("_{b}")).replace("B_", b)) + if b == "A" { "\n" } else { "" } + &if b == "B" { format!("\n{four}\n{halves}") } else { String::new() }
}
/// 32-bit words to a block of 256 weights.
fn words(f: Fmt) -> usize { f.bytes().div_ceil(4) }
/// The bytes of a matrix as words. Those of Q6_K do not end on a word: two are left empty after each block.
fn as_words(f: Fmt, b: &[u8]) -> Vec<u32> {
    let mut o = vec![0u32; b.len() / f.bytes() * words(f)]; for (b, o) in b.chunks_exact(f.bytes()).zip(o.chunks_exact_mut(words(f))) { bytemuck::cast_slice_mut::<u32, u8>(o)[..b.len()].copy_from_slice(b) } o
}

const NOW: &str = "struct Now { n: u32, p0: u32, tot: u32, cap: u32, skip: u32, a: u32, b: u32, c: u32 }\n@group(0) @binding(0) var<uniform> now: Now;\n";

/// y = x W for `n` tokens, a few rows and a few tokens to a group. The columns are shared out among the workers, who then add up what they found.
fn mat(f: Fmt, rows: usize, nb: usize, dy: usize, add: bool, many: bool, tail: bool) -> String {
    let (r, t) = if many { (2, 16) } else { (8, 1) }; let k = r * t;
    format!("{NOW}@group(0) @binding(1) var<storage, read> B: array<u32>;\n@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;\n@group(0) @binding(3) var<storage, read_write> y: array<f32>;\n{read}
const R: u32 = {r}u; const T: u32 = {t}u; const ROWS: u32 = {rows}u; const NB: u32 = {nb}u; const DY: u32 = {dy}u;
var<workgroup> all: array<array<f32, {k}>, 32>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {{
    let r0 = g.x * R; let t0 = g.y * T; let n = min(T, now.n - {skip} - t0); var s: array<f32, {k}>; for (var i = 0u; i < {k}u; i++) {{ s[i] = 0.0; }}
    for (var c = l.x; c < NB * 4u; c += 32u) {{ let h = c & 3u; let base = c * 16u;
        for (var r = 0u; r < R; r++) {{ if (r0 + r >= ROWS) {{ break; }} let at = ((r0 + r) * NB + (c >> 2u)) * WORDS_B;
            for (var k = 0u; k < 2u; k++) {{ let less = less_B(at, h, k); let by = vec2<f32>(by_B(at, h, k, 0u), by_B(at, h, k, 4u));
                for (var w = 0u; w < 8u; w++) {{ let q = take_B(at, h, k, w) * by[w >> 2u] - less;
                    for (var t = 0u; t < n; t++) {{ s[r * T + t] += dot(q, x[(t0 + t) * NB * 64u + base + 8u * k + w]); }} }} }} }} }}
    all[l.x] = s; workgroupBarrier();
    for (var i = l.x; i < {k}u; i += 32u) {{ var v = 0.0; for (var j = 0u; j < 32u; j++) {{ v += all[j][i]; }} let r = r0 + i / T; let t = i % T;
        if (r < ROWS && t < n) {{ let o = (t0 + t) * DY + r; {put} }} }}
}}", read = reader(f, "B"), skip = if tail { "now.skip" } else { "0u" }, put = if add { "y[o] = y[o] + v;" } else { "y[o] = v;" })
}
/// Each token over its length, times the weights of the norm. `tail`: only the tokens that are asked about.
fn norm(d: usize, eps: f32, tail: bool) -> String {
    format!("{NOW}@group(0) @binding(1) var<storage, read> w: array<f32>;\n@group(0) @binding(2) var<storage, read> x: array<f32>;\n@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> sh: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {{
    let o = (g.y + {skip}) * {d}u; var s = 0.0; for (var j = l.x; j < {d}u; j += 64u) {{ s += x[o + j] * x[o + j]; }} sh[l.x] = s; workgroupBarrier();
    var a = 0.0; for (var i = 0u; i < 64u; i++) {{ a += sh[i]; }} let by = inverseSqrt(a / {d}.0 + {eps:e});
    for (var j = l.x; j < {d}u; j += 64u) {{ y[g.y * {d}u + j] = x[o + j] * by * w[j]; }}
}}", skip = if tail { "now.skip" } else { "0u" })
}
/// Queries or keys: each head over its length when the model does that, then turned by its place. Keys go straight to the memory of the conversation, in 16 bits.
fn turn(heads: usize, hd: usize, eps: f32, normed: bool, keep: bool) -> String {
    let h2 = hd / 2;
    format!("{NOW}@group(0) @binding(1) var<storage, read> cs: array<f32>;\n@group(0) @binding(2) var<storage, read> sn: array<f32>;\n@group(0) @binding(3) var<storage, read_write> x: array<f32>;\n{w}{k}
var<workgroup> v: array<f32, {hd}>; var<workgroup> sh: array<f32, 64>; var<workgroup> o: array<f32, {hd}>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {{
    let base = (g.y * {heads}u + g.x) * {hd}u; var s = 0.0; for (var j = l.x; j < {hd}u; j += 64u) {{ let a = x[base + j]; v[j] = a; s += a * a; }} sh[l.x] = s; workgroupBarrier();
    {scale}let at = (now.p0 + g.y) * {h2}u;
    for (var j = l.x; j < {h2}u; j += 64u) {{ let a = v[j]{by0}; let b = v[j + {h2}u]{by1}; let c = cs[at + j]; let t = sn[at + j]; o[j] = a * c - b * t; o[j + {h2}u] = b * c + a * t; }} workgroupBarrier();
    {out}
}}", w = if normed { format!("@group(0) @binding(4) var<storage, read> w: array<f32>;\n") } else { String::new() }, k = if keep { format!("@group(0) @binding({}) var<storage, read_write> kept: array<u32>;\n", 4 + normed as usize) } else { String::new() },
        scale = if normed { format!("var a0 = 0.0; for (var i = 0u; i < 64u; i++) {{ a0 += sh[i]; }} let by = inverseSqrt(a0 / {hd}.0 + {eps:e}); ") } else { String::new() }, by0 = if normed { " * by * w[j]" } else { "" }, by1 = if normed { format!(" * by * w[j + {h2}u]") } else { String::new() },
        out = if keep { format!("for (var j = l.x; j < {h2}u; j += 64u) {{ kept[((now.p0 + g.y) * {heads}u + g.x) * {h2}u + j] = pack2x16float(vec2<f32>(o[2u * j], o[2u * j + 1u])); }}") } else { format!("for (var j = l.x; j < {hd}u; j += 64u) {{ x[base + j] = o[j]; }}") })
}
/// Values, to the memory of the conversation.
fn keep(kd: usize) -> String {
    format!("{NOW}@group(0) @binding(1) var<storage, read> v: array<vec2<f32>>;\n@group(0) @binding(2) var<storage, read_write> kept: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {{ let j = g.x * 64u + l.x; if (j < {h}u) {{ kept[(now.p0 + g.y) * {h}u + j] = pack2x16float(v[g.y * {h}u + j]); }} }}", h = kd / 2)
}
/// How much each head of each token looks at every token so far.
fn look(heads: usize, kv: usize, hd: usize, scale: f32) -> String {
    format!("{NOW}@group(0) @binding(1) var<storage, read> q: array<vec2<f32>>;\n@group(0) @binding(2) var<storage, read> k: array<u32>;\n@group(0) @binding(3) var<storage, read_write> p: array<f32>;
var<workgroup> sh: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {{
    let o = (g.y * {heads}u + g.x) * now.cap; let a = (g.y * {heads}u + g.x) * {h2}u; let b = (g.x / {rep}u) * {h2}u; let see = now.p0 + g.y + 1u; var top = -3.0e38;
    for (var j = l.x; j < see; j += 64u) {{ var s = 0.0; let c = j * {kd2}u + b; for (var i = 0u; i < {h2}u; i++) {{ s += dot(q[a + i], unpack2x16float(k[c + i])); }} s *= {scale:e}; p[o + j] = s; top = max(top, s); }}
    sh[l.x] = top; workgroupBarrier(); for (var i = 0u; i < 64u; i++) {{ top = max(top, sh[i]); }} workgroupBarrier();
    var z = 0.0; for (var j = l.x; j < see; j += 64u) {{ let e = exp(p[o + j] - top); p[o + j] = e; z += e; }} sh[l.x] = z; workgroupBarrier();
    var a1 = 0.0; for (var i = 0u; i < 64u; i++) {{ a1 += sh[i]; }} let by = 1.0 / a1; for (var j = l.x; j < see; j += 64u) {{ p[o + j] *= by; }}
}}", h2 = hd / 2, rep = heads / kv, kd2 = kv * hd / 2)
}
/// And what it takes from them.
fn gather(heads: usize, kv: usize, hd: usize) -> String {
    format!("{NOW}@group(0) @binding(1) var<storage, read> p: array<f32>;\n@group(0) @binding(2) var<storage, read> v: array<u32>;\n@group(0) @binding(3) var<storage, read_write> o: array<vec2<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {{
    let a = (g.y * {heads}u + g.x) * now.cap; let b = (g.x / {rep}u) * {h2}u; let see = now.p0 + g.y + 1u;
    for (var i = l.x; i < {h2}u; i += 64u) {{ var s = vec2<f32>(0.0); for (var j = 0u; j < see; j++) {{ s += p[a + j] * unpack2x16float(v[j * {kd2}u + b + i]); }} o[(g.y * {heads}u + g.x) * {h2}u + i] = s; }}
}}", h2 = hd / 2, rep = heads / kv, kd2 = kv * hd / 2)
}
/// g = g sigmoid(g) u, for a model without experts.
fn gate(f: usize) -> String {
    format!("{NOW}@group(0) @binding(1) var<storage, read> u: array<vec4<f32>>;\n@group(0) @binding(2) var<storage, read_write> a: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {{ let j = g.x * 64u + l.x; if (j < {f4}u) {{ let i = g.y * {f4}u + j; let v = a[i]; a[i] = v / (1.0 + exp(-v)) * u[i]; }} }}", f4 = f / 4)
}
/// Which experts a token goes through, and the share of each.
fn route(d: usize, many: usize, used: usize, whole: bool) -> String {
    format!("{NOW}@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;\n@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;\n@group(0) @binding(3) var<storage, read_write> to: array<vec2<u32>>;
var<workgroup> s: array<f32, {many}>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {{
    for (var e = l.x; e < {many}u; e += 64u) {{ var v = 0.0; for (var j = 0u; j < {d4}u; j++) {{ v += dot(w[e * {d4}u + j], x[g.y * {d4}u + j]); }} s[e] = v; }} workgroupBarrier();
    if (l.x != 0u) {{ return; }} var top = -3.0e38; for (var e = 0u; e < {many}u; e++) {{ top = max(top, s[e]); }}
    var z = 0.0; {all}var who: array<u32, {used}>; var part: array<f32, {used}>;
    for (var k = 0u; k < {used}u; k++) {{ var b = 0u; var m = -3.1e38; for (var e = 0u; e < {many}u; e++) {{ if (s[e] > m) {{ m = s[e]; b = e; }} }} who[k] = b; part[k] = exp(m - top); s[b] = -3.2e38; {some}}}
    for (var k = 0u; k < {used}u; k++) {{ to[g.y * {used}u + k] = vec2<u32>(who[k], bitcast<u32>(part[k] / z)); }}
}}", d4 = d / 4, all = if whole { String::new() } else { format!("for (var e = 0u; e < {many}u; e++) {{ z += exp(s[e] - top); }} ") }, some = if whole { "z += part[k]; " } else { "" })
}
/// The first two matrices of the experts each token goes to: h = silu(x G) (x U).
fn into(fg: Fmt, fu: Fmt, f: usize, nb: usize, used: usize) -> String {
    format!("{NOW}@group(0) @binding(1) var<storage, read> A: array<u32>;\n@group(0) @binding(2) var<storage, read> B: array<u32>;\n@group(0) @binding(3) var<storage, read> to: array<vec2<u32>>;\n@group(0) @binding(4) var<storage, read> x: array<vec4<f32>>;\n@group(0) @binding(5) var<storage, read_write> y: array<f32>;\n{ra}{rb}
const R: u32 = 8u; const NB: u32 = {nb}u;
var<workgroup> all: array<array<vec2<f32>, 8>, 32>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {{
    let r0 = g.x * R; let e = to[g.y].x * {f}u; let base = (g.y / {used}u) * NB * 64u; var s: array<vec2<f32>, 8>; for (var i = 0u; i < R; i++) {{ s[i] = vec2<f32>(0.0); }}
    for (var c = l.x; c < NB * 4u; c += 32u) {{ let h = c & 3u;
        for (var r = 0u; r < R; r++) {{ if (r0 + r >= {f}u) {{ break; }} let block = (e + r0 + r) * NB + (c >> 2u); let a = block * WORDS_A; let b = block * WORDS_B;
            for (var k = 0u; k < 2u; k++) {{ let la = less_A(a, h, k); let lb = less_B(b, h, k); let ya = vec2<f32>(by_A(a, h, k, 0u), by_A(a, h, k, 4u)); let yb = vec2<f32>(by_B(b, h, k, 0u), by_B(b, h, k, 4u));
                for (var w = 0u; w < 8u; w++) {{ let v = x[base + c * 16u + 8u * k + w]; s[r] += vec2<f32>(dot(take_A(a, h, k, w) * ya[w >> 2u] - la, v), dot(take_B(b, h, k, w) * yb[w >> 2u] - lb, v)); }} }} }} }}
    all[l.x] = s; workgroupBarrier();
    if (l.x < R && r0 + l.x < {f}u) {{ var v = vec2<f32>(0.0); for (var j = 0u; j < 32u; j++) {{ v += all[j][l.x]; }} y[g.y * {f}u + r0 + l.x] = v.x / (1.0 + exp(-v.x)) * v.y; }}
}}", ra = reader(fg, "A"), rb = reader(fu, "B"))
}
/// The last one: x += the sum of the experts, each by its share.
fn out(fd: Fmt, d: usize, f: usize, nb: usize, used: usize) -> String {
    format!("{NOW}@group(0) @binding(1) var<storage, read> B: array<u32>;\n@group(0) @binding(2) var<storage, read> to: array<vec2<u32>>;\n@group(0) @binding(3) var<storage, read> h_: array<vec4<f32>>;\n@group(0) @binding(4) var<storage, read_write> x: array<f32>;\n{rb}
const R: u32 = 8u; const NB: u32 = {nb}u;
var<workgroup> all: array<array<f32, 8>, 32>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {{
    let r0 = g.x * R; var s: array<f32, 8>; for (var i = 0u; i < R; i++) {{ s[i] = 0.0; }}
    for (var i = l.x; i < {used}u * NB * 4u; i += 32u) {{ let c = i % (NB * 4u); let k0 = g.y * {used}u + i / (NB * 4u); let t = to[k0]; let share = bitcast<f32>(t.y); let h = c & 3u; let base = k0 * {f4}u + c * 16u;
        for (var r = 0u; r < R; r++) {{ if (r0 + r >= {d}u) {{ break; }} let at = ((t.x * {d}u + r0 + r) * NB + (c >> 2u)) * WORDS_B; var v = 0.0;
            for (var k = 0u; k < 2u; k++) {{ let less = less_B(at, h, k); let by = vec2<f32>(by_B(at, h, k, 0u), by_B(at, h, k, 4u)); for (var w = 0u; w < 8u; w++) {{ v += dot(take_B(at, h, k, w) * by[w >> 2u] - less, h_[base + 8u * k + w]); }} }} s[r] += share * v; }} }}
    all[l.x] = s; workgroupBarrier();
    if (l.x < R && r0 + l.x < {d}u) {{ var v = 0.0; for (var j = 0u; j < 32u; j++) {{ v += all[j][l.x]; }} let o = g.y * {d}u + r0 + l.x; x[o] = x[o] + v; }}
}}", rb = reader(fd, "B"), f4 = f / 4)
}

/// How many groups a step takes, from the number of tokens.
#[derive(Clone, Copy)]
enum Size { /** this many for each token */ Each(u32), /** for each token, and for each expert it goes to */ Used(u32), /** a few tokens together */ Some(u32), /** one, for the tokens asked about */ Ends, /** and this many for a few of them */ EndsSome(u32) }
struct Step { one: Arc<wgpu::ComputePipeline>, /** the same for many tokens at once */ many: Option<Arc<wgpu::ComputePipeline>>, bind: wgpu::BindGroup, many_bind: Option<wgpu::BindGroup>, size: Size }
struct Shared { x: wgpu::Buffer, now: wgpu::Buffer, y: wgpu::Buffer, q: wgpu::Buffer, k: wgpu::Buffer, v: wgpu::Buffer, o: wgpu::Buffer, s: wgpu::Buffer, u: wgpu::Buffer, to: wgpu::Buffer, z: wgpu::Buffer, lg: wgpu::Buffer, cos: wgpu::Buffer, sin: wgpu::Buffer }
struct One { n1: wgpu::Buffer, n2: wgpu::Buffer, qn: Option<wgpu::Buffer>, kn: Option<wgpu::Buffer>, m: [(Fmt, wgpu::Buffer); 7], gate: Option<wgpu::Buffer> }
struct Shape { d: usize, qd: usize, kd: usize, hd: usize, h: usize, kv: usize, f: usize, used: usize, experts: usize, whole: bool, vocab: usize, eps: f32, scale: f32 }

/// The last layers of one model, on the card.
pub struct Card { g: Gpu, from: usize, layers: Vec<One>, norm: wgpu::Buffer, head: (Fmt, wgpu::Buffer), s: Shape, sh: Shared, pipes: Mutex<std::collections::HashMap<String, Arc<wgpu::ComputePipeline>>>, longest: usize, turn: Mutex<()>, /** bytes of weights */ pub bytes: u64 }
/// The same, as something that can be lent to a model.
#[derive(Clone)]
pub struct Shelf(pub Arc<Card>);
struct Mind { c: Arc<Card>, cap: usize, piece: usize, kv: Vec<(wgpu::Buffer, wgpu::Buffer)>, steps: Vec<Step>, staging: wgpu::Buffer }

/// Can this model be shared with a card? It needs its matrices in the file in a few bits, and layers that are all of the usual kind.
pub fn can(m: &Model) -> bool { let c = &m.cfg; c.net.is_none() && c.gemma.is_none() && (0..c.layers).all(|l| c.window(l) == 0) && m.lora_r == 0 && c.head_dim % 4 == 0 && c.head_dim <= 256 && m.layers.iter().all(|l| l.shared.is_none() && [&l.q, &l.k, &l.v, &l.o, &l.g, &l.u, &l.d].iter().all(|l| l.b.is_none())) }

/// Get a model ready to answer from the processor, with the help of the card when there is one and it is `allowed`. Whatever goes wrong there, the processor does it all.
pub fn ready(m: &mut Model, allowed: bool) -> Res<()> {
    if m.is_lent() { return if allowed { Ok(()) } else { m.take_back() } } if m.is_quick() || !allowed || !can(m) || m.n_params() < 50_000_000 && std::env::var_os("PYTHIA_CARD").is_none() { return m.quicken() }
    let Some(mut room) = crate::pc::card_room() else { return m.quicken() };
    // when the card has less than it says, once more with fewer layers
    for _ in 0..2 {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Card::new(m, room).and_then(|c| match c { Some(c) => { let c = Shelf(Arc::new(c)); c.start().go(&vec![0.0; m.cfg.dim], 1, 0, 1)?; Ok(Some(c)) } None => Ok(None) }))) { Ok(Ok(Some(c))) => { if m.lend(Arc::new(c)).is_ok() { return Ok(()) } break } Ok(Ok(None)) => break, _ => room = room / 10 * 7 }
    }
    m.quicken()
}

impl Card {
    /// As many of the last layers as fit in `room` bytes of the card. `None` when not even one does, or when this model is not one that can be shared.
    pub fn new(m: &mut Model, room: u64) -> Res<Option<Card>> {
        if !can(m) { return Ok(None) } let (c, nl) = (m.cfg.clone(), m.cfg.layers); let Some(all) = Big::some_of(m, 0, nl, false)? else { return Ok(None) };
        let size = |i: usize| all.raw(i).map_or(0, |(f, r, c, _)| (r * c / 256 * words(f) * 4) as u64); let hw = m.head.unwrap_or(m.embed);
        let g = Gpu::bare()?; let kept = (PLAN * c.kdim() * 4) as u64; let each = |l: usize| { let l = &m.layers[l]; [&l.q, &l.k, &l.v, &l.o, &l.g, &l.u, &l.d].iter().map(|l| size(l.w)).collect::<Vec<_>>() };
        // what the work itself takes: attention shares, the answers, the tables of places
        let mut left = room.saturating_sub(size(hw) + (200 << 20)); let mut from = nl; if size(hw) > g.max_binding { return Ok(None) }
        while from > 0 { let s = each(from - 1); let t: u64 = s.iter().sum::<u64>() + kept; if t > left || s.iter().any(|b| *b > g.max_binding) { break } left -= t; from -= 1 }
        if from == nl { return Ok(None) }
        Card::with(m, &all, g, from).map(Some)
    }
    /// The layers from `from` on.
    pub fn from_layer(m: &mut Model, from: usize) -> Res<Card> { if !can(m) { return Err("this model cannot be shared with a card".into()) } let all = Big::some_of(m, from, m.cfg.layers, false)?.ok_or("this model is not used in place")?; Card::with(m, &all, Gpu::bare()?, from) }
    fn with(m: &mut Model, all: &Big, g: Gpu, from: usize) -> Res<Card> {
        let c = &m.cfg.clone(); let longest = LONGEST.min(c.max_pos).max(64); let e = c.moe.as_ref(); let mut bytes = 0u64;
        if let Some(e) = e { if (from..c.layers).any(|l| c.experts(l).is_none()) { return Err("layers with experts and without them".into()) } if e.ffn % 256 != 0 { return Err("experts of an unusual size".into()) } }
        let mut put = |i: usize| -> Res<(Fmt, wgpu::Buffer)> { let (f, _, _, b) = all.raw(i).ok_or("a matrix is not there")?; let w = as_words(f, b); bytes += 4 * w.len() as u64; let u = g.upload(&w); g.queue.submit([]); let _ = g.device.poll(wgpu::PollType::wait_indefinitely()); Ok((f, u)) };
        let full = g.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory); let mut layers = vec![]; for l in &m.layers[from..] { layers.push(One { m: [put(l.q.w)?, put(l.k.w)?, put(l.v.w)?, put(l.o.w)?, put(l.g.w)?, put(l.u.w)?, put(l.d.w)?], n1: g.upload_f32(&m.p[l.n1]), n2: g.upload_f32(&m.p[l.n2]), qn: l.qn.map(|i| g.upload_f32(&m.p[i])), kn: l.kn.map(|i| g.upload_f32(&m.p[i])), gate: l.moe.map(|i| g.upload_f32(&m.p[i])) }) }
        let head = put(m.head.unwrap_or(m.embed))?; let norm = g.upload_f32(&m.p[m.norm]); let (cos, sin) = m.rope_tables(longest);
        let s = Shape { d: c.dim, qd: c.qdim(), kd: c.kdim(), hd: c.head_dim, h: c.heads, kv: c.kv_heads, f: e.map_or(c.ffn, |e| e.ffn), used: e.map_or(1, |e| e.used), experts: e.map_or(0, |e| e.experts), whole: e.is_some_and(|e| e.norm), vocab: c.vocab, eps: c.eps, scale: c.attn_scale() };
        if s.d % 256 != 0 || s.qd % 256 != 0 || s.f % 256 != 0 { return Err("a model of an unusual size".into()) }
        let now = g.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 32, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let sh = Shared { x: g.buf(MANY * s.d), now, y: g.buf(MANY * s.d), q: g.buf(MANY * s.qd), k: g.buf(MANY * s.kd), v: g.buf(MANY * s.kd), o: g.buf(MANY * s.qd), s: g.buf(MANY * s.used * s.f), u: g.buf(if e.is_some() { 1 } else { MANY * s.f }), to: g.buf(MANY * s.used * 2), z: g.buf(ENDS * s.d), lg: g.buf(ENDS * s.vocab), cos: g.upload_f32(&cos), sin: g.upload_f32(&sin) };
        if pollster::block_on(full.pop()).is_some() { return Err("the graphics card is full".into()) }
        Ok(Card { g, from, layers, norm, head, s, sh, pipes: Default::default(), longest, turn: Mutex::new(()), bytes })
    }
    pub fn layers(&self) -> usize { self.layers.len() }
    pub fn name(&self) -> &str { &self.g.name }
    fn pipe(&self, name: String, src: impl FnOnce() -> String) -> Arc<wgpu::ComputePipeline> {
        self.pipes.lock().unwrap().entry(name.clone()).or_insert_with(|| { let m = self.g.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(&name), source: wgpu::ShaderSource::Wgsl(src().replace("@builtin(local_invocation_id) l: vec3<u32>) {", "@builtin(local_invocation_id) l: vec3<u32>) { _ = now.n;").into()) /* one layout for all: each of them has `now` */ });
            #[cfg(debug_assertions)] for m in pollster::block_on(m.get_compilation_info()).messages { eprintln!("{name}: {} {:?}", m.message, m.location) }
            Arc::new(self.g.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(&name), layout: None, module: &m, entry_point: Some("main"), compilation_options: Default::default(), cache: None })) }).clone()
    }
    fn bind(&self, p: &wgpu::ComputePipeline, b: &[&wgpu::Buffer]) -> wgpu::BindGroup {
        let e: Vec<_> = std::iter::once(&self.sh.now).chain(b.iter().copied()).enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        self.g.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &p.get_bind_group_layout(0), entries: &e })
    }
    /// Everything a word goes through, for a conversation whose memory is `kv` and that looks at `p`.
    fn steps(&self, kv: &[(wgpu::Buffer, wgpu::Buffer)], p: &wgpu::Buffer) -> Vec<Step> {
        let (s, h) = (&self.s, &self.sh); let mut o = vec![]; let d = s.d;
        let plain = |o: &mut Vec<Step>, name: String, src: &dyn Fn() -> String, b: &[&wgpu::Buffer], size: Size| { let one = self.pipe(name, src); let bind = self.bind(&one, b); o.push(Step { one, many: None, bind, many_bind: None, size }) };
        let mul = |o: &mut Vec<Step>, m: &(Fmt, wgpu::Buffer), rows: usize, cols: usize, x: &wgpu::Buffer, y: &wgpu::Buffer, add: bool, tail: bool| {
            let nb = cols / 256; let name = |many: bool| format!("mat {:?} {rows} {nb} {add} {many} {tail}", m.0); let one = self.pipe(name(false), || mat(m.0, rows, nb, rows, add, false, tail)); let many = self.pipe(name(true), || mat(m.0, rows, nb, rows, add, true, tail));
            let b = [&m.1, x, y]; let (bind, mb) = (self.bind(&one, &b), self.bind(&many, &b)); o.push(Step { one, bind, many: Some(many), many_bind: Some(mb), size: if tail { Size::EndsSome(rows as u32) } else { Size::Some(rows as u32) } })
        };
        for (l, (kk, kv)) in self.layers.iter().zip(kv) {
            plain(&mut o, "norm".into(), &|| norm(d, s.eps, false), &[&l.n1, &h.x, &h.y], Size::Each(1));
            mul(&mut o, &l.m[0], s.qd, d, &h.y, &h.q, false, false); mul(&mut o, &l.m[1], s.kd, d, &h.y, &h.k, false, false); mul(&mut o, &l.m[2], s.kd, d, &h.y, &h.v, false, false);
            for (what, n, heads, x, to) in [("q", &l.qn, s.h, &h.q, None), ("k", &l.kn, s.kv, &h.k, Some(kk))] { let mut b = vec![&h.cos, &h.sin, x]; b.extend(n.as_ref()); b.extend(to); plain(&mut o, format!("turn {what}"), &|| turn(heads, s.hd, s.eps, n.is_some(), to.is_some()), &b, Size::Each(heads as u32)) }
            plain(&mut o, "keep".into(), &|| keep(s.kd), &[&h.v, kv], Size::Each((s.kd / 2).div_ceil(64) as u32));
            plain(&mut o, "look".into(), &|| look(s.h, s.kv, s.hd, s.scale), &[&h.q, kk, p], Size::Each(s.h as u32)); plain(&mut o, "gather".into(), &|| gather(s.h, s.kv, s.hd), &[p, kv, &h.o], Size::Each(s.h as u32));
            mul(&mut o, &l.m[3], d, s.qd, &h.o, &h.x, true, false); plain(&mut o, "norm".into(), &|| norm(d, s.eps, false), &[&l.n2, &h.x, &h.y], Size::Each(1));
            match &l.gate {
                Some(w) => { plain(&mut o, "route".into(), &|| route(d, s.experts, s.used, s.whole), &[w, &h.y, &h.to], Size::Each(1));
                    plain(&mut o, format!("into {:?} {:?}", l.m[4].0, l.m[5].0), &|| into(l.m[4].0, l.m[5].0, s.f, d / 256, s.used), &[&l.m[4].1, &l.m[5].1, &h.to, &h.y, &h.s], Size::Used(s.f.div_ceil(8) as u32));
                    plain(&mut o, format!("out {:?}", l.m[6].0), &|| out(l.m[6].0, d, s.f, s.f / 256, s.used), &[&l.m[6].1, &h.to, &h.s, &h.x], Size::Each(d.div_ceil(8) as u32)) }
                None => { mul(&mut o, &l.m[4], s.f, d, &h.y, &h.s, false, false); mul(&mut o, &l.m[5], s.f, d, &h.y, &h.u, false, false); plain(&mut o, "gate".into(), &|| gate(s.f), &[&h.u, &h.s], Size::Each((s.f / 4).div_ceil(64) as u32)); mul(&mut o, &l.m[6], d, s.f, &h.s, &h.x, true, false) }
            }
        }
        plain(&mut o, "last norm".into(), &|| norm(d, s.eps, true), &[&self.norm, &h.x, &h.z], Size::Ends); mul(&mut o, &self.head, s.vocab, d, &h.z, &h.lg, false, true); o
    }
}
/// How many answers are asked for in one go, at most.
const ENDS: usize = 32;

impl Tail for Shelf { fn from(&self) -> usize { self.0.from } fn name(&self) -> String { self.0.g.name.clone() } fn most(&self) -> usize { self.0.longest } fn start(&self) -> Box<dyn Talk> { Box::new(Mind { c: self.0.clone(), cap: 0, piece: 0, kv: vec![], steps: vec![], staging: self.0.g.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (ENDS * self.0.s.vocab * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }) }) } }

impl Mind {
    /// Room for `n` tokens; what was said is kept.
    fn grow(&mut self, n: usize, have: usize) -> Res<()> {
        if n <= self.cap { return Ok(()) } let c = &self.c; if n > c.longest { return Err(format!("This conversation is longer than the {} tokens the graphics card keeps. Start a new one", c.longest)) }
        let cap = n.next_power_of_two().max(FIRST).min(c.longest); let half = c.s.kd / 2; let kv: Vec<_> = c.layers.iter().map(|_| (c.g.buf(cap * half), c.g.buf(cap * half))).collect();
        if have > 0 && !self.kv.is_empty() { let mut e = c.g.device.create_command_encoder(&Default::default()); for (a, b) in self.kv.iter().zip(&kv) { e.copy_buffer_to_buffer(&a.0, 0, &b.0, 0, (have * half * 4) as u64); e.copy_buffer_to_buffer(&a.1, 0, &b.1, 0, (have * half * 4) as u64) } c.g.queue.submit([e.finish()]); }
        self.piece = ((1usize << 24) / (c.s.h * cap)).clamp(1, MANY); let p = c.g.buf(self.piece * c.s.h * cap); self.steps = c.steps(&kv, &p); self.kv = kv; self.cap = cap; Ok(())
    }
}
impl Talk for Mind {
    fn go(&mut self, x: &[f32], n: usize, p0: usize, last: usize) -> Res<Vec<f32>> {
        self.grow(p0 + n, p0)?; let c = self.c.clone(); let _one = c.turn.lock().unwrap_or_else(|e| e.into_inner()); let (s, h, last) = (&c.s, &c.sh, last.clamp(1, n)); let mut lg = Vec::with_capacity(last * s.vocab); let mut a = 0;
        while a < n {
            // a piece holds no more answers than there is room for
            let mut k = self.piece.min(n - a); let first = n - last; if a + k > first { k = if a < first { first - a } else { k.min(ENDS) } } let ends = if a + k > first { k } else if a + k == n { 1 } else { 0 };
            c.g.queue.write_buffer(&h.x, 0, bytemuck::cast_slice(&x[a * s.d..(a + k) * s.d])); c.g.queue.write_buffer(&h.now, 0, bytemuck::cast_slice(&[k as u32, (p0 + a) as u32, (p0 + a + k) as u32, self.cap as u32, (k - ends.min(k)) as u32, 0, 0, 0]));
            let mut e = c.g.device.create_command_encoder(&Default::default()); { let mut pass = e.begin_compute_pass(&Default::default()); let k = k as u32; let ends = ends as u32;
                for s in &self.steps { let (gx, gy, many) = match s.size { Size::Each(g) => (g, k, false), Size::Used(g) => (g, k * c.s.used as u32, false), Size::Some(r) => if k > 2 { (r.div_ceil(2), k.div_ceil(16), true) } else { (r.div_ceil(8), k, false) }, Size::Ends => (1, ends, false), Size::EndsSome(r) => if ends > 2 { (r.div_ceil(2), ends.div_ceil(16), true) } else { (r.div_ceil(8), ends, false) } };
                    if gx * gy == 0 { continue } if many { pass.set_pipeline(s.many.as_ref().unwrap()); pass.set_bind_group(0, s.many_bind.as_ref().unwrap(), &[]) } else { pass.set_pipeline(&s.one); pass.set_bind_group(0, &s.bind, &[]) } pass.dispatch_workgroups(gx, gy, 1) } }
            let len = (ends * s.vocab * 4) as u64; if ends > 0 { e.copy_buffer_to_buffer(&h.lg, 0, &self.staging, 0, len) } c.g.queue.submit([e.finish()]);
            if ends > 0 { let v = self.staging.slice(..len); v.map_async(wgpu::MapMode::Read, |_| {}); c.g.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("The graphics card stopped answering: {e}"))?; { let b = v.get_mapped_range().map_err(|e| format!("The graphics card stopped answering: {e:?}"))?; lg.extend_from_slice(bytemuck::cast_slice::<u8, f32>(&b)) } self.staging.unmap() }
            a += k
        }
        Ok(lg)
    }
}
