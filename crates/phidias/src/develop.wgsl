// post.rs on a graphics card: clean the grain, let bright things shine, fit the light into a screen.
struct Dev { w: u32, h: u32, n: f32, clean: f32, exposure: f32, bloom: f32, far: f32, level: u32, sw: u32, sh: u32, sat: u32, dw: u32, dh: u32, dat: u32, x0: u32, x1: u32 }
@group(0) @binding(0) var<uniform> D: Dev;
@group(0) @binding(1) var<storage, read> film: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> A: array<vec4f>; // light of the first half without its colour, how unsure
@group(0) @binding(3) var<storage, read_write> B: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> C: array<vec4f>; // the clean picture
@group(0) @binding(5) var<storage, read_write> M: array<vec4f>; // smaller and smaller pictures of what shines
fn top(c: vec3f) -> f32 { return max(c.x, max(c.y, c.z)); }
fn alb(i: u32) -> vec3f { return film[i * 4u + 2u].xyz / D.n; }
@compute @workgroup_size(8, 8)
fn prep(@builtin(global_invocation_id) g: vec3u) { if (g.x >= D.w || g.y >= D.h) { return; } let i = g.y * D.w + g.x; let k = 2.0 / D.n; let al = max(alb(i), vec3f(0.03)); let a = log(1.0 + max(film[i * 4u].xyz * k, vec3f(0.0)) / al); let b = log(1.0 + max(film[i * 4u + 1u].xyz * k, vec3f(0.0)) / al); let d = a - b; A[i] = vec4f(a, dot(d, d) / 6.0); B[i] = vec4f(b, 0.0); }
@compute @workgroup_size(8, 8)
fn sure(@builtin(global_invocation_id) g: vec3u) { if (g.x >= D.w || g.y >= D.h) { return; } var s = 0.0; var n = 0.0; let p = vec2i(g.xy); for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) { let q = p + vec2i(x, y); if (q.x >= 0 && q.y >= 0 && q.x < i32(D.w) && q.y < i32(D.h)) { s += A[u32(q.y) * D.w + u32(q.x)].w; n += 1.0; } } } B[g.y * D.w + g.x].w = s / n; }
fn at(p: vec2i) -> u32 { return u32(clamp(p.y, 0, i32(D.h) - 1)) * D.w + u32(clamp(p.x, 0, i32(D.w) - 1)); }
@compute @workgroup_size(8, 8)
fn clean(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= D.w || g.y >= D.h) { return; } let p = vec2i(g.xy); let i = g.y * D.w + g.x; let al = max(alb(i), vec3f(0.03));
  if (D.clean <= 0.0 || D.n < 2.0) { C[i] = vec4f((film[i * 4u].xyz + film[i * 4u + 1u].xyz) / D.n, 1.0); return; }
  let k2 = 0.45 * 0.45 / (D.clean * D.clean); let aa = alb(i); let na = film[i * 4u + 3u] / D.n; let za = film[i * 4u + 2u].w / D.n; var sa = vec4f(0.0); var sb = vec4f(0.0);
  for (var y = -6; y <= 6; y++) { for (var x = -6; x <= 6; x++) { if (x * x + y * y > 9 && ((x + y) & 1) != 0) { continue; } let q = p + vec2i(x, y); if (q.x < 0 || q.y < 0 || q.x >= i32(D.w) || q.y >= i32(D.h)) { continue; } let j = u32(q.y) * D.w + u32(q.x);
    let nb = film[j * 4u + 3u] / D.n; let ab = alb(j); let dn = na.xyz - nb.xyz; let r = (aa - ab) / (aa + ab + 0.03); let z = (za - film[j * 4u + 2u].w / D.n) / (0.02 * D.far + 0.04 * za); let w = na.w - nb.w; let ft = dot(dn, dn) * 6.0 + dot(r, r) * 26.0 + z * z * 0.6 + w * w * 40.0; if (ft > 7.0) { continue; }
    var da = 0.0; var db = 0.0; for (var v = -1; v <= 1; v++) { for (var u = -1; u <= 1; u++) { let e = vec2i(u, v); let m = at(p + e); let n = at(q + e); let vm = B[m].w; let vn = B[n].w; let ea = A[m].xyz - A[n].xyz; let eb = B[m].xyz - B[n].xyz; let base = (vm + min(vn, vm)) * 2.0; let k = 1.0 / (1e-5 + (vm + vn) * 2.0); da += (dot(ea, ea) / 3.0 - base) * k; db += (dot(eb, eb) / 3.0 - base) * k; } }
    sa += vec4f(A[j].xyz, 1.0) * exp(-max(db / 9.0 * k2, 0.0) - ft); sb += vec4f(B[j].xyz, 1.0) * exp(-max(da / 9.0 * k2, 0.0) - ft); } }
  C[i] = vec4f((exp((sa.xyz / sa.w + sb.xyz / sb.w) * 0.5) - 1.0) * al, 1.0);
}
@compute @workgroup_size(8, 8)
fn shine(@builtin(global_invocation_id) g: vec3u) { if (g.x >= D.w || g.y >= D.h) { return; } let i = g.y * D.w + g.x; let c = C[i].xyz; let t = top(c); M[i] = vec4f(select(vec3f(0.0), c * (min((t - 1.0) / max(t, 1e-6), 1.0) * (40.0 / max(t, 40.0))), t > 1.0), 1.0); }
@compute @workgroup_size(8, 8)
fn down(@builtin(global_invocation_id) g: vec3u) { if (g.x >= D.dw || g.y >= D.dh) { return; } let k = array<f32, 4>(1.0, 3.0, 3.0, 1.0); var a = vec3f(0.0); for (var j = 0u; j < 4u; j++) { for (var i = 0u; i < 4u; i++) { let u = min(max(2u * g.x + i, 1u) - 1u, D.sw - 1u); let v = min(max(2u * g.y + j, 1u) - 1u, D.sh - 1u); a += M[D.sat + v * D.sw + u].xyz * (k[i] * k[j] / 64.0); } } M[D.dat + g.y * D.dw + g.x] = vec4f(a, 1.0); }
fn small(i: f32, j: f32) -> vec3f { return M[D.sat + min(u32(max(j, 0.0)), D.sh - 1u) * D.sw + min(u32(max(i, 0.0)), D.sw - 1u)].xyz; }
@compute @workgroup_size(8, 8)
fn up(@builtin(global_invocation_id) g: vec3u) { if (g.x >= D.dw || g.y >= D.dh) { return; } let f = (vec2f(g.xy) - 0.5) * 0.5; let i = floor(f); let a = f - i; let c = mix(mix(small(i.x, i.y), small(i.x + 1.0, i.y), a.x), mix(small(i.x, i.y + 1.0), small(i.x + 1.0, i.y + 1.0), a.x), a.y); let o = D.dat + g.y * D.dw + g.x; M[o] = vec4f(M[o].xyz * 0.55 + c, 1.0); }
