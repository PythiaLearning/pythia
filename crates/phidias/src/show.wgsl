struct Dev { w: u32, h: u32, n: f32, clean: f32, exposure: f32, bloom: f32, far: f32, level: u32, sw: u32, sh: u32, sat: u32, dw: u32, dh: u32, dat: u32, x0: u32, x1: u32 }
@group(0) @binding(0) var<uniform> D: Dev;
@group(0) @binding(1) var<storage, read> C: array<vec4f>;
@group(0) @binding(2) var<storage, read> M: array<vec4f>;
fn hash(a: u32) -> u32 { var x = a; x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; return x ^ (x >> 16u); }
fn hash2(a: u32, b: u32) -> u32 { return hash(a ^ (b * 0x9e3779b9u + 0x7f4a7c15u + (a << 6u) + (a >> 2u))); }
fn tone(a: vec3f) -> vec3f { let s = 0.76; let x = min(a.x, min(a.y, a.z)); let c = a - select(0.04, x - 6.25 * x * x, x < 0.08); let p = max(c.x, max(c.y, c.z)); if (p < s) { return c; } let d = 1.0 - s; let np = 1.0 - d * d / (p + d - s); let g = 1.0 - 1.0 / (0.15 * (p - np) + 1.0); return mix(c * (np / p), vec3f(np), g); }
fn srgb(a: vec3f) -> vec3f { let x = clamp(a, vec3f(0.0), vec3f(1.0)); return select(1.055 * pow(x, vec3f(1.0 / 2.4)) - 0.055, x * 12.92, x <= vec3f(0.0031308)); }
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0); }
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f { let x = u32(p.x); let y = u32(p.y); let i = y * D.w + x; let c = (C[i].xyz + M[i].xyz * D.bloom) * exp2(D.exposure); let g = hash2(x, y); let n = (f32(g & 0xffffu) + f32(g >> 16u)) / 65536.0 - 1.0; return vec4f(srgb(tone(c)) + n * 0.5 / 255.0, 1.0); }
