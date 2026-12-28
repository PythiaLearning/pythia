//! The linear attention of Qwen 3.5 and 3.6 (a gated delta net): instead of looking back at every word, each head keeps a square table
//! of what was said. A new word fades it a little, corrects what it gives for its key, and reads the answer to its query. The table
//! never grows, so a long conversation costs no more memory and no more time than a short one.
use crate::{config::Net, util::*};

/// What a layer remembers: one table for each head, and the last words of the small convolution before it.
#[derive(Clone, Default)]
pub struct Table { s: Vec<f32>, past: Vec<f32> }
/// The small weights of a layer. In a GGUF file the heads that share a key are apart from each other (`tiled`), in the others they are side by side.
pub struct Small<'a> { pub conv: &'a [f32], pub dt: &'a [f32], /** -exp(A_log) */ pub fade: &'a [f32], pub norm: &'a [f32], pub tiled: bool, pub eps: f32 }

wide! {
    /// Word `t` through the convolution: `x` holds the past words, then all the new ones.
    fn conv(x: &[f32], w: &[f32], t: usize, c: usize, k: usize, o: &mut [f32]) { o.fill(0.0); for j in 0..k { let x = &x[(t + j) * c..(t + j + 1) * c]; for i in 0..c { o[i] += w[i * k + j] * x[i] } } for o in o { *o *= fsigmoid(*o) } }
    fn unit(x: &[f32], sc: f32, o: &mut [f32]) { let s = sc / (vdot(x, x) + 1e-6).sqrt(); for (o, x) in o.iter_mut().zip(x) { *o = x * s } }
    /// One word for one table: fade it, see what it already gives for the key, correct that towards the value, and read it with the query.
    fn step(s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], fade: f32, beta: f32, d: &mut [f32], o: &mut [f32]) {
        let n = v.len(); d.fill(0.0); for (s, k) in s.chunks_exact_mut(n).zip(k) { for i in 0..n { let x = s[i] * fade; s[i] = x; d[i] += k * x } }
        for i in 0..n { d[i] = (v[i] - d[i]) * beta } o.fill(0.0); for ((s, k), q) in s.chunks_exact_mut(n).zip(k).zip(q) { for i in 0..n { let x = s[i] + k * d[i]; s[i] = x; o[i] += q * x } }
    }
    fn gate(o: &mut [f32], w: &[f32], z: &[f32], eps: f32) { let s = 1.0 / (vdot(o, o) / o.len() as f32 + eps).sqrt(); for i in 0..o.len() { o[i] = w[i] * (o[i] * s) * (z[i] * fsigmoid(z[i])) } }
}
/// The `n` words that come next. `qkv`, `z`, `b` and `a` are what the matrices of the layer say of them; the answer goes to `out`.
pub fn run(c: &Net, w: &Small, t: &mut Table, n: usize, qkv: &[f32], z: &[f32], b: &[f32], a: &[f32], out: &mut [f32], each: &(dyn Fn(usize, &(dyn Fn(usize) + Sync)) + Sync)) {
    let (kh, vh, kd, vd, k) = (c.key_heads, c.heads, c.key_dim, c.dim, c.conv); let (ch, inner) = (2 * kh * kd + vh * vd, vh * vd); if t.s.is_empty() { t.s = vec![0.0; vh * kd * vd]; t.past = vec![0.0; (k - 1) * ch] }
    t.past.extend_from_slice(&qkv[..n * ch]); let mut m = vec![0f32; n * ch]; { let pm = SPtr(m.as_mut_ptr()); let past = &t.past; each(n, &|i| conv(past, w.conv, i, ch, k, unsafe { pm.slice(i * ch, ch) })) } t.past.drain(..n * ch);
    let (ps, po) = (SPtr(t.s.as_mut_ptr()), SPtr(out.as_mut_ptr()));
    // SAFETY: each head has its own table and its own part of every word
    each(vh, &|h| { let s = unsafe { ps.slice(h * kd * vd, kd * vd) }; let g = if w.tiled { h % kh } else { h / (vh / kh) }; let (mut q, mut key, mut d) = (vec![0f32; kd], vec![0f32; kd], vec![0f32; vd]);
        for i in 0..n { let m = &m[i * ch..(i + 1) * ch]; unit(&m[g * kd..(g + 1) * kd], 1.0 / (kd as f32).sqrt(), &mut q); unit(&m[(kh + g) * kd..(kh + g + 1) * kd], 1.0, &mut key); let v = &m[2 * kh * kd + h * vd..][..vd];
            let x = a[i * vh + h] + w.dt[h]; let soft = if x > 20.0 { x } else { x.exp().ln_1p() }; let o = unsafe { po.slice(i * inner + h * vd, vd) };
            step(s, &q, &key, v, (w.fade[h] * soft).exp(), fsigmoid(b[i * vh + h]), &mut d, o); gate(o, w.norm, &z[i * inner + h * vd..][..vd], w.eps) } });
}
