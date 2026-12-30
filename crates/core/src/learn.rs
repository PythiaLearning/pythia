//! Learning on top of matrices kept in a few bits (see `block.rs`), where they are: in the file, or in memory. The way there is the one the model
//! answers with. On the way back each matrix is turned into numbers a few rows at a time, used, and forgotten, so that teaching a model takes
//! about the memory that talking to it does, and not the eight times more of its weights in full.
use crate::{big::{Big, W}, block::{Kind, Mat, X}, config::Moe, gemm::*, model::Model, util::*};
#[cfg(not(target_arch = "wasm32"))] use crate::block::Fmt;

/// How many rows are in numbers at once.
const ROWS: usize = 512;

/// y = x W for one core.
pub(crate) fn go(kind: Kind, m: &Mat, x: &[f32], n: usize, inp: usize) -> Vec<f32> {
    let mut q = X::default(); q.room(n, inp); let mut full = vec![0f32; inp]; let all: Vec<u32> = (0..n as u32).collect(); let mut y = vec![0f32; n * m.rows];
    // SAFETY: there is room for `n` rows, each written once
    for i in 0..n { full.copy_from_slice(&x[i * inp..(i + 1) * inp]); unsafe { q.put(kind, i, &full) } } m.mul(kind, 0, m.rows, &q, &all, &mut y, m.rows); y
}
/// dx = dy W^T, the same way.
pub(crate) fn back(m: &Mat, dy: &[f32], n: usize, inp: usize) -> Vec<f32> {
    let mut x = vec![0f32; n * inp]; let mut w = vec![0f32; ROWS.min(m.rows) * inp];
    for r in (0..m.rows).step_by(ROWS) { let k = ROWS.min(m.rows - r); for (i, w) in w[..k * inp].chunks_exact_mut(inp).enumerate() { m.row(r + i, w) } gemm_st(n, inp, k, &dy[r..], m.rows, 1, &w, inp, 1, &mut x, inp, true, 1.0) } x
}

impl Big {
    pub(crate) fn kind(&self) -> Kind { self.kind }
    pub(crate) fn row(&self, w: usize, r: usize, o: &mut [f32]) { self.mat(&self.w[w]).row(r, o) }
    /// y (+)= x W, on every core.
    pub(crate) fn times(&self, w: usize, x: &[f32], n: usize, inp: usize, out: usize, y: &mut [f32], acc: bool) {
        let mut q = X::default(); q.set(self.kind, &x[..n * inp], n, inp); let all: Vec<u32> = (0..n as u32).collect(); let y = &mut y[..n * out];
        if acc { let mut t = vec![0f32; n * out]; self.mul(&[(w, SPtr(t.as_mut_ptr()))], &q, &all); for (y, t) in y.iter_mut().zip(&t) { *y += t } } else { self.mul(&[(w, SPtr(y.as_mut_ptr()))], &q, &all) }
    }
    /// dx (+)= dy W^T, on every core.
    pub(crate) fn back(&self, w: usize, dy: &[f32], n: usize, inp: usize, out: usize, dx: &mut [f32], acc: bool) {
        let m = self.mat(&self.w[w]); let mut b = vec![0f32; ROWS.min(out) * inp]; let mut acc = acc;
        for r in (0..out).step_by(ROWS) { let k = ROWS.min(out - r); let p = SPtr(b.as_mut_ptr()); prows(k, 16, |a, e| for i in a..e { m.row(r + i, unsafe { p.slice(i * inp, inp) }) }); gemm(n, inp, k, &dy[r..], out, 1, &b, inp, 1, dx, inp, acc, 1.0); acc = true }
    }
    /// x += what the experts of layer `li` say of each row of `y`.
    pub(crate) fn say(&self, m: &Model, e: &Moe, li: usize, y: &[f32], n: usize, x: &mut [f32]) { let d = m.cfg.dim; let mut q = X::default(); q.set(self.kind, y, n, d); self.experts(m, e, li, y, &q, n, &mut x[..n * d]) }
    /// Go to each of these experts of layer `li`, on every core, and to the disk for those that are not in memory.
    pub(crate) fn visit(&self, m: &Model, e: &Moe, li: usize, some: &[usize], f: &(dyn Fn(usize, [Mat; 3]) + Sync)) {
        let ly = &m.layers[li]; let w = [ly.g.w, ly.u.w, ly.d.w];
        #[cfg(not(target_arch = "wasm32"))] if let Some(s) = &self.shelf {
            let mut s = s.lock().unwrap(); let (d, h) = (m.cfg.dim, e.ffn); let l = m.layers[..li].iter().filter(|l| l.moe.is_some()).count() * e.experts; let fmt = w.map(|i| match &self.w[i] { W::File { fmt, .. } => *fmt, _ => Fmt::Q7 });
            let (mut ready, mut away): (Vec<usize>, Vec<usize>) = some.iter().partition(|i| s.have(l + **i)); s.hits += ready.len() as u64; let mut coming: Vec<usize> = vec![]; away.reverse();
            while !(away.is_empty() && coming.is_empty() && ready.is_empty()) {
                while coming.len() < 32 { let Some(&i) = away.last() else { break }; if !s.fetch(l + i) { break } coming.push(i); away.pop(); }
                if ready.is_empty() { ready = s.wait(&coming.iter().map(|i| l + i).collect::<Vec<_>>()).unwrap_or_else(|e| panic!("{e}")).iter().map(|i| i - l).collect(); coming.retain(|i| !ready.contains(i)); if ready.is_empty() { continue } }
                // SAFETY of the borrow: these experts are held until `leave`
                { let at = &*s; let bytes: Vec<[&[u8]; 3]> = ready.iter().map(|i| [0, 1, 2].map(|k| at.bytes(l + i, k))).collect(); pfor(ready.len(), |r| f(ready[r], [0, 1, 2].map(|k| Mat::new(fmt[k], if k == 2 { d } else { h }, if k == 2 { h } else { d }, bytes[r][k])))) }
                for i in ready.drain(..) { s.leave(l + i) }
            }
            return
        }
        let mats = w.map(|i| self.mat(&self.w[i])); pfor(some.len(), |s| { let i = some[s]; f(i, [0, 1, 2].map(|k| { let m = mats[k]; m.part(i * m.rows / e.experts, (i + 1) * m.rows / e.experts) })) });
    }
}
