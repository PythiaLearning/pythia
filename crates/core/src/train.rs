//! Optimizer, data preparation and the training loop.
use crate::{model::*, tokenizer::Tokenizer, util::Rng};

pub struct AdamW { pub m: Vec<Vec<f32>>, pub v: Vec<Vec<f32>>, pub t: u32, pub b1: f32, pub b2: f32, pub eps: f32, pub wd: f32, pub clip: f32 }
impl AdamW {
    pub fn new(m: &Model, wd: f32) -> AdamW {
        let z = |_: ()| m.p.iter().zip(&m.train).map(|(p, &t)| if t { vec![0.0; p.len()] } else { vec![] }).collect::<Vec<_>>();
        AdamW { m: z(()), v: z(()), t: 0, b1: 0.9, b2: 0.999, eps: 1e-8, wd, clip: 1.0 }
    }
    /// Returns the gradient norm before clipping.
    pub fn step(&mut self, model: &mut Model, g: &Grads, lr: f32) -> f32 {
        self.t += 1;
        let mut ss = 0f64; for x in &g.g { for v in x { ss += (*v as f64) * (*v as f64) } }
        let norm = ss.sqrt() as f32; let cl = if self.clip > 0.0 && norm > self.clip { self.clip / norm } else { 1.0 };
        let (c1, c2) = (1.0 / (1.0 - self.b1.powi(self.t as i32)), 1.0 / (1.0 - self.b2.powi(self.t as i32)));
        for i in 0..model.p.len() {
            if !model.train[i] { continue; }
            let decay = if model.shapes[i].len() >= 2 && !model.names[i].contains("embed") { self.wd } else { 0.0 };
            let (p, gr, m, v) = (&mut model.p[i], &g.g[i], &mut self.m[i], &mut self.v[i]);
            for j in 0..p.len() {
                let gj = gr[j] * cl;
                m[j] = self.b1 * m[j] + (1.0 - self.b1) * gj; v[j] = self.b2 * v[j] + (1.0 - self.b2) * gj * gj;
                p[j] -= lr * (m[j] * c1 / ((v[j] * c2).sqrt() + self.eps) + decay * p[j]);
            }
        }
        norm
    }
}

/// Tokenized corpus split into train / held-out parts. Targets of -1 are not trained on.
#[derive(Default)]
pub struct Data {
    pub train: Vec<u32>, pub train_mask: Vec<bool>, pub val: Vec<u32>, pub val_mask: Vec<bool>,
    /// Where each conversation starts in `train`, when the data is made of conversations: training
    /// windows then begin at a conversation start, so every answer is seen with its question.
    pub starts: Vec<usize>,
    /// The same for `val`: held-out conversations are then measured whole, as they are trained.
    pub val_starts: Vec<usize>,
}

impl Data {
    /// Small inputs can leave no held-out document: then hold out the last tokens instead,
    /// so progress is always measured on text the model does not train on.
    pub fn ensure_val(mut self, frac: f32) -> Data {
        if self.val.len() >= 2 || self.train.len() < 8 { return self }
        let k = ((self.train.len() as f32 * frac.max(0.05)) as usize).max(2); let cut = self.train.len() - k;
        self.val = self.train.split_off(cut); self.val_mask = self.train_mask.split_off(cut); self.starts.retain(|&s| s < cut); self
    }
    /// Plain text. Documents are separated by blank lines (or one per line with `per_line`),
    /// joined with the end-of-text token. The last `val_frac` of documents is held out.
    pub fn from_text(tok: &Tokenizer, text: &str, eos: Option<u32>, per_line: bool, val_frac: f32) -> Data {
        let docs: Vec<&str> = if per_line { text.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect() }
            else { text.split("\n\n").map(|l| l.trim()).filter(|l| !l.is_empty()).collect() };
        let nv = ((docs.len() as f32 * val_frac).round() as usize).min(docs.len().saturating_sub(1));
        let enc = |ds: &[&str]| { let mut v = vec![]; for d in ds { if let Some(b) = tok.bos { v.push(b) } v.extend(tok.encode(d, false)); if let Some(e) = eos { v.push(e) } } v };
        let (tr, va) = docs.split_at(docs.len() - nv);
        let (train, val) = (enc(tr), enc(va));
        Data { train_mask: vec![true; train.len()], val_mask: vec![true; val.len()], train, val, starts: vec![], val_starts: vec![] }.ensure_val(val_frac)
    }
    /// JSONL with {"prompt": ..., "completion": ...}: loss only on completions.
    pub fn from_jsonl(tok: &Tokenizer, text: &str, eos: Option<u32>, val_frac: f32) -> Result<Data, String> {
        let mut rows = vec![];
        for (i, l) in text.lines().enumerate() {
            if l.trim().is_empty() { continue; }
            let v: serde_json::Value = serde_json::from_str(l).map_err(|e| format!("line {}: {e}", i + 1))?;
            let p = v["prompt"].as_str().or(v["instruction"].as_str()).unwrap_or("");
            let c = v["completion"].as_str().or(v["response"].as_str()).or(v["text"].as_str()).ok_or(format!("line {}: no completion/text field", i + 1))?;
            rows.push((p.to_string(), c.to_string()));
        }
        let nv = ((rows.len() as f32 * val_frac).round() as usize).min(rows.len().saturating_sub(1));
        let enc = |rs: &[(String, String)]| {
            let (mut ids, mut mk) = (vec![], vec![]);
            for (p, c) in rs {
                if let Some(b) = tok.bos { ids.push(b); mk.push(false) }
                let pi = tok.encode(p, false); mk.extend(std::iter::repeat(false).take(pi.len())); ids.extend(pi);
                let ci = tok.encode(c, false); mk.extend(std::iter::repeat(true).take(ci.len())); ids.extend(ci);
                if let Some(e) = eos { ids.push(e); mk.push(true) }
            }
            (ids, mk)
        };
        let (tr, va) = rows.split_at(rows.len() - nv);
        let ((train, train_mask), (val, val_mask)) = (enc(tr), enc(va));
        Ok(Data { train, train_mask, val, val_mask, starts: vec![], val_starts: vec![] }.ensure_val(val_frac))
    }
    pub fn from_ids(ids: Vec<u32>, val_frac: f32) -> Data {
        let cut = ids.len() - (ids.len() as f32 * val_frac) as usize;
        let (a, b) = ids.split_at(cut); Data { train_mask: vec![true; a.len()], val_mask: vec![true; b.len()], train: a.to_vec(), val: b.to_vec(), starts: vec![], val_starts: vec![] }
    }
}

/// Fill a batch of b random windows of length t (next-token targets).
/// A batch of training windows from `d.train`: from conversation starts when the data has them,
/// otherwise anywhere. With conversations, each window ends just after one of the assistant's turns
/// and reaches back as far as it can, to the conversation's start when it fits, so every answer is
/// trained with as much of its question as the window holds. Tokens past a conversation's end are
/// padding and are not trained on.
pub fn sample_data(d: &Data, b: usize, t: usize, rng: &mut Rng, x: &mut Vec<u32>, y: &mut Vec<i32>) {
    if d.starts.is_empty() { return sample(&d.train, &d.train_mask, b, t, rng, x, y) }
    x.clear(); y.clear();
    for _ in 0..b {
        let k = rng.below(d.starts.len()); let s = d.starts[k]; let end = d.starts.get(k + 1).cloned().unwrap_or(d.train.len());
        // ends of the trained runs (the assistant's turns) in this conversation
        let ends: Vec<usize> = (s + 1..end).filter(|&i| d.train_mask[i] && (i + 1 == end || !d.train_mask[i + 1])).collect();
        let from = match ends.get(if ends.is_empty() { 0 } else { rng.below(ends.len()) }) { Some(&e) if e + 1 > s + t => e + 1 - t, _ => s };
        for i in 0..t {
            let (p, nx) = (from + i, from + i + 1);
            x.push(if p < end { d.train[p] } else { 0 }); y.push(if nx < end && d.train_mask[nx] { d.train[nx] as i32 } else { -1 });
        }
    }
}
pub fn sample(ids: &[u32], mask: &[bool], b: usize, t: usize, rng: &mut Rng, x: &mut Vec<u32>, y: &mut Vec<i32>) {
    x.clear(); y.clear();
    for _ in 0..b {
        let s = if ids.len() > t + 1 { rng.below(ids.len() - t - 1) } else { 0 };
        for i in 0..t {
            let (a, nx) = (ids.get(s + i).cloned().unwrap_or(0), s + i + 1);
            x.push(a); y.push(if nx < ids.len() && mask[nx] { ids[nx] as i32 } else { -1 });
        }
    }
}

/// Mean loss over the whole held-out set, in non-overlapping windows.
/// Held-out windows when the data is made of conversations: one per conversation, covering its end
/// (its last answer) and as much before it as `t` holds. None for plain text.
pub fn val_windows(d: &Data, t: usize) -> Option<(Vec<u32>, Vec<i32>, usize)> {
    if d.val_starts.is_empty() { return None }
    let (mut x, mut y) = (vec![], vec![]);
    for (k, &s) in d.val_starts.iter().enumerate() {
        let end = d.val_starts.get(k + 1).cloned().unwrap_or(d.val.len()); let from = if end > s + t { end - t } else { s };
        for i in 0..t { let (p, nx) = (from + i, from + i + 1); x.push(if p < end { d.val[p] } else { 0 }); y.push(if nx < end && d.val_mask[nx] { d.val[nx] as i32 } else { -1 }) }
    }
    Some((x, y, d.val_starts.len()))
}
/// Mean loss on the held-out part, by whole conversations when there are any.
pub fn evaluate_data(m: &Model, d: &Data, t: usize, b: usize, ws: &mut Ws) -> f32 {
    match val_windows(d, t) {
        None => evaluate(m, &d.val, &d.val_mask, t, b, ws),
        Some((x, y, n)) => {
            let (mut tot, mut cnt) = (0f64, 0usize);
            for i in (0..n).step_by(b) { let k = b.min(n - i); let (l, c) = m.forward_backward(&x[i * t..(i + k) * t], &y[i * t..(i + k) * t], k, t, ws, None); tot += l; cnt += c; }
            (tot / cnt.max(1) as f64) as f32
        }
    }
}
pub fn evaluate(m: &Model, ids: &[u32], mask: &[bool], t: usize, b: usize, ws: &mut Ws) -> f32 {
    if ids.len() < 2 { return f32::NAN; }
    let (mut tot, mut cnt) = (0f64, 0usize); let mut starts = vec![]; let mut s = 0;
    while s + 1 < ids.len() { starts.push(s); s += t; }
    for ch in starts.chunks(b) {
        let (mut x, mut y) = (vec![], vec![]);
        for &s in ch { for i in 0..t { let nx = s + i + 1; x.push(ids.get(s + i).cloned().unwrap_or(0)); y.push(if nx < ids.len() && mask[nx] { ids[nx] as i32 } else { -1 }) } }
        let (l, c) = m.forward_backward(&x, &y, ch.len(), t, ws, None); tot += l; cnt += c;
    }
    (tot / cnt.max(1) as f64) as f32
}

/// Cosine schedule with linear warmup, floor at 10%.
pub fn lr_at(step: usize, total: usize, warmup: usize, lr: f32) -> f32 {
    if step < warmup { return lr * (step + 1) as f32 / warmup as f32; }
    let p = (step - warmup) as f32 / (total - warmup).max(1) as f32;
    lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p.min(1.0)).cos()))
}
