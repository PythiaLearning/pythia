//! Optimizer, data preparation and the training loop.
use crate::{model::*, tokenizer::Tokenizer, util::Rng};

pub struct AdamW { pub m: Vec<Vec<f32>>, pub v: Vec<Vec<f32>>, pub t: u32, pub b1: f32, pub b2: f32, pub eps: f32, pub wd: f32, pub clip: f32, /** how many passes were added up in the gradients: their mean counts */ pub of: f32 }
impl AdamW {
    pub fn new(m: &Model, wd: f32) -> AdamW {
        let z = |_: ()| m.p.iter().zip(&m.train).map(|(p, &t)| if t { vec![0.0; p.len()] } else { vec![] }).collect::<Vec<_>>();
        AdamW { m: z(()), v: z(()), t: 0, b1: 0.9, b2: 0.999, eps: 1e-8, wd, clip: 1.0, of: 1.0 }
    }
    /// Returns the gradient norm before clipping.
    pub fn step(&mut self, model: &mut Model, g: &Grads, lr: f32) -> f32 {
        self.t += 1;
        let mut ss = 0f64; for x in &g.g { for v in x { ss += (*v as f64) * (*v as f64) } }
        let norm = ss.sqrt() as f32; let cl = if self.clip > 0.0 && norm > self.clip * self.of { self.clip / norm } else { 1.0 / self.of };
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

/// The `k` highest scores as (token, share of the choice), the shares adding up to 1.
pub fn likeliest(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let k = k.clamp(1, logits.len()); let mut i: Vec<u32> = (0..logits.len() as u32).collect();
    let by = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);
    if k < i.len() { i.select_nth_unstable_by(k - 1, by); i.truncate(k) } i.sort_unstable_by(by);
    let mx = logits[i[0] as usize]; let e: Vec<f32> = i.iter().map(|&t| (logits[t as usize] - mx).exp()).collect(); let z: f32 = e.iter().sum();
    i.into_iter().zip(e).map(|(t, x)| (t, x / z)).collect()
}

/// The `k` highest scores as (token, share of the whole vocabulary): what the others share is what is missing to 1.
pub fn shares(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max); let z: f64 = logits.iter().map(|x| ((x - mx) as f64).exp()).sum(); let k = k.clamp(1, logits.len()); let mut i: Vec<u32> = (0..logits.len() as u32).collect();
    if k < i.len() { i.select_nth_unstable_by(k - 1, |a, b| logits[*b as usize].total_cmp(&logits[*a as usize])); i.truncate(k) } i.into_iter().map(|t| (t, (((logits[t as usize] - mx) as f64).exp() / z) as f32)).collect()
}

/// Everyday conversations a model goes over while it learns a few lessons, so that the rest of what it
/// knows stays where it is. Nothing in their text is learned: before the lessons, the model says what it
/// would answer at every step of them, and each training step asks it to still say that. The targets are
/// drawn from its own choices, so on average the gradient is the one of the KL divergence to the model
/// as it was.
pub struct Rehearsal { ids: Vec<u32>, ask: Vec<bool>, pub t: usize, pub rows: usize, was: Vec<Vec<(u32, f32)>> }
impl Rehearsal {
    /// How many choices are remembered at each step.
    pub const CHOICES: usize = 64;
    /// `d` holds the conversations, each cut at `t` tokens.
    pub fn new(d: &Data, t: usize) -> Rehearsal {
        let (mut ids, mut ask) = (vec![], vec![]);
        for (k, &s) in d.starts.iter().enumerate() {
            let end = d.starts.get(k + 1).cloned().unwrap_or(d.train.len());
            for p in s..s + t { ids.push(if p < end { d.train[p] } else { 0 }); ask.push(p + 1 < end && d.train_mask[p + 1]) }
        }
        Rehearsal { rows: d.starts.len(), ids, ask, t, was: vec![] }
    }
    /// The texts to run through the model once, before anything is learned; give the result to `remember`.
    pub fn ids(&self) -> &[u32] { &self.ids }
    pub fn remember(&mut self, was: Vec<Vec<(u32, f32)>>) { assert_eq!(was.len(), self.ids.len()); self.was = was }
    /// Add `k` of them to a batch of texts of length `t`.
    pub fn add(&self, k: usize, t: usize, rng: &mut Rng, x: &mut Vec<u32>, y: &mut Vec<i32>) {
        for _ in 0..k {
            let r = rng.below(self.rows) * self.t;
            for i in 0..t {
                let p = r + i; x.push(if i < self.t { self.ids[p] } else { 0 });
                y.push(if i < self.t && self.ask[p] { let mut u = rng.uniform() as f32; let c = &self.was[p]; c.iter().find(|c| { u -= c.1; u <= 0.0 }).unwrap_or(&c[0]).0 as i32 } else { -1 });
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::Cfg, model::KvCache};
    #[test]
    fn a_rehearsal_asks_for_what_the_model_already_says() {
        let cfg = Cfg::from_json(r#"{"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":50,"max_position_embeddings":128}"#).unwrap();
        let mut m = Model::random(cfg, 3); let mut ws = Ws::new();
        let d = Data { train: (0..23).map(|i| i % 50).collect(), train_mask: (0..23).map(|i| i % 10 > 4).collect(), starts: vec![0, 10], ..Default::default() };
        let mut r = Rehearsal::new(&d, 12); let was = m.likely(r.ids(), 2, 12, 50, &mut ws);
        // the shares are the ones the model gives when it reads the same text to answer
        let lg = m.infer(&r.ids()[12..20], &mut KvCache::new(&m), &mut ws);
        for ((a, p), (b, q)) in likeliest(&lg, 50).iter().zip(&was[19]) { assert_eq!(a, b); assert!((p - q).abs() < 1e-5) }
        assert!(was.iter().all(|c| (c.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-4));
        r.remember(was.clone());
        // drawn often enough, the targets follow those shares; padding and questions ask for nothing
        let (mut x, mut y, mut rng, mut seen) = (vec![], vec![], Rng::new(5), vec![0usize; 50]); let mut n = 0;
        for _ in 0..4000 { x.clear(); y.clear(); r.add(1, 14, &mut rng, &mut x, &mut y); assert_eq!((x.len(), y.len()), (14, 14)); assert!(y[12] == -1 && y[0] == -1); if x[0] == 0 { n += 1; seen[y[4] as usize] += 1 } }
        for (t, p) in &was[4][..5] { assert!((seen[*t as usize] as f32 / n as f32 - p).abs() < 0.03) }
    }
    #[test]
    fn a_whole_answer_pulls_back_to_what_the_model_said() {
        let cfg = Cfg::from_json(r#"{"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":300,"max_position_embeddings":128}"#).unwrap();
        let mut m = Model::random(cfg, 3); m.add_lora(4, 8.0, &TARGETS, 1); let mut ws = Ws::new(); let ids: Vec<u32> = (0..12).map(|i| i * 7 % 300).collect(); let y: Vec<i32> = (0..12).map(|i| if i % 3 == 0 { -1 } else { 0 }).collect();
        let was = m.after(&ids, 1, 12, &mut ws, |r| shares(r, 64)); assert!(was.iter().all(|q| { let s: f32 = q.iter().map(|x| x.1).sum(); q.len() == 64 && s > 0.2 && s < 0.999 }));
        let mut g = Grads::new(&m); let ask = |m: &Model, ws: &mut Ws, g: Option<&mut Grads>| m.texts(&[Text { x: &ids, y: &y, soft: Some(&was), counts: 1.0 }], ws, g)[0] as f64; let size = |g: &Grads| g.g.iter().flatten().map(|x| x * x).sum::<f32>().sqrt();
        // nothing moves where it still says the same
        let l = ask(&m, &mut ws, Some(&mut g)); assert!(l.abs() < 1e-5 && size(&g) < 1e-5, "{l} {}", size(&g));
        // it says something else now: the loss is the distance to what it said, and the gradient is its slope
        for i in 0..m.p.len() { if m.train[i] && m.names[i].contains("lora_B") { for (k, x) in m.p[i].iter_mut().enumerate() { *x = ((k * 37 % 11) as f32 - 5.0) * 0.02 } } } g.zero(); let l = ask(&m, &mut ws, Some(&mut g)); assert!(l > 1e-3, "{l}");
        for i in (0..m.p.len()).filter(|&i| m.train[i]).step_by(5) { let k = (0..m.p[i].len()).max_by(|a, b| g.g[i][*a].abs().total_cmp(&g.g[i][*b].abs())).unwrap(); let (x, h) = (m.p[i][k], 1e-2); m.p[i][k] = x + h; let a = ask(&m, &mut ws, None); m.p[i][k] = x - h; let b = ask(&m, &mut ws, None); m.p[i][k] = x; let slope = ((a - b) / (2.0 * h as f64)) as f32; assert!((slope - g.g[i][k]).abs() < 0.05 * slope.abs().max(1e-3), "{}: {slope} {}", m.names[i], g.g[i][k]) }
        // steps go back to it
        let mut opt = AdamW::new(&m, 0.0); for _ in 0..60 { g.zero(); ask(&m, &mut ws, Some(&mut g)); opt.step(&mut m, &g, 3e-3); } assert!(ask(&m, &mut ws, None) < l * 0.2);
    }
    #[test]
    fn texts_of_any_length_go_together() {
        let cfg = Cfg::from_json(r#"{"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":300,"max_position_embeddings":128}"#).unwrap();
        let mut m = Model::random(cfg, 3); m.add_lora(4, 8.0, &TARGETS, 1); for i in 0..m.p.len() { if m.train[i] && m.names[i].contains("lora_B") { for (k, x) in m.p[i].iter_mut().enumerate() { *x = ((k * 37 % 11) as f32 - 5.0) * 0.02 } } } let mut ws = Ws::new();
        let ids = |n: usize| -> Vec<u32> { (0..n).map(|i| (i * 7 + n) as u32 % 300).collect() }; let y = |n: usize| -> Vec<i32> { (0..n).map(|i| if i % 3 == 0 { -1 } else { (i * 5 % 300) as i32 }).collect() }; let (a, b, c) = (ids(9), ids(30), ids(17)); let (ya, yb, yc) = (y(9), y(30), y(17)); let was: Vec<_> = (0..30).map(|i| vec![(i, 0.5), (i + 40, 0.3)]).collect();
        let v = [Text { x: &a, y: &ya, soft: None, counts: 1.0 }, Text { x: &b, y: &yb, soft: Some(&was), counts: 3.0 }, Text { x: &c, y: &yc, soft: None, counts: 1.0 }]; let (mut g, mut h) = (Grads::new(&m), Grads::new(&m));
        let l = m.texts(&v, &mut ws, Some(&mut g)); let one: Vec<f32> = v.iter().map(|t| m.texts(&[*t], &mut ws, Some(&mut h))[0]).collect(); for (x, y) in l.iter().zip(&one) { assert!((x - y).abs() < 1e-4, "{l:?} {one:?}") } for (a, b) in g.g.iter().flatten().zip(h.g.iter().flatten()) { assert!((a - b).abs() < 1e-4) }
        // and a text alone is an ordinary pass
        let mut k = Grads::new(&m); let (s, n) = m.forward_backward(&a, &ya, 1, 9, &mut ws, Some(&mut k)); assert!((s / n as f64 - l[0] as f64).abs() < 1e-4); h.zero(); m.texts(&v[..1], &mut ws, Some(&mut h)); for (a, b) in k.g.iter().flatten().zip(h.g.iter().flatten()) { assert!((a - b).abs() < 1e-5) }
        assert_eq!(Model::batches(&[150, 70, 66, 65, 60, 45]), [0..1, 1..6]); assert_eq!(Model::batches(&[60, 58]), [0..2]); assert!(Model::batches(&[]).is_empty());
    }
}
