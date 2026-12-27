//! Teach Me: a yes-or-no trick, learned from a handful of answers. Only the last layers learn, so everything under
//! them is worked out once, and a step costs a fraction of a full one. No chance is involved anywhere: the same
//! answers always give the same model, and the same score, which is how a score can be checked by anybody.
use crate::{Res, model::*, tokenizer::Tokenizer, train::*};

/// What follows a text, before the answer.
pub const ASK: &str = " ->";
pub struct Trick { yes: u32, no: u32, from: usize, n: usize, w: usize, h: Vec<f32>, y: Vec<i32>, len: Vec<usize>, i: usize, pub steps: usize, pub lr: f32, was: Vec<(usize, Vec<f32>)>, g: Option<Grads>, opt: Option<AdamW> }
impl Trick {
    /// `last` layers of the model will learn. Keeps their weights, to be able to start again.
    pub fn new(m: &mut Model, tok: &Tokenizer, last: usize) -> Res<Trick> {
        let one = |s: &str| -> Res<u32> { let v = tok.encode(s, false); if v.len() == 1 { Ok(v[0]) } else { Err(format!("{s:?} is not one token of this model")) } };
        let from = m.cfg.layers.saturating_sub(last.max(1));
        for i in 0..m.p.len() { let l = m.names[i].split("layers.").nth(1).and_then(|x| x.split('.').next()).and_then(|x| x.parse::<usize>().ok()); m.train[i] = l.is_some_and(|l| l >= from) }
        let was = (0..m.p.len()).filter(|&i| m.train[i]).map(|i| (i, m.p[i].clone())).collect();
        Ok(Trick { yes: one(" yes")?, no: one(" no")?, from, n: 0, w: 0, h: vec![], y: vec![], len: vec![], i: 0, steps: 30, lr: 1e-3, was, g: None, opt: None })
    }
    fn ids(tok: &Tokenizer, s: &str) -> Vec<u32> { let mut v = vec![0]; v.extend(tok.encode(&format!("{}{ASK}", s.trim()), false)); let k = v.len(); if k > 64 { v.drain(1..k - 63); } v }
    /// Forget what was learned, and read these answers.
    pub fn begin(&mut self, m: &mut Model, tok: &Tokenizer, rows: &[(String, bool)], ws: &mut Ws) {
        self.reset(m); let v: Vec<Vec<u32>> = rows.iter().map(|r| Self::ids(tok, &r.0)).collect();
        self.n = v.len(); self.w = v.iter().map(|x| x.len()).max().unwrap_or(1); let mut x = vec![]; self.y.clear();
        for (row, (_, yes)) in v.iter().zip(rows) { for i in 0..self.w { x.push(*row.get(i).unwrap_or(&0)); self.y.push(if i + 1 == row.len() { if *yes { self.yes as i32 } else { self.no as i32 } } else { -1 }) } }
        self.h = m.lower(&x, self.n, self.w, self.from, ws); self.len.clear();
        // one layer learns: only the end of each text has to go through it
        if self.from + 1 == m.cfg.layers && m.has_tail() { let d = m.cfg.dim; self.len = v.iter().map(|x| x.len()).collect(); let mut h = Vec::with_capacity(self.len.iter().sum::<usize>() * d); for (r, l) in self.len.iter().enumerate() { h.extend_from_slice(&self.h[r * self.w * d..(r * self.w + l) * d]) } self.h = h; self.y.retain(|y| *y >= 0) } self.g = Some(Grads::new(m)); self.opt = Some(AdamW::new(m, 0.0)); self.i = 0;
    }
    /// One step over all the answers. Returns how far it was from them.
    pub fn step(&mut self, m: &mut Model, ws: &mut Ws) -> f32 {
        let (Some(g), Some(opt)) = (self.g.as_mut(), self.opt.as_mut()) else { return 0.0 }; if self.n == 0 { return 0.0 }
        g.zero(); let (l, c) = if self.len.is_empty() { m.upper(&self.h, self.from, &self.y, self.n, self.w, ws, Some(g)) } else { m.tail(&self.h, &self.len, &self.y, Some([self.yes, self.no]), ws, Some(g)) };
        let s = self.i as f32; let k = ((s + 1.0) / 6.0).min(1.0) * (1.0 - 0.9 * s / self.steps as f32); opt.step(m, g, self.lr * k); self.i += 1; (l / c.max(1) as f64) as f32
    }
    pub fn done(&self) -> bool { self.i >= self.steps || self.n == 0 }
    /// How sure the model is that the answer is yes, from 0 to 1.
    pub fn answer(&self, m: &mut Model, tok: &Tokenizer, s: &str, ws: &mut Ws) -> f32 {
        let mut kv = KvCache::new(m); let lg = m.infer(&Self::ids(tok, s), &mut kv, ws); 1.0 / (1.0 + (lg[self.no as usize] - lg[self.yes as usize]).exp())
    }
    pub fn reset(&mut self, m: &mut Model) { for (i, v) in &self.was { m.p[*i].copy_from_slice(v) } }
    /// How far each of `n` equal blocks of the learning weights has moved.
    pub fn moved(&self, m: &Model, n: usize) -> Vec<f32> {
        let all: usize = self.was.iter().map(|x| x.1.len()).sum(); let per = all.div_ceil(n).max(1); let mut a = vec![0f32; n]; let mut k = 0;
        for (i, v) in &self.was { for (x, y) in m.p[*i].iter().zip(v) { a[k / per] += (x - y) * (x - y); k += 1 } } a.iter().map(|x| (x / per as f32).sqrt()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_same_answers_give_the_same_model() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../learn/base-3m"); let (mut m, tok) = crate::io::load_dir(&dir).unwrap(); let mut ws = Ws::new();
        let rows: Vec<(String, bool)> = [("the war was terrible", false), ("a happy day in the garden", true), ("he died of hunger", false), ("she smiled and sang", true)].iter().map(|x| (x.0.to_string(), x.1)).collect();
        let mut t = Trick::new(&mut m, &tok, 2).unwrap(); let q = "a terrible war"; let before = t.answer(&mut m, &tok, q, &mut ws);
        let mut play = |t: &mut Trick, m: &mut Model| { t.begin(m, &tok, &rows, &mut ws); let first = t.step(m, &mut ws); let mut last = first; while !t.done() { last = t.step(m, &mut ws) } (first, last, t.answer(m, &tok, q, &mut ws)) };
        let a = play(&mut t, &mut m); let b = play(&mut t, &mut m); assert_eq!(a, b); assert!(a.1 < a.0 * 0.3, "{a:?}"); assert!(a.2 < 0.5, "{a:?}"); assert!(t.moved(&m, 16).iter().all(|x| *x > 0.0));
        t.reset(&mut m); let mut ws = Ws::new(); assert_eq!(t.answer(&mut m, &tok, q, &mut ws), before);
        // frozen layers worked out once: the same loss and gradients as going through the whole model
        let ids: Vec<u32> = (0..24).map(|i| (i * 37 % 900 + 5) as u32).collect(); let mut y = vec![-1i32; 24]; y[11] = 7; y[23] = 300; let (mut g1, mut g2) = (Grads::new(&m), Grads::new(&m));
        let l1 = m.forward_backward(&ids, &y, 2, 12, &mut ws, Some(&mut g1)); let h = m.lower(&ids, 2, 12, 4, &mut ws); let l2 = m.upper(&h, 4, &y, 2, 12, &mut ws, Some(&mut g2));
        assert_eq!(l1, l2); for (i, on) in m.train.iter().enumerate() { if *on { assert_eq!(g1.g[i], g2.g[i], "{}", m.names[i]) } }
        // the last layer alone, and only the end of each text through it: the same again
        let nl = m.cfg.layers; for i in 0..m.p.len() { m.train[i] = m.names[i].contains(&format!("layers.{}.", nl - 1)) } let d = m.cfg.dim; let mut y = vec![-1i32; 24]; y[6] = 7; y[23] = 300; let (mut g1, mut g2) = (Grads::new(&m), Grads::new(&m)); let h = m.lower(&ids, 2, 12, nl - 1, &mut ws);
        let l1 = m.upper(&h, nl - 1, &y, 2, 12, &mut ws, Some(&mut g1)); let short = [&h[..7 * d], &h[12 * d..]].concat(); let l2 = m.tail(&short, &[7, 12], &[7, 300], None, &mut ws, Some(&mut g2)); assert!((l1.0 - l2.0).abs() < 1e-4 && l1.1 == l2.1, "{l1:?} {l2:?}");
        for (i, on) in m.train.iter().enumerate() { if *on { let (a, b) = (&g1.g[i], &g2.g[i]); let top = a.iter().fold(0f32, |s, x| s.max(x.abs())); let e = a.iter().zip(b).fold(0f32, |s, (x, y)| s.max((x - y).abs())); assert!(top > 0.0 && e <= top * 2e-4, "{}: {e} of {top}", m.names[i]) } }
    }
}
