use crate::{model::*, util::Rng};

pub struct Sampler { pub temperature: f32, pub top_k: usize, pub top_p: f32, pub repeat_penalty: f32 }
impl Default for Sampler { fn default() -> Self { Sampler { temperature: 0.8, top_k: 50, top_p: 0.95, repeat_penalty: 1.1 } } }

impl Sampler {
    pub fn pick(&self, logits: &mut [f32], recent: &[u32], rng: &mut Rng) -> u32 {
        if self.repeat_penalty != 1.0 { for &t in recent { let l = &mut logits[t as usize]; *l = if *l > 0.0 { *l / self.repeat_penalty } else { *l * self.repeat_penalty } } }
        if self.temperature <= 0.0 { return argmax(logits) as u32; }
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        let k = if self.top_k == 0 { logits.len() } else { self.top_k.min(logits.len()) };
        idx.select_nth_unstable_by(k - 1, |a, b| logits[*b].partial_cmp(&logits[*a]).unwrap());
        idx.truncate(k); idx.sort_by(|a, b| logits[*b].partial_cmp(&logits[*a]).unwrap());
        let mx = logits[idx[0]]; let mut p: Vec<f64> = idx.iter().map(|&i| (((logits[i] - mx) / self.temperature) as f64).exp()).collect();
        let z: f64 = p.iter().sum(); let mut c = 0.0; let mut cut = p.len();
        for (i, x) in p.iter_mut().enumerate() { *x /= z; c += *x; if c >= self.top_p as f64 { cut = i + 1; break; } }
        let z2: f64 = p[..cut].iter().sum(); let mut r = rng.uniform() * z2;
        for i in 0..cut { r -= p[i]; if r <= 0.0 { return idx[i] as u32; } }
        idx[cut - 1] as u32
    }
}
pub fn argmax(x: &[f32]) -> usize { let mut b = 0; for i in 1..x.len() { if x[i] > x[b] { b = i } } b }

/// Generate up to `max` tokens after `prompt`, calling `on_token` for each new one (return false to stop).
pub fn generate(m: &mut Model, prompt: &[u32], max: usize, s: &Sampler, seed: u64, stop: &[u32], mut on_token: impl FnMut(u32) -> bool) -> Vec<u32> {
    let mut kv = KvCache::new(m); let mut ws = Ws::new(); let mut rng = Rng::new(seed);
    let mut out = vec![]; let mut lg = m.infer(prompt, &mut kv, &mut ws); let mut hist: Vec<u32> = prompt.to_vec();
    for _ in 0..max {
        let recent: Vec<u32> = hist.iter().rev().take(64).cloned().collect();
        let t = s.pick(&mut lg, &recent, &mut rng);
        if stop.contains(&t) { break; }
        out.push(t); hist.push(t);
        if !on_token(t) { break; }
        lg = m.infer(&[t], &mut kv, &mut ws);
    }
    out
}
