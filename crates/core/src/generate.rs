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

/// The tokens a repeat penalty applies to: the last 64, but never the ones that end an answer. A chat
/// prompt is full of end-of-turn markers, and holding them against the model makes it ramble on.
pub fn penalized(hist: &[u32], stop: &[u32]) -> Vec<u32> { hist.iter().rev().take(64).filter(|t| !stop.contains(t)).cloned().collect() }

/// How many tokens of a prompt are read at once: a long conversation then never needs one huge attention table.
pub const READ: usize = 512;
/// How many tokens `have` and `want` share from the start, leaving at least the last one of `want` to read.
pub fn shared(have: &[u32], want: &[u32]) -> usize {
    have.iter().zip(want).take_while(|(a, b)| a == b).count().min(want.len().saturating_sub(1))
}

/// A conversation the model keeps in mind: what it has already read is not read again on the next turn.
/// Start a new one whenever the weights change (another adapter, more training).
pub struct Session { kv: KvCache, ids: Vec<u32> }
impl Session { pub fn new(m: &Model) -> Session { Session { kv: KvCache::new(m), ids: vec![] } } }

/// Generate up to `max` tokens after `prompt`, calling `on_token` for each new one (return false to stop).
pub fn generate(m: &mut Model, prompt: &[u32], max: usize, s: &Sampler, seed: u64, stop: &[u32], on_token: impl FnMut(u32) -> bool) -> Vec<u32> {
    let mut se = Session::new(m); generate_in(m, &mut se, prompt, max, s, seed, stop, on_token).0
}
/// The same inside a conversation: only the part of `prompt` that `se` has not seen is read.
/// Returns the new tokens and how many tokens of the prompt were already in mind.
pub fn generate_in(m: &mut Model, se: &mut Session, prompt: &[u32], max: usize, s: &Sampler, seed: u64, stop: &[u32], mut on_token: impl FnMut(u32) -> bool) -> (Vec<u32>, usize) {
    let mut ws = Ws::new(); let mut rng = Rng::new(seed); let kept = shared(&se.ids, prompt);
    se.kv.len = kept; se.ids.truncate(kept);
    let mut out = vec![]; let mut lg = vec![]; let mut hist: Vec<u32> = prompt.to_vec();
    for c in prompt[kept..].chunks(READ) { lg = m.infer(c, &mut se.kv, &mut ws); se.ids.extend(c); }
    if lg.is_empty() { return (out, kept) }
    for _ in 0..max {
        let recent = penalized(&hist, stop);
        let t = s.pick(&mut lg, &recent, &mut rng);
        if stop.contains(&t) { break; }
        out.push(t); hist.push(t);
        if !on_token(t) { break; }
        lg = m.infer(&[t], &mut se.kv, &mut ws); se.ids.push(t);
    }
    (out, kept)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Cfg;
    /// A conversation that goes on must answer exactly like one read again from the start.
    #[test]
    fn a_kept_conversation_answers_like_a_fresh_one() {
        for extra in ["", r#","model_type":"gemma3_text","sliding_window":8,"_sliding_window_pattern":2,"head_dim":16"#] {
            let cfg = Cfg::from_json(&format!(r#"{{"hidden_size":64,"intermediate_size":128,"num_hidden_layers":3,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":97,"max_position_embeddings":2048{extra}}}"#)).unwrap();
            let mut m = Model::random(cfg, 7); let s = Sampler { temperature: 0.7, ..Default::default() }; let mut se = Session::new(&m);
            let mut talk: Vec<u32> = (0..700).map(|i| (i * 31 % 97) as u32).collect(); // longer than one read
            for turn in 0..4 {
                let (a, kept) = generate_in(&mut m, &mut se, &talk, 20, &s, turn, &[], |_| true); let b = generate(&mut m, &talk, 20, &s, turn, &[], |_| true);
                assert_eq!(a, b); if turn > 0 { assert!(kept >= 700, "read again from the start") }
                if turn == 2 { talk.truncate(705) } else { talk.extend(&a) } // an edited question goes back in time
                talk.extend([5, 6, 7, turn as u32]);
            }
            let ids = talk.clone(); let (a, kept) = generate_in(&mut m, &mut se, &ids, 5, &s, 9, &[], |_| true); let (b, again) = generate_in(&mut m, &mut se, &ids, 5, &s, 9, &[], |_| true);
            assert_eq!(a, b); assert!(kept < ids.len() && again == ids.len() - 1);
        }
    }
}
