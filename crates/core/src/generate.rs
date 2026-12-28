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

/// The tokens the repeat penalty holds back, each as many times as it is held back: those that would go on repeating
/// what was just said. A word may come again, and so may the words of the question or of an answer that was
/// taught: only a run of three tokens or more, already in this same answer (from `from` on), counts as a loop,
/// and the longer the run, the harder it is to go on.
pub fn penalized(hist: &[u32], from: usize, stop: &[u32]) -> Vec<u32> {
    let out = &hist[from.min(hist.len())..]; let n = out.len(); let mut worst: Vec<(u32, usize)> = vec![];
    for i in n.saturating_sub(400).max(3)..n {
        let run = (0..i.min(24)).take_while(|&k| out[i - 1 - k] == out[n - 1 - k]).count(); if run < 3 || stop.contains(&out[i]) { continue }
        match worst.iter_mut().find(|w| w.0 == out[i]) { Some(w) => w.1 = w.1.max(run), None => worst.push((out[i], run)) }
    }
    worst.into_iter().flat_map(|(t, run)| std::iter::repeat_n(t, 3 * (run - 2))).collect()
}

/// Guessing the next tokens from the text itself: where the last few were said before, what came then. The guesses are read together with the
/// word that was just chosen, and one is kept only if the model writes the same, so the answer is the same with or without them.
struct Guess { sure: f32 }
impl Guess {
    /// What a guessed token costs, next to a word read alone: it is worth reading while its chance of being right is higher.
    const COST: f32 = 0.35;
    fn next<'a>(&self, hist: &'a [u32], room: usize) -> &'a [u32] {
        let n = hist.len(); let run = |i: usize| (0..i.min(12)).take_while(|k| hist[i - 1 - k] == hist[n - 1 - k]).count(); // the text before place i, and the text now
        let Some((at, long)) = (1..n).rev().take(1 << 16).filter(|&i| hist[i - 1] == hist[n - 1]).map(|i| (i, run(i))).filter(|x| x.1 >= 2).max_by_key(|x| (x.1, x.0)) else { return &[] };
        // a long run that comes again goes on more often than a short one
        let p = self.sure.powf(3.0 / long as f32).min(0.97); let many = (Self::COST.ln() / p.ln()) as usize; &hist[at..(at + many.min(16).min(room)).min(n)]
    }
    fn learn(&mut self, right: usize, wrong: bool) { for _ in 0..right { self.sure += 0.1 * (0.97 - self.sure) } if wrong { self.sure += 0.1 * (0.2 - self.sure) } }
}

/// How many tokens of a prompt are read at once: a long conversation then never needs one huge attention table.
pub const READ: usize = 512;
/// The same for a model used in place: with more tokens at once each expert has more of them, and comes from the disk once for all.
pub const READ_BIG: usize = 2048;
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
    let mut ws = Ws::new(); let mut rng = Rng::new(seed); let kept = shared(&se.ids, prompt); let kept = se.kv.back(m, kept);
    se.ids.truncate(kept);
    let mut out = vec![]; let mut lg = vec![]; let mut hist: Vec<u32> = prompt.to_vec();
    for c in prompt[kept..].chunks(if m.is_big() { READ_BIG } else { READ }) { lg = m.infer(c, &mut se.kv, &mut ws); se.ids.extend(c); }
    if lg.is_empty() { return (out, kept) } se.kv.keep(m);
    let (v, mut guess, mut ahead) = (m.cfg.vocab, Guess { sure: 0.6 }, std::collections::VecDeque::<u32>::new()); // `ahead`: tokens already read, whose logits follow in `lg`
    let guesses = m.is_big() && m.cfg.net.is_none() && std::env::var_os("PYTHIA_NO_GUESS").is_none();
    for _ in 0..max {
        let recent = penalized(&hist, prompt.len(), stop);
        let t = s.pick(&mut lg[..v], &recent, &mut rng);
        if stop.contains(&t) { break; }
        out.push(t); hist.push(t);
        if !on_token(t) { break; }
        if let Some(g) = ahead.pop_front() { let right = g == t; guess.learn(right as usize, !right); if right { se.ids.push(t); lg.drain(..v); continue } ahead.clear() }
        // forget the guesses that were read for nothing, then read this word, and new guesses with it
        se.kv.back(m, se.ids.len()); if !guesses { lg = m.infer(&[t], &mut se.kv, &mut ws); se.ids.push(t); continue }
        let mut read = vec![t]; read.extend(guess.next(&hist, (max - out.len()).min(m.cfg.max_pos.saturating_sub(hist.len() + 1)))); lg = m.infer_last(&read, &mut se.kv, read.len()); se.ids.push(t); ahead.extend(&read[1..]);
    }
    se.kv.back(m, se.ids.len());
    (out, kept)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Cfg;
    #[test]
    fn only_loops_are_held_back() {
        // a word that comes again, or what the question said, is free
        assert!(penalized(&[1, 2, 3, 4, 1, 2, 3, 4], 4, &[]).is_empty()); assert!(penalized(&[5, 6, 9, 5, 6], 0, &[]).is_empty());
        // the start of a run of three costs a little, a longer one more and more
        assert_eq!(penalized(&[1, 2, 3, 4, 9, 1, 2, 3], 0, &[]), [4; 3]); assert_eq!(penalized(&[7, 1, 2, 3, 4, 5, 8, 1, 2, 3, 4], 0, &[]), [5; 6]); assert_eq!(penalized(&[6, 6, 6, 6, 6], 0, &[]), [6; 6]);
        // an answer can always end
        assert!(penalized(&[1, 2, 3, 0, 9, 1, 2, 3], 0, &[0]).is_empty()); assert!(penalized(&[], 3, &[]).is_empty());
    }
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
