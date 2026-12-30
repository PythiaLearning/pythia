//! Learning a handful of corrected answers without forgetting the rest. Every step pairs one answer with
//! everyday conversations on which the model must go on answering as it did (`Rehearsal`), and training
//! ends as soon as every answer is known. The desktop app and the browser both teach through this.
use crate::{chat::{is_chat_jsonl, ChatTemplate, EVERYDAY}, tokenizer::Tokenizer, train::{Data, Rehearsal}, util::Rng, Res};
use serde_json::{json, Value};

/// Loss at which an answer counts as learned, and how many everyday conversations go with each one.
pub const LEARNED: f32 = 0.05;
pub const KEEP: usize = 3;

fn learned(m: &Value) -> bool { m["role"] == "assistant" && m["weight"].as_f64() != Some(0.0) }
/// True if these messages hold an answer to learn: an assistant's turn without "weight": 0.
pub fn teaches(messages: &[Value]) -> bool { messages.iter().any(learned) }

/// The conversations to learn from: those already learned, then the new ones. A chat (told by its
/// "chat" id) that taught something before counts once, as it is today.
pub fn rows<'a>(before: &'a str, now: impl Iterator<Item = &'a str>) -> Vec<Value> {
    let mut rows: Vec<Value> = vec![];
    for t in std::iter::once(before).chain(now.filter(|t| is_chat_jsonl(t))) {
        for v in t.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()) { rows.retain(|r| *r != v && (v["chat"].is_null() || r["chat"] != v["chat"])); rows.push(v) }
    }
    rows
}
/// One text per answer to learn, ending with it.
pub fn one_by_one(rows: &[Value]) -> String {
    rows.iter().flat_map(|r| { let m = r["messages"].as_array().cloned().unwrap_or_default(); (0..m.len()).filter(|&i| learned(&m[i])).map(|i| json!({"messages": m[..=i]}).to_string()).collect::<Vec<_>>() }).collect::<Vec<_>>().join("\n")
}
fn longest(d: &Data) -> usize { d.starts.iter().zip(d.starts.iter().skip(1).chain([&d.train.len()])).map(|(a, b)| b - a).max().unwrap_or(0) }

pub struct Lessons { x: Vec<u32>, y: Vec<i32>, rng: Rng, /** answers to learn */ pub n: usize, /** everyday conversations in a step */ pub keep: usize, /** width of every text, in tokens */ pub w: usize, /** tokens in the lessons */ pub tokens: usize,
    pub everyday: Rehearsal, /** loss on each answer, from the last `measure` */ pub now: Vec<f32>,
    /** what the last `batch` was made of: an answer, and everyday conversations */ pub picked: (usize, Vec<usize>) }
impl Lessons {
    /// `seq` is the most tokens a lesson may take, its end (the answer) kept. `light` goes over half as many
    /// everyday conversations, two per step: for a browser, where every step is slower.
    pub fn new(tok: &Tokenizer, tpl: &ChatTemplate, rows: &[Value], seq: usize, light: bool) -> Res<Lessons> {
        let d = Data::from_chat_jsonl(tok, tpl, &one_by_one(rows), 0.0)?; let n = d.starts.len();
        if n == 0 { return Err("Correct an answer, or keep a good one, first.".into()) }
        let text: String = EVERYDAY.lines().enumerate().filter(|(i, _)| !light || i % 2 == 0).map(|(_, l)| format!("{l}\n")).collect();
        let day = Data::from_chat_jsonl(tok, tpl, &text, 0.0)?; let everyday = Rehearsal::new(&day, longest(&day).clamp(16, 96));
        let w = longest(&d).clamp(16, seq.max(16)).max(everyday.t); let (mut x, mut y) = (vec![], vec![]);
        for (k, &s) in d.starts.iter().enumerate() {
            let end = d.starts.get(k + 1).cloned().unwrap_or(d.train.len()); let from = if end > s + w { end - w } else { s };
            for p in from..from + w { x.push(if p < end { d.train[p] } else { 0 }); y.push(if p + 1 < end && d.train_mask[p + 1] { d.train[p + 1] as i32 } else { -1 }) }
        }
        Ok(Lessons { x, y, rng: Rng::new(1), n, keep: if light { 2 } else { KEEP }, w, tokens: d.train.len(), everyday, now: vec![f32::INFINITY; n], picked: (0, vec![]) })
    }
    /// The answers to learn, one text of width `w` after the other.
    pub fn texts(&self) -> &[u32] { &self.x }
    /// How many steps at most.
    pub fn steps(&self) -> usize { 60 + 20 * self.n.min(20) }
    /// Loss on every answer; `loss` runs one text of width `w` and returns (sum, count).
    pub fn measure(&mut self, mut loss: impl FnMut(&[u32], &[i32], usize) -> (f64, usize)) -> f32 {
        let w = self.w; self.now = (0..self.n).map(|k| { let (s, c) = loss(&self.x[k * w..(k + 1) * w], &self.y[k * w..(k + 1) * w], w); (s / c.max(1) as f64) as f32 }).collect(); self.worst()
    }
    pub fn worst(&self) -> f32 { self.now.iter().cloned().fold(0.0, f32::max) }
    pub fn known(&self) -> bool { self.worst() < LEARNED }
    /// The next step: `keep` + 1 texts of width `w`. Mostly the answers it does not know yet, now and then one it does.
    pub fn batch(&mut self) -> (Vec<u32>, Vec<i32>) {
        let open: Vec<usize> = (0..self.n).filter(|&k| self.now[k] >= LEARNED).collect(); let w = self.w;
        let k = if !open.is_empty() && self.rng.uniform() < 0.8 { open[self.rng.below(open.len())] } else { self.rng.below(self.n) };
        let (mut x, mut y) = (self.x[k * w..(k + 1) * w].to_vec(), self.y[k * w..(k + 1) * w].to_vec()); let day = self.everyday.add(self.keep, w, &mut self.rng, &mut x, &mut y); self.picked = (k, day); (x, y)
    }
    /// Learning rate of a step: a short warm-up, then steady.
    pub fn lr(&self, step: usize, lr: f32) -> f32 { lr * ((step + 1) as f32 / 10.0).min(1.0) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_chat_teaches_once_and_each_answer_is_one_lesson() {
        let row = |id: &str, a: &str| json!({"chat": id, "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": a}, {"role": "user", "content": "r"}, {"role": "assistant", "content": "skip", "weight": 0}, {"role": "user", "content": "s"}, {"role": "assistant", "content": "two", "weight": 1}]}).to_string();
        let now = [row("1", "new"), row("2", "other"), "text".into()];
        let r = rows(&[row("1", "old"), row("3", "kept")].join("\n"), now.iter().map(|s| s.as_str()));
        assert_eq!(r.iter().map(|r| r["messages"][1]["content"].as_str().unwrap()).collect::<Vec<_>>(), ["kept", "new", "other"]);
        let items: Vec<Value> = one_by_one(&r).lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(items.iter().map(|i| i["messages"].as_array().unwrap().len()).collect::<Vec<_>>(), [2, 6, 2, 6, 2, 6]);
        let tok = crate::io::load_tokenizer(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../learn/base-3m")).unwrap();
        let t = ChatTemplate::new("{% for m in messages %}<|{{ m.role }}|>{{ m.content }}</s>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}", "", "</s>").unwrap();
        let mut l = Lessons::new(&tok, &t, &r, 512, false).unwrap(); assert_eq!((l.n, l.everyday.rows), (6, 24)); assert!(!l.known());
        assert_eq!(l.measure(|_, y, w| { assert_eq!(y.len(), w); (y.iter().filter(|y| **y >= 0).count() as f64 * 0.01, y.iter().filter(|y| **y >= 0).count()) }), 0.01); assert!(l.known());
        l.everyday.remember(vec![vec![(7, 1.0)]; l.everyday.ids().len()]); let (x, y) = l.batch(); assert_eq!((x.len(), y.len()), (l.w * (KEEP + 1), l.w * (KEEP + 1)));
    }
}
