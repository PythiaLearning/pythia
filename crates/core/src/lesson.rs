//! Learning a handful of corrected answers without forgetting the rest. Every step pairs one answer with
//! everyday conversations on which the model must go on answering as it did (`Rehearsal`), and training
//! ends as soon as every answer is known. The desktop app and the browser both teach through this.
use crate::{chat::{is_chat_jsonl, ChatTemplate, EVERYDAY, LONGER}, tokenizer::Tokenizer, train::{Data, Rehearsal}, util::Rng, Res};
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
    pub everyday: Rehearsal, /** loss on each answer, from the last `measure` */ pub now: Vec<f32> }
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
        Ok(Lessons { x, y, rng: Rng::new(1), n, keep: if light { 2 } else { KEEP }, w, tokens: d.train.len(), everyday, now: vec![f32::INFINITY; n] })
    }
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
        let (mut x, mut y) = (self.x[k * w..(k + 1) * w].to_vec(), self.y[k * w..(k + 1) * w].to_vec()); self.everyday.add(self.keep, w, &mut self.rng, &mut x, &mut y); (x, y)
    }
    /// Learning rate of a step: a short warm-up, then steady.
    pub fn lr(&self, step: usize, lr: f32) -> f32 { lr * ((step + 1) as f32 / 10.0).min(1.0) }
}

/// One text of a step: what is read, what is asked after each token (-1: nothing), and the lesson it is; or the everyday conversation,
/// whose whole answers are in `Course::was`.
pub struct Row { pub x: Vec<u32>, pub y: Vec<i32>, pub of: Option<usize>, pub day: Option<usize> }
struct Text { ids: Vec<u32>, ask: Vec<bool> }
impl Text {
    fn new(tok: &Tokenizer, tpl: &ChatTemplate, messages: &Value, seq: usize) -> Res<Text> { let (mut ids, mut ask) = tpl.encode_conversation(tok, messages, None)?; let k = ids.len().saturating_sub(seq); ids.drain(..k); ask.drain(..k); if !ask.iter().skip(1).any(|a| *a) { return Err("a lesson without an answer".into()) } Ok(Text { ids, ask }) }
    fn row(&self, of: usize) -> Row { let n = self.ids.len(); Row { x: self.ids[..n - 1].to_vec(), y: (1..n).map(|p| if self.ask[p] { self.ids[p] as i32 } else { -1 }).collect(), of: Some(of), day: None } }
}
/// Many lessons at once, on top of what an AI was taught before: a skill. New lessons alone would wipe out the old ones (on
/// Qwen2.5 0.5B one skill is enough to lose four personal lessons of five), so each step also goes over one of those, and over
/// two everyday conversations in which the model must go on saying what it said, at every word and with the same shares: asked for
/// one word drawn from them instead, as `Rehearsal` does, it drifts with each skill. At the end every old lesson is asked again,
/// and those that are gone are learned again.
pub struct Course { texts: Vec<Vec<Text>>, /** the first ones are new, the others were known before */ pub new: usize, /** what is left to learn of each, as last heard */ pub loss: Vec<f32>, first: Vec<f32>, open: Vec<usize>, back: bool, day: Vec<Text>, short: usize, /** what the model answered in each everyday conversation before anything was learned */ pub was: Vec<Vec<Vec<(u32, f32)>>>, rng: Rng, pub round: usize, /** new lessons, old ones and everyday conversations in a step */ pub step: (usize, usize, usize), /** rounds over the new lessons at most */ pub rounds: usize, /** the loss at which a lesson counts as known */ pub enough: f32, /** go over the questions of everyday conversations too, not only the answers */ pub whole: bool, /** how much an everyday conversation counts beside a lesson */ pub pull: f32, /** tokens in the new lessons, one wording each */ pub tokens: usize }
impl Course {
    /// `new` and `old` hold one entry per lesson: the same exchange in one wording or more, each a list of messages ending with the answer.
    pub fn new(tok: &Tokenizer, tpl: &ChatTemplate, new: &[Vec<Value>], old: &[Vec<Value>], seq: usize) -> Res<Course> {
        if new.is_empty() { return Err("there is nothing to learn".into()) }
        let texts = new.iter().chain(old).map(|l| l.iter().map(|m| Text::new(tok, tpl, m, seq)).collect::<Res<Vec<_>>>()).collect::<Res<Vec<_>>>()?;
        let day = EVERYDAY.lines().chain(LONGER.lines()).filter_map(|l| serde_json::from_str::<Value>(l).ok()).map(|v| Text::new(tok, tpl, &v["messages"], 160)).collect::<Res<Vec<_>>>()?; let n = texts.len();
        Ok(Course { tokens: texts[..new.len()].iter().map(|t| t[0].ids.len()).sum(), texts, new: new.len(), loss: (0..n).map(|k| if k < new.len() { f32::INFINITY } else { 0.5 }).collect(), first: vec![0.0; n], open: vec![], back: false, day, short: EVERYDAY.lines().count(), was: vec![], rng: Rng::new(1), round: 0, step: (3, 1, 2), rounds: 14.max(120usize.div_ceil(new.len())), enough: LEARNED, whole: true, pull: 3.0 })
    }
    /// The everyday conversations, one at a time: the model says what it would answer in each before anything is learned.
    pub fn everyday(&self) -> impl Iterator<Item = &[u32]> { self.day.iter().map(|t| &t.ids[..t.ids.len() - 1]) }
    pub fn remember(&mut self, was: Vec<Vec<Vec<(u32, f32)>>>) { assert_eq!(was.len(), self.day.len()); self.was = was }
    fn known(&self, k: usize) -> bool { self.loss[k] < self.enough }
    /// The next step, or None once every round is over or every new lesson is known.
    pub fn next(&mut self) -> Option<Vec<Row>> {
        if self.open.is_empty() {
            let todo = if self.back { self.texts.len() } else { self.new }; if self.round >= self.rounds || self.round > 0 && (0..todo).all(|k| self.known(k)) { return None }
            // what is known comes back one time in four
            self.open = (0..todo).filter(|&k| !self.known(k) || k < self.new && self.rng.uniform() < 0.25).collect(); for i in (1..self.open.len()).rev() { let j = self.rng.below(i + 1); self.open.swap(i, j) } self.round += 1;
        }
        let (n, o, d) = self.step; let k = self.open.len().saturating_sub(n); let mut ks = self.open.split_off(k);
        // among the old ones, those that went furthest come first
        if self.texts.len() > self.new { for _ in 0..o { let w: Vec<f32> = self.loss[self.new..].iter().map(|l| l.min(2.0) + 0.02).collect(); let mut u = self.rng.uniform() as f32 * w.iter().sum::<f32>(); let i = w.iter().position(|w| { u -= w; u <= 0.0 }).unwrap_or(0); ks.push(self.new + i) } }
        let mut rows: Vec<Row> = ks.into_iter().map(|k| { let j = self.rng.below(self.texts[k].len()); self.texts[k][j].row(k) }).collect();
        // a short one, then a longer one: the model is asked for all it would say, at every word
        for k in 0..d { let i = if k % 2 == 0 { self.rng.below(self.short) } else { self.short + self.rng.below(self.day.len() - self.short) }; let t = &self.day[i]; rows.push(Row { x: t.ids[..t.ids.len() - 1].to_vec(), y: (1..t.ids.len()).map(|p| if t.ask[p] || self.whole { 0 } else { -1 }).collect(), of: None, day: Some(i) }) } Some(rows)
    }
    /// The mean loss of a text, as it was before the step.
    pub fn heard(&mut self, r: &Row, loss: f32) { if let Some(k) = r.of { if self.first[k] == 0.0 { self.first[k] = loss.max(0.1) } self.loss[k] = loss } }
    /// Every old lesson, to be asked once the new ones are known.
    pub fn old(&self) -> Vec<Row> { (self.new..self.texts.len()).map(|k| self.texts[k][0].row(k)).collect() }
    /// True if some old lessons went: they are learned again, together with the new ones. Asked once.
    pub fn again(&mut self) -> bool { let gone = !self.back && (self.new..self.texts.len()).any(|k| !self.known(k)); self.back = true; self.open.clear(); if gone { self.round = self.round.min(self.rounds.saturating_sub(4)) } gone }
    /// How many of the new lessons are known, and of the old ones.
    pub fn count(&self) -> (usize, usize) { ((0..self.new).filter(|&k| self.known(k)).count(), (self.new..self.texts.len()).filter(|&k| self.known(k)).count()) }
    /// How many of the old ones it would now answer in other words, or wrong.
    pub fn lost(&self) -> usize { self.loss[self.new..].iter().filter(|l| **l > 0.3).count() }
    /// The loss on the new lessons when they were first heard, and now.
    pub fn level(&self) -> (f32, f32) { let m = |v: &[f32]| v[..self.new].iter().map(|x| if x.is_finite() { *x } else { 0.0 }).sum::<f32>() / self.new as f32; (m(&self.first), m(&self.loss)) }
    /// About how many tokens it takes to read before all of it is known: ten rounds or so, as measured.
    pub fn expected(&self) -> usize {
        fn mean(t: impl Iterator<Item = usize>) -> f32 { let v: Vec<usize> = t.collect(); v.iter().sum::<usize>() as f32 / v.len().max(1) as f32 } let (n, o, d) = self.step; let old = mean(self.texts[self.new..].iter().map(|t| t[0].ids.len()));
        let day = (mean(self.day[..self.short].iter().map(|t| t.ids.len())) + mean(self.day[self.short..].iter().map(|t| t.ids.len()))) / 2.0; (10.0 * (self.tokens as f32 + self.new.div_ceil(n) as f32 * (o as f32 * old + d as f32 * day))) as usize
    }
    /// How far it is, from 0 to 1, on the scale a loss falls on.
    pub fn done(&self) -> f32 { let part = |k: usize| if self.first[k] <= self.enough { (self.first[k] > 0.0) as u8 as f32 } else { ((self.first[k] / self.loss[k].max(self.enough)).ln() / (self.first[k] / self.enough).ln()).clamp(0.0, 1.0) }; (0..self.new).map(part).sum::<f32>() / self.new as f32 }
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
    #[test]
    fn a_course_goes_over_what_was_known_and_learns_again_what_is_gone() {
        let tok = crate::io::load_tokenizer(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../learn/base-3m")).unwrap(); let t = ChatTemplate::new("{% for m in messages %}<|{{ m.role }}|>{{ m.content }}</s>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}", "", "</s>").unwrap();
        let l = |n: usize, w: usize| -> Vec<Value> { (0..w).map(|j| json!([{"role": "user", "content": format!("question {n} wording {j}")}, {"role": "assistant", "content": format!("answer {n}")}])).collect() }; let new: Vec<_> = (0..6).map(|n| l(n, 3)).collect(); let old: Vec<_> = (10..14).map(|n| l(n, 1)).collect();
        assert!(Course::new(&tok, &t, &[], &old, 512).is_err()); let mut c = Course::new(&tok, &t, &new, &old, 512).unwrap(); let n = c.everyday().map(|x| x.len()).collect::<Vec<_>>(); assert_eq!(n.len(), 36); c.remember(n.iter().map(|&n| vec![vec![(7, 1.0)]; n]).collect());
        // a learner that halves what it does not know each time it hears it, and that forgets lesson 9 for good until it is learned again
        let mut left = [2.0f32; 10]; for x in &mut left[6..] { *x = 0.01 } left[9] = 1.0; let (mut steps, mut wordings) = (0, std::collections::HashSet::new());
        loop {
            let Some(rows) = c.next() else { for r in c.old() { let k = r.of.unwrap(); c.heard(&r, left[k]) } if c.again() { assert_eq!(c.count(), (6, 3)); left[9] = 0.9; continue } break };
            steps += 1; assert!(rows.iter().filter(|r| r.of.is_none() && r.day.is_some()).count() == 2 && rows.iter().filter(|r| r.of.is_some_and(|k| k >= 6)).count() >= 1);
            for r in &rows { assert!(r.x.len() == r.y.len() && r.y.iter().any(|y| *y >= 0)); if let Some(k) = r.of { let text = tok.decode(&r.x, false); assert!(k >= 6 || text.contains(&format!("answer {k}")), "{text}"); wordings.insert(text); c.heard(r, left[k]); if k < 6 || c.back { left[k] *= 0.5 } } else { assert!(r.y.iter().all(|y| *y == 0)) } } assert!(steps < 200);
        }
        assert_eq!(c.count(), (6, 4)); assert_eq!(c.done(), 1.0); assert!(wordings.len() > 12, "every wording is heard"); assert!(c.expected() > c.tokens);
        // a very long answer keeps its end
        let long = vec![vec![json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": "word ".repeat(300) + "end"}])]]; let mut c = Course::new(&tok, &t, &long, &[], 64).unwrap(); let n: Vec<usize> = c.everyday().map(|x| x.len()).collect(); c.remember(n.iter().map(|&n| vec![vec![(7, 1.0)]; n]).collect()); let r = c.next().unwrap(); assert!(r[0].x.len() < 64 && tok.decode(&r[0].x, false).contains("end")); assert!(c.old().is_empty() && !c.again());
    }
}
