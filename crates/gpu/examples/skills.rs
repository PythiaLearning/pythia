//! Adds skills to a real model one after the other, as the app does, and asks it what it still knows after each one.
//!     skills MODEL_DIR DATA.json [way=both|go|again] [key=value ...]
//! DATA: {"own": [lesson], "skills": [{"name", "lessons": [lesson], "elsewhere": [question]}], "day": [{"q", "has"}], "text": "..."},
//! a lesson being {"q", "a", "also": [...], "again": "the same question in other words, never learned", "has": ["a|b", ...]}.
//! Ways: `both` learns the new lessons and goes over the old ones meanwhile, which is what Pythia does; `go` learns the new ones
//! alone; `again` learns everything from the start.
use pythia_core::{chat::ChatTemplate, generate::{generate, Sampler}, io, lesson::Course, model::{Model, Ws, TARGETS}, train::evaluate, Tokenizer};
use pythia_gpu::{teach::{rate, study}, GpuModel, WFmt};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path, time::Instant};

struct Lab { m: Model, gm: Option<GpuModel>, tok: Tokenizer, tpl: ChatTemplate, stops: Vec<u32>, kv: HashMap<String, String>, /** its own answers to long questions, before anything */ mine: Vec<(Vec<u32>, Vec<i32>)> }
fn s(v: &Value) -> &str { v.as_str().unwrap_or("") }
fn has(text: &str, want: &Value) -> bool { let t = text.to_lowercase().replace('’', "'"); want.as_array().is_some_and(|w| w.iter().all(|w| s(w).to_lowercase().split('|').any(|x| t.contains(x)))) }
const LONG: [&str; 8] = ["Write a short story about a lighthouse.", "Give me a plan for a week of vegetarian dinners.", "How does a car engine work?", "Write a polite letter to my landlord about a leaking tap.", "What are the pros and cons of working from home?", "Explain the causes of the First World War.", "Write a Python function that counts the words in a file, and explain it.", "Tell me about the city of Lisbon."];
impl Lab {
    fn num(&self, k: &str, d: f32) -> f32 { self.kv.get(k).map_or(d, |v| v.parse().unwrap()) }
    /// A lesson as one conversation per wording.
    fn said(&self, l: &Value) -> Vec<Value> { let also = self.num("also", 1.0) > 0.0; std::iter::once(&l["q"]).chain(l["also"].as_array().into_iter().flatten().filter(|_| also)).map(|q| json!([{"role": "user", "content": q}, {"role": "assistant", "content": l["a"]}])).collect() }
    fn learn(&mut self, what: &str, new: &[Value], old: &[Value]) {
        let v = |l: &[Value]| l.iter().map(|l| self.said(l)).collect::<Vec<_>>(); let mut c = Course::new(&self.tok, &self.tpl, &v(new), &v(old), 512).unwrap(); c.step = (self.num("new", 3.0) as usize, self.num("old", 1.0) as usize, self.num("day", 2.0) as usize); c.rounds = self.num("rounds", c.rounds as f32) as usize; c.enough = self.num("enough", c.enough); c.whole = self.num("whole", 1.0) > 0.0; c.pull = self.num("pull", c.pull);
        self.m.materialize().unwrap(); if self.num("gpu", 0.0) > 0.0 { self.gm = Some(GpuModel::new(&mut self.m, WFmt::F16).unwrap()) } let (mut said, lr) = (0.0, self.num("lr", rate(self.m.n_params()))); let guess = c.expected(); let r = study(&mut self.m, &mut self.gm, &mut c, lr, |n, d, t| { if d > said + 0.1 { said = d; println!("    {:.0}% after {n} steps, {t:.0} s", d * 100.0) } true }); self.gm = None;
        let k = c.count(); println!("  {what}: {} steps, {} rounds, {:.0} s, {:.0} tokens a second, {} tokens read, {guess} foreseen; known {}/{} new, {}/{} old, {} lost", r.steps, r.rounds, r.secs, r.tokens as f64 / r.secs, r.tokens, k.0, new.len(), k.1, old.len(), c.lost());
    }
    fn answer(&mut self, q: &str, max: usize) -> String { let ids = self.prompt(q); let o = self.write(&ids, max); self.tok.decode(&o, true).trim().replace('\n', " / ") }
    fn prompt(&self, q: &str) -> Vec<u32> { self.tok.encode(&self.tpl.render(&json!([{"role": "user", "content": q}]), None, true).unwrap(), false) }
    fn write(&mut self, ids: &[u32], max: usize) -> Vec<u32> { let held = self.m.held_back(); generate(&mut self.m, ids, max, &Sampler { temperature: 0.0, top_k: 1, top_p: 1.0, repeat_penalty: held }, 0, &self.stops, |_| true) }
    fn ask(&mut self, what: &str, qs: &[(String, Value)], max: usize, show: usize) -> String {
        let mut ok = 0; let mut shown = 0; for (q, want) in qs { let a = self.answer(q, max); let r = has(&a, want); ok += r as usize; if !r && shown < show { shown += 1; println!("      {what} | {q} | wanted {want} | {a}") } } format!("{ok}/{}", qs.len())
    }
    /// What it knows now: its own lessons, those of each skill, asked as learned and in other words; what any model knows; and how far
    /// it went from its own way of writing long answers.
    fn know(&mut self, stage: &str, d: &Value, upto: usize) {
        let t = Instant::now(); self.m.quicken().unwrap(); let show = self.num("show", 3.0) as usize; let mut line = format!("  >> {stage}:"); let pair = |l: &Value, k: &str| -> Vec<(String, Value)> { l.as_array().unwrap().iter().map(|l| (s(&l[k]).to_string(), l["has"].clone())).collect() };
        if self.mine.is_empty() { for q in LONG { let p = self.prompt(q); let a = self.write(&p, 160); let ids: Vec<u32> = p.iter().chain(&a).copied().collect(); let y = (1..ids.len()).map(|i| if i >= p.len() { ids[i] as i32 } else { -1 }).collect(); self.mine.push((ids[..ids.len() - 1].to_vec(), y)) } }
        line += &format!(" own {} reworded {}", self.ask("own", &pair(&d["own"], "q"), 60, show), self.ask("own reworded", &pair(&d["own"], "again"), 60, show));
        for k in 0..upto { let sk = d["skills"][k].clone(); let max = if sk["elsewhere"].is_array() { 110 } else { 60 }; line += &format!(" | {} {} reworded {}", s(&sk["name"]), self.ask(s(&sk["name"]), &pair(&sk["lessons"], "q"), max, 0), self.ask(&format!("{} reworded", s(&sk["name"])), &pair(&sk["lessons"], "again"), max, show));
            if let Some(e) = sk["elsewhere"].as_array() { let w = sk["lessons"][0]["has"].clone(); let q: Vec<(String, Value)> = e.iter().map(|q| (s(q).to_string(), w.clone())).collect(); line += &format!(" elsewhere {}", self.ask("elsewhere", &q, max, show)); println!("      elsewhere | {} | {}", s(&e[0]), self.answer(s(&e[0]), max)) } }
        let day: Vec<(String, Value)> = d["day"].as_array().unwrap().iter().map(|q| (s(&q["q"]).to_string(), q["has"].clone())).collect(); line += &format!(" | everyday {}", self.ask("everyday", &day, 60, show * 2)); if show > 0 { println!("      long | {} | {}", LONG[0], self.answer(LONG[0], 120)) }
        let mut ws = Ws::new(); let (mut a, mut n) = (0.0, 0); for (x, y) in &self.mine { let (l, c) = self.m.forward_backward(x, y, 1, x.len(), &mut ws, None); a += l; n += c } let ids = self.tok.encode(s(&d["text"]), true); let mask = vec![true; ids.len()];
        line += &format!(" | its own long answers {:.2} | perplexity {:.1} | asked in {:.0} s", a / n as f64, evaluate(&self.m, &ids, &mask, 256, 1, &mut ws).exp(), t.elapsed().as_secs_f64()); println!("{line}");
    }
    fn fresh(&mut self) { self.m.remove_lora(); let r = self.num("rank", 16.0) as usize; self.m.add_lora(r, 2.0 * r as f32, &TARGETS, 0); self.m.lora_on = true }
}
fn main() {
    let a: Vec<String> = std::env::args().collect(); let kv: HashMap<String, String> = a[3..].iter().filter_map(|x| x.split_once('=')).map(|(a, b)| (a.into(), b.into())).collect(); let way = kv.get("way").cloned().unwrap_or("both".into());
    let dir = Path::new(&a[1]); let (m, tok) = io::load_dir_lazy(dir).unwrap(); let tpl = ChatTemplate::from_dir(dir).unwrap().unwrap(); let stops = tpl.stop_tokens(&tok, &m.cfg.eos); let mut d: Value = serde_json::from_slice(&std::fs::read(&a[2]).unwrap()).unwrap();
    // only=chess,teacher: these skills, in this order
    if let Some(o) = kv.get("only") { let all = d["skills"].as_array().unwrap().clone(); d["skills"] = o.split(',').map(|n| all.iter().find(|s| s["name"] == n).unwrap().clone()).collect() }
    let mut l = Lab { m, gm: None, tok, tpl, stops, kv, mine: vec![] }; let skills: Vec<Vec<Value>> = d["skills"].as_array().unwrap().iter().map(|s| s["lessons"].as_array().unwrap().clone()).collect(); let own = d["own"].as_array().unwrap().clone(); println!("== {} {:?}, {} threads", a[1], l.kv, std::thread::available_parallelism().unwrap());
    l.know("as downloaded", &d, if l.num("base", 0.0) > 0.0 { skills.len() } else { 0 }); if way == "none" { return } l.fresh(); l.learn("own lessons", &own, &[]); l.know("own lessons", &d, 0);
    for k in 0..skills.len() {
        let mut old = own.clone(); for s in &skills[..k] { old.extend(s.iter().cloned()) } let what = format!("skill {}", k + 1);
        match way.as_str() { "go" => l.learn(&what, &skills[k], &[]), "both" => l.learn(&what, &skills[k], &old), "again" => { l.fresh(); old.extend(skills[k].iter().cloned()); l.learn(&what, &old, &[]) } _ => panic!("way") } l.know(&format!("after skill {}", k + 1), &d, k + 1);
    }
}
