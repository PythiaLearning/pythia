//! Adds skills to a real model one after the other, as the app does, and asks it what it still knows after each one.
//!     skills MODEL_DIR DATA.json [way=go|both|again|sum] [key=value ...]
//! DATA: {"own": [lesson], "skills": [{"name", "lessons": [lesson], "elsewhere": [question]}], "day": [{"q", "has"}], "text": "..."},
//! a lesson being {"q", "a", "also": [...], "again": "the same question in other words, never learned", "has": ["a|b", ...]}.
//! Ways: `go` learns the new lessons on top; `both` goes over the old ones meanwhile; `again` learns everything from the start;
//! `sum` learns each skill apart and adds the adapters up.
use pythia_core::{chat::{ChatTemplate, EVERYDAY}, generate::{generate, Sampler}, io, model::{Grads, Model, Ws, TARGETS}, train::{evaluate, AdamW, Data, Rehearsal}, util::Rng, Tokenizer};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path, time::Instant};

struct Item { ids: Vec<u32>, mask: Vec<bool>, of: usize, main: bool, new: bool }
struct Lab { m: Model, tok: Tokenizer, tpl: ChatTemplate, stops: Vec<u32>, kv: HashMap<String, String>, day: Option<Vec<Vec<(u32, f32)>>> }
fn s(v: &Value) -> &str { v.as_str().unwrap_or("") }
fn has(text: &str, want: &Value) -> bool { let t = text.to_lowercase().replace('’', "'"); want.as_array().is_some_and(|w| w.iter().all(|w| s(w).to_lowercase().split('|').any(|x| t.contains(x)))) }
impl Lab {
    fn num(&self, k: &str, d: f32) -> f32 { self.kv.get(k).map_or(d, |v| v.parse().unwrap()) }
    fn items(&self, lessons: &[Value], from: usize, new: bool) -> Vec<Item> {
        let mut v = vec![]; let also = self.num("also", 1.0) > 0.0;
        for (k, l) in lessons.iter().enumerate() { for (j, q) in std::iter::once(&l["q"]).chain(l["also"].as_array().into_iter().flatten().filter(|_| also)).enumerate() {
            let (ids, mask) = self.tpl.encode_conversation(&self.tok, &json!([{"role": "user", "content": q}, {"role": "assistant", "content": l["a"]}]), None).unwrap(); v.push(Item { ids, mask, of: from + k, main: j == 0, new }) } }
        v
    }
    /// Learns `items`; the new ones first of all, the others as they come by. Returns steps, rounds, seconds, tokens.
    fn learn(&mut self, items: &[Item]) -> (usize, usize, f64, usize) {
        let t0 = Instant::now(); let (kn, ko, ke) = (self.num("new", 3.0) as usize, self.num("old", 1.0) as usize, self.num("day", 2.0) as usize); let (lr, enough, rounds) = (self.num("lr", 3e-4), self.num("enough", 0.05), self.num("rounds", 12.0) as usize);
        self.m.materialize().unwrap(); let mut ws = Ws::new(); let mut rng = Rng::new(1);
        let day = Data::from_chat_jsonl(&self.tok, &self.tpl, EVERYDAY, 0.0).unwrap(); let mut reh = Rehearsal::new(&day, 96);
        // what it would say to everyday questions: as it was at the very start, or as it is now
        if self.day.is_none() || self.num("fresh", 0.0) > 0.0 { let mut was = vec![]; for ids in reh.ids().chunks(4 * 96) { was.extend(self.m.likely(ids, ids.len() / 96, 96, Rehearsal::CHOICES, &mut ws)) } self.day = Some(was) } reh.remember(self.day.clone().unwrap());
        let mut g = Grads::new(&self.m); let mut opt = AdamW::new(&self.m, 0.0); let lessons = items.iter().map(|i| i.of).max().unwrap() + 1; let mut open = vec![true; lessons];
        let (mut step, mut toks, mut round) = (0, 0, 0); let old: Vec<usize> = (0..items.len()).filter(|&i| !items[i].new).collect();
        while round < rounds {
            // one wording of each new lesson per round, those already known one time in four
            let mut order: Vec<usize> = (0..lessons).filter_map(|k| { let w: Vec<usize> = (0..items.len()).filter(|&i| items[i].of == k && items[i].new).collect(); if w.is_empty() || !open[k] && rng.uniform() > 0.25 { None } else { Some(w[rng.below(w.len())]) } }).collect(); for i in (1..order.len()).rev() { order.swap(i, rng.below(i + 1)) }
            for part in order.chunks(kn) {
                let mut rows: Vec<usize> = part.to_vec(); if !old.is_empty() { for _ in 0..ko { rows.push(old[rng.below(old.len())]) } } let w = rows.iter().map(|&i| items[i].ids.len()).max().unwrap().max(if ke > 0 { reh.t } else { 0 });
                let (mut x, mut y) = (vec![], vec![]); for &i in &rows { let it = &items[i]; for p in 0..w { x.push(it.ids.get(p).copied().unwrap_or(0)); y.push(if p + 1 < it.ids.len() && it.mask[p + 1] { it.ids[p + 1] as i32 } else { -1 }) } } reh.add(ke, w, &mut rng, &mut x, &mut y); let b = rows.len() + ke;
                g.zero(); self.m.forward_backward(&x, &y, b, w, &mut ws, Some(&mut g)); opt.step(&mut self.m, &g, lr * ((step + 1) as f32 / 10.0).min(1.0)); step += 1; toks += b * w;
            }
            round += 1; let mut worst = (0f32, 0); let mut left = 0;
            for it in items.iter().filter(|i| i.main && i.new) { let w = it.ids.len(); let y: Vec<i32> = (0..w).map(|p| if p + 1 < w && it.mask[p + 1] { it.ids[p + 1] as i32 } else { -1 }).collect(); let (l, c) = self.m.forward_backward(&it.ids, &y, 1, w, &mut ws, None); let l = (l / c as f64) as f32; open[it.of] = l >= enough; left += open[it.of] as usize; if l > worst.0 { worst = (l, it.of) } }
            println!("    round {round}, step {step}, {:.0} s: {left} lessons left, the worst at {:.3}", t0.elapsed().as_secs_f64(), worst.0); if left == 0 { break }
        }
        (step, round, t0.elapsed().as_secs_f64(), toks)
    }
    fn answer(&mut self, q: &str, max: usize) -> String {
        let ids = self.tok.encode(&self.tpl.render(&json!([{"role": "user", "content": q}]), None, true).unwrap(), false); let held = self.m.held_back();
        let o = generate(&mut self.m, &ids, max, &Sampler { temperature: 0.0, top_k: 1, top_p: 1.0, repeat_penalty: held }, 0, &self.stops, |_| true); self.tok.decode(&o, true).trim().replace('\n', " / ")
    }
    fn ask(&mut self, what: &str, qs: &[(String, Value)], max: usize, show: usize) -> String {
        let mut ok = 0; let mut shown = 0; for (q, want) in qs { let a = self.answer(q, max); let r = has(&a, want); ok += r as usize; if !r && shown < show { shown += 1; println!("      {what} | {q} | wanted {want} | {a}") } } format!("{ok}/{}", qs.len())
    }
    /// What it knows now: its own lessons, those of each skill, asked as learned and in other words, then what any model knows.
    fn know(&mut self, stage: &str, d: &Value, upto: usize) {
        self.m.quicken().unwrap(); let show = self.num("show", 3.0) as usize; let mut line = format!("  >> {stage}:"); let pair = |l: &Value, k: &str| -> Vec<(String, Value)> { l.as_array().unwrap().iter().map(|l| (s(&l[k]).to_string(), l["has"].clone())).collect() };
        line += &format!(" own {} reworded {}", self.ask("own", &pair(&d["own"], "q"), 60, show), self.ask("own reworded", &pair(&d["own"], "again"), 60, show));
        for k in 0..upto { let sk = d["skills"][k].clone(); let max = if sk["elsewhere"].is_array() { 110 } else { 60 }; line += &format!(" | {} {} reworded {}", s(&sk["name"]), self.ask(s(&sk["name"]), &pair(&sk["lessons"], "q"), max, 0), self.ask(&format!("{} reworded", s(&sk["name"])), &pair(&sk["lessons"], "again"), max, show));
            if let Some(e) = sk["elsewhere"].as_array() { let w = sk["lessons"][0]["has"].clone(); let q: Vec<(String, Value)> = e.iter().map(|q| (s(q).to_string(), w.clone())).collect(); line += &format!(" elsewhere {}", self.ask("elsewhere", &q, max, show)); println!("      elsewhere | {} | {}", s(&e[0]), self.answer(s(&e[0]), max)) } }
        let day: Vec<(String, Value)> = d["day"].as_array().unwrap().iter().map(|q| (s(&q["q"]).to_string(), q["has"].clone())).collect(); line += &format!(" | everyday {}", self.ask("everyday", &day, 60, 6));
        let ids = self.tok.encode(s(&d["text"]), true); let mask = vec![true; ids.len()]; line += &format!(" | perplexity {:.2}", evaluate(&self.m, &ids, &mask, 256, 1, &mut Ws::new()).exp()); println!("{line}");
    }
    fn fresh(&mut self) { self.m.remove_lora(); let r = self.num("rank", 16.0) as usize; self.m.add_lora(r, 2.0 * r as f32, &TARGETS, 0); self.m.lora_on = true }
    fn adapter(&self) -> Vec<(Vec<f32>, Vec<f32>)> { self.m.lins().iter().map(|(_, _, l)| (self.m.p[l.la.unwrap()].clone(), self.m.p[l.lb.unwrap()].clone())).collect() }
    /// Several adapters side by side count as their sum.
    fn put(&mut self, all: &[Vec<(Vec<f32>, Vec<f32>)>]) {
        let r = self.num("rank", 16.0) as usize; let n = all.len(); self.m.remove_lora(); self.m.add_lora(r * n, 2.0 * (r * n) as f32, &TARGETS, 0); let ls: Vec<(usize, usize, usize)> = self.m.lins().iter().map(|(_, _, l)| (l.la.unwrap(), l.lb.unwrap(), l.out)).collect();
        for (k, (a, b, out)) in ls.into_iter().enumerate() { self.m.p[a] = all.iter().flat_map(|x| x[k].0.iter().copied()).collect(); let mut v = Vec::with_capacity(out * r * n); for o in 0..out { for x in all { v.extend_from_slice(&x[k].1[o * r..o * r + r]) } } self.m.p[b] = v }
    }
}
fn main() {
    let a: Vec<String> = std::env::args().collect(); let kv: HashMap<String, String> = a[3..].iter().filter_map(|x| x.split_once('=')).map(|(a, b)| (a.into(), b.into())).collect(); let way = kv.get("way").cloned().unwrap_or("both".into());
    let dir = Path::new(&a[1]); let (m, tok) = io::load_dir_lazy(dir).unwrap(); let tpl = ChatTemplate::from_dir(dir).unwrap().unwrap(); let stops = tpl.stop_tokens(&tok, &m.cfg.eos); let d: Value = serde_json::from_slice(&std::fs::read(&a[2]).unwrap()).unwrap();
    let mut l = Lab { m, tok, tpl, stops, kv, day: None }; let skills: Vec<Vec<Value>> = d["skills"].as_array().unwrap().iter().map(|s| s["lessons"].as_array().unwrap().clone()).collect(); let own = d["own"].as_array().unwrap().clone(); let most = (l.num("skills", 9.0) as usize).min(skills.len()); println!("== {} way={way} {:?}, {} threads", a[1], l.kv, std::thread::available_parallelism().unwrap());
    if l.num("base", 0.0) > 0.0 { l.know("as downloaded", &d, most) } if way == "none" { return }
    let mut kept = vec![]; l.fresh(); let i = l.items(&own, 0, true); let r = l.learn(&i); println!("  own lessons: {} steps, {:.0} s", r.0, r.2); l.know("own lessons", &d, 0); if way == "sum" { kept.push(l.adapter()) }
    for k in 0..most {
        let mut old = own.clone(); for s in &skills[..k] { old.extend(s.iter().cloned()) }
        let items = match way.as_str() { "go" => l.items(&skills[k], 0, true), "both" => { let mut i = l.items(&skills[k], 0, true); i.extend(l.items(&old, skills[k].len(), false)); i } "again" => { l.fresh(); old.extend(skills[k].iter().cloned()); l.items(&old, 0, true) } "sum" => { l.fresh(); l.items(&skills[k], 0, true) } _ => panic!("way") };
        let r = l.learn(&items); println!("  skill {}: {} steps, {} rounds, {:.0} s, {:.0} tokens a second", k + 1, r.0, r.1, r.2, r.3 as f64 / r.2); if way == "sum" { kept.push(l.adapter()); let all = kept.clone(); l.put(&all) }
        l.know(&format!("after skill {}", k + 1), &d, k + 1);
    }
}
