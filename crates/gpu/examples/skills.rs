//! What a skill changes in the answers of a real model, asked as the app asks: temperature 0, 160 tokens, no instructions.
//!     skills MODEL_DIR DATA.json [more=DIR] [part=0/8] [only=last] [own=1] [show=300]
//! DATA is `tests/data/skills.json`. Each question is asked without any skill, then with: first each skill alone, then all of them
//! together, with those of the folder `more`. When the skills add nothing to a question the model reads the same prompt, so it is asked
//! once. `own=1`: the five lessons of `own` are taught first, as Teach it does, and asked again beside all the skills. Every answer that a
//! skill changed is printed, because the words a right answer must hold do not tell nonsense from sense.
use pythia_core::{chat::ChatTemplate, generate::{generate, Sampler}, io, lesson::Lessons, model::{Model, TARGETS}, skill::Skill, Tokenizer};
use pythia_gpu::teach;
use pythia_read::skill::Deck;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path, time::Instant};

struct Lab { m: Model, tok: Tokenizer, tpl: ChatTemplate, stops: Vec<u32>, /** what was already asked, word for word, and how long the first word took */ said: HashMap<String, (String, f64, usize)> }
impl Lab {
    fn write(&mut self, v: &[Value]) -> (String, f64, usize) {
        let p = self.tpl.render(&json!(v), None, true).unwrap(); if let Some(a) = self.said.get(&p) { return a.clone() } let ids = self.tok.encode(&p, false); let (t, mut first, held) = (Instant::now(), None, self.m.held_back());
        let o = generate(&mut self.m, &ids, 160, &Sampler { temperature: 0.0, top_k: 1, top_p: 1.0, repeat_penalty: held }, 0, &self.stops, |_| { first.get_or_insert_with(|| t.elapsed().as_secs_f64()); true }); let a = (self.tok.decode(&o, true).rsplit("</think>").next().unwrap().trim().to_string(), first.unwrap_or(0.0), ids.len()); self.said.insert(p, a.clone()); a
    }
    /// The answer, what the skills did for it, and the lesson it is said to come from.
    fn ask(&mut self, d: &Deck, q: &str) -> (String, &'static str, f64, usize, String) {
        let v = [json!({"role": "user", "content": q})]; let Some(l) = d.lay_for(&v, false, self.m.n_params() < 1_000_000_000) else { let (a, t, n) = self.write(&v); return (a, "as it is", t, n, String::new()) };
        let (a, t, n) = match &l.word { Some(w) => (w.clone(), 0.0, 0), None => self.write(&l.said) }; let s = d.source(&l.used, q, &a); (a, if l.word.is_some() { "the lesson" } else { "notes" }, t, n, if s.is_null() { String::new() } else { Deck::line(&s) })
    }
}
/// Every one of `has` is in the answer. Three letters or fewer, like "no", have to be a word: they are in "not" and "another" too.
fn right(a: &str, has: &Value) -> bool {
    let a = a.to_lowercase().replace('’', "'"); let word = |x: &str| a.match_indices(x).any(|(i, _)| !a[..i].ends_with(char::is_alphanumeric) && !a[i + x.len()..].starts_with(char::is_alphanumeric));
    has.as_array().unwrap().iter().all(|h| h.as_str().unwrap().to_lowercase().split('|').any(|x| if x.len() < 4 && x.chars().all(char::is_alphabetic) { word(x) } else { a.contains(x) }))
}
type Asks = Vec<(String, Value)>;
fn list(v: &Value) -> Asks { v.as_array().into_iter().flatten().map(|x| (x["q"].as_str().unwrap().to_string(), x["has"].clone())).collect() }

fn main() {
    let a: Vec<String> = std::env::args().collect(); let kv: HashMap<&str, &str> = a[3..].iter().filter_map(|x| x.split_once('=')).collect(); let dir = Path::new(&a[1]); let (m, tok) = io::load_dir_lazy(dir).unwrap(); let tpl = ChatTemplate::from_dir(dir).unwrap().unwrap(); let stops = tpl.stop_tokens(&tok, &m.cfg.eos);
    let mut lab = Lab { m, tok, tpl, stops, said: HashMap::new() }; let d: Value = serde_json::from_slice(&std::fs::read(&a[2]).unwrap()).unwrap(); let show = kv.get("show").map_or(300, |s| s.parse().unwrap()); let (part, of) = kv.get("part").map_or((0, 1), |p| { let (a, b) = p.split_once('/').unwrap(); (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap()) });
    let more = kv.get("more").copied().unwrap_or("skills"); let load = |f: &str| { let p = format!("skills/{f}.skill.json"); let p = if Path::new(&p).exists() { p } else { format!("{more}/{f}.skill.json") }; Skill::read(&std::fs::read(&p).unwrap()).unwrap_or_else(|e| panic!("{p}: {e}")) };
    let mut all: Vec<String> = ["skills", more].iter().flat_map(|d| std::fs::read_dir(d).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string())).filter_map(|f| f.strip_suffix(".skill.json").map(String::from)).collect(); all.sort(); all.dedup(); let every = || Deck::new(all.iter().map(|f| load(f)).collect()); let mine = || Deck::beside(all.iter().map(|f| load(f)).collect(), d["own"].as_array().unwrap().iter().map(|l| (l["q"].as_str().unwrap().into(), l["a"].as_str().unwrap().into())).collect()); let none = Deck::new(vec![]);
    let mut sets: Vec<(String, Deck, Asks)> = vec![];
    if kv.contains_key("own") {
        let rows: Vec<Value> = d["own"].as_array().unwrap().iter().map(|l| json!({"messages": [{"role": "user", "content": l["q"]}, {"role": "assistant", "content": l["a"]}]})).collect(); let mut ls = Lessons::new(&lab.tok, &lab.tpl, &rows, 512, false).unwrap(); lab.m.add_lora(16, 32.0, &TARGETS, 0); lab.m.materialize().unwrap(); lab.m.lora_on = true;
        let r = teach::teach(&mut lab.m, &mut None, &mut ls, 3e-4, false, |_, _| true); println!("taught {} lessons in {:.0} s, {} steps", rows.len(), r.secs, r.steps);
        sets.push(("own lessons, as taught".into(), mine(), list(&d["own"]))); sets.push(("own lessons, in other words".into(), mine(), d["own"].as_array().unwrap().iter().map(|l| (l["again"].as_str().unwrap().into(), l["has"].clone())).collect())); sets.push(("everyday questions, taught AI".into(), mine(), list(&d["day"]))); for s in d["skills"].as_array().unwrap() { sets.push((format!("{} in other words, taught AI", s["file"].as_str().unwrap()), mine(), list(&s["again"]))) }
    } else {
        let one = |v: &Value, tag: &str, sets: &mut Vec<(String, Deck, Asks)>| for s in v["skills"].as_array().into_iter().flatten() { let f = s["file"].as_str().unwrap();
            for (n, l) in [("as written", s["written"].as_object().into_iter().flatten().map(|(q, h)| (q.clone(), h.clone())).collect::<Asks>()), ("in other words", list(&s["again"])), ("neighbours", list(&s["near"]))] { if l.is_empty() { continue } sets.push((format!("{f}, {tag}{n}"), Deck::new(vec![load(f)]), l.clone())); sets.push((format!("{f}, {tag}{n}, with every skill"), every(), l)) } };
        one(&d, "", &mut sets); one(&d["fresh"], "fresh ", &mut sets); one(&d["last"], "last ", &mut sets);
        for (n, v) in [("traps", &d["traps"]), ("beyond the lesson", &d["beyond"]), ("everyday questions", &d["day"]), ("other subjects", &d["far"]), ("fresh traps", &d["fresh"]["traps"]), ("fresh beyond the lesson", &d["fresh"]["beyond"]), ("last beyond the lesson", &d["last"]["beyond"]), ("not in the handbook", &d["unknown"]), ("the exam", &d["exam"])] { let l = list(v); if !l.is_empty() { sets.push((n.into(), Deck::new(vec![load("on-chain-words"), load("pythia-handbook")]), l.clone())); sets.push((format!("{n}, with every skill"), every(), l)) } }
    }
    if let Some(o) = kv.get("only") { sets.retain(|s| s.0.contains(o)) } lab.m.quicken().unwrap(); println!("== {} {:?}, {} threads, every skill: {}", a[1], kv, std::thread::available_parallelism().unwrap(), all.join(", ")); let mut waits: HashMap<&str, (f64, usize, usize)> = HashMap::new();
    for (name, deck, asks) in sets {
        let (mut n, mut was, mut now, mut hows): (usize, usize, usize, HashMap<&str, usize>) = Default::default();
        for (q, has) in asks.iter().enumerate().filter(|(i, _)| i % of == part).map(|x| x.1) {
            let (b, _, t0, n0, _) = lab.ask(&none, q); let (x, how, t, read, src) = lab.ask(&deck, q); let (r0, r1) = (right(&b, has), right(&x, has)); n += 1; was += r0 as usize; now += r1 as usize; *hows.entry(how).or_default() += 1; for (k, t, r) in [("as it is", t0, n0), (how, t, read)] { let w = waits.entry(k).or_default(); w.0 += t; w.1 += r; w.2 += 1 }
            println!("@@ {}", json!({"set": name, "q": q, "how": how, "was": r0, "now": r1, "before": b, "after": if x == b { Value::Null } else { json!(x) }, "src": src, "first": t, "read": read}));
            if x != b && !name.ends_with("with every skill") { let cut = |t: &str| t.replace('\n', " ").chars().take(show).collect::<String>(); println!("  {}{} {q}  [{how}{}]\n      without  {}\n      with     {}", if r0 { '+' } else { '-' }, if r1 { '+' } else { '-' }, if src.is_empty() { String::new() } else { format!("; {src}") }, cut(&b), cut(&x)) }
        }
        println!(">> {name}: {n} questions, right {was} without, {now} with; {hows:?}");
    }
    for (k, (t, r, n)) in waits { println!(">> first word, {k}: {:.2} s, {} tokens read, {n} answers", t / n.max(1) as f64, r / n.max(1)) }
}
