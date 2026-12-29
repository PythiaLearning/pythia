//! Asks a real model about real documents, as the app does, and counts the right answers.
//!     answers MODEL_DIR DATA.json [room=900] [n=60] [joined=1] [show=5] [again=2] [gate=1] [alone=1] [talk=0] [whole=0]
//! DATA is in the form of SQuAD. Three kinds of questions: in the document; made to look like it but not in it, when the
//! data has some; and taken from another document, which the model should refuse to answer. `talk=6` asks the first kind
//! one after the other, in conversations of six.
use pythia_core::{chat::ChatTemplate, generate::{generate_in, Sampler, Session}, io, model::Model, Tokenizer};
use pythia_read::{find::fold, shelf::{denies, Room, Shelf}, Block, Doc, Page, Unit};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path, time::Instant};
fn norm(s: &str) -> String { format!(" {} ", fold(s).into_iter().filter(|w| !["the", "a", "an", "le", "la", "les", "l", "un", "une", "des", "du", "de", "d"].contains(&&**w)).collect::<Vec<_>>().join(" ")) }
struct Q { doc: usize, q: String, gold: Vec<String>, no: bool }
struct Ask { m: Model, tok: Tokenizer, tpl: ChatTemplate, stops: Vec<u32>, se: Session, room: Room, read: usize, secs: f64, wrote: usize, wsecs: f64, n: usize }
impl Ask {
    /// The next answer of a conversation, how much of the prompt was new, what was given, and the line under the answer.
    fn next(&mut self, s: &Shelf, ms: &mut Vec<Value>, q: &str) -> (String, String, String) {
        ms.push(json!({"role": "user", "content": q})); let (tok, tpl) = (&self.tok, &self.tpl); let ids = |v: &[Value]| tok.encode(&tpl.render(&json!(v), None, true).unwrap(), false); let r = s.ready(ms, 0, self.room, 8000, &|t| tok.encode(t, false).len(), &|v| ids(v).len()); let p = ids(&r.said);
        let t = Instant::now(); let mut first = None; let (out, kept) = generate_in(&mut self.m, &mut self.se, &p, 100, &Sampler { temperature: 0.0, top_k: 1, top_p: 1.0, repeat_penalty: 1.01 }, 0, &self.stops, |_| { first.get_or_insert_with(|| t.elapsed().as_secs_f64()); true });
        let f = first.unwrap_or(0.0); self.read += p.len() - kept; self.secs += f; self.wrote += out.len(); self.wsecs += t.elapsed().as_secs_f64() - f; self.n += 1; let o = self.tok.decode(&out, true).trim().to_string(); let src = s.source(&r.turns, &o, r.part); ms.last_mut().unwrap()["given"] = json!(r.turns.last().unwrap().given); ms.push(json!({"role": "assistant", "content": o})); (o, r.said.last().unwrap()["content"].as_str().unwrap().into(), if src.2.is_empty() { src.0 } else { format!("{} | made up {:?}", src.0, src.2) })
    }
}
fn main() {
    let a: Vec<String> = std::env::args().collect(); let kv: HashMap<&str, &str> = a[3..].iter().filter_map(|x| x.split_once('=')).collect(); let num = |k: &str, d: usize| kv.get(k).map_or(d, |v| v.parse().unwrap()); let (n, joined, show, talk) = (num("n", 60), num("joined", 1), num("show", 4), num("talk", 0)); let room = num("room", 900);
    let dir = Path::new(&a[1]); let (mut m, tok) = io::load_dir_lazy(dir).unwrap(); m.quicken().unwrap(); let tpl = ChatTemplate::from_dir(dir).unwrap().unwrap(); let stops = tpl.stop_tokens(&tok, &m.cfg.eos); let se = Session::new(&m); let mut ask = Ask { m, tok, tpl, stops, se, room: Room { some: room, whole: num("whole", room), most: 9000 }, read: 0, secs: 0.0, wrote: 0, wsecs: 0.0, n: 0 };
    let v: Value = serde_json::from_slice(&std::fs::read(&a[2]).unwrap()).unwrap(); let clean = |s: &str| s.lines().map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join("\n"); let mut qs: Vec<Q> = vec![]; let mut docs: Vec<Shelf> = vec![];
    for (d, g) in v["data"].as_array().unwrap().chunks(joined).enumerate() {
        let ps = || g.iter().flat_map(|a| a["paragraphs"].as_array().unwrap()); let blocks = ps().map(|p| { let t = clean(p["context"].as_str().unwrap()); Block { head: p["head"].as_u64().unwrap_or(0) as u8, table: t.contains(" | "), text: t } }).collect(); let name = format!("{}.pdf", g[0]["title"].as_str().filter(|t| !t.is_empty()).unwrap_or("document"));
        let mut s = Shelf::of(vec![(1, Doc { name, unit: Unit::None, pages: vec![Page { name: String::new(), blocks }], note: String::new() })]); s.again = num("again", 2); s.gate = num("gate", 1) > 0; s.alone = num("alone", 1) > 0; docs.push(s);
        for q in ps().flat_map(|p| p["qas"].as_array().unwrap()) { let no = q["is_impossible"] == true; let gold: Vec<String> = q["answers"].as_array().into_iter().flatten().filter_map(|a| a["text"].as_str().map(String::from)).collect(); if no || !gold.is_empty() { qs.push(Q { doc: d, q: q["question"].as_str().unwrap().into(), gold, no }) } }
    }
    let every = |v: Vec<usize>, n: usize| -> Vec<usize> { let k = (v.len() / n.max(1)).max(1); v.into_iter().skip(num("from", 7) % k).step_by(k).take(n).collect() }; let yes = every((0..qs.len()).filter(|i| !qs[*i].no).collect(), n); let no = every((0..qs.len()).filter(|i| qs[*i].no).collect(), n / 2); let short = |s: &str, k: usize| s.chars().take(k).collect::<String>(); let pc = |a: usize, b: usize| (100.0 * a as f32 / b.max(1) as f32).round();
    if talk > 0 {
        let mut hits = vec![0; talk]; for g in yes.chunks(talk) { let mut ms = vec![]; for (j, i) in g.iter().enumerate() { let q = &qs[*i]; if j == 1 { ask.read = ask.read.max(1) } let was = (ask.read, ask.secs, ask.n); let (o, _, src) = ask.next(&docs[q.doc], &mut ms, &q.q); if j == 0 { (ask.read, ask.secs, ask.n) = was } let ok = q.gold.iter().any(|g| norm(&o).contains(&norm(g))); hits[j] += ok as usize; if !ok && shown(&mut 0, show) { println!("  {j} {} | {:?} | {:?} | {src}", q.q, q.gold[0], short(&o, 150)) } } }
        println!("TALK, six questions in a row, again={} alone={}: right {}% {hits:?}; after the first question, {} tokens and {:.1} s each", num("again", 2), num("alone", 1), pc(hits.iter().sum(), yes.len()), ask.read / ask.n.max(1), ask.secs / ask.n.max(1) as f64); return
    }
    let (mut right, mut there, mut refused, mut k) = (0, 0, 0, 0);
    for i in &yes { let q = &qs[*i]; let (o, t, src) = ask.next(&docs[q.doc], &mut vec![], &q.q); let had = q.gold.iter().any(|g| norm(&t).contains(&norm(g))); let ok = q.gold.iter().any(|g| norm(&o).contains(&norm(g))); there += had as usize; right += ok as usize; if !ok { refused += denies(&o) as usize; if shown(&mut k, show) { println!("  Q {} | {:?} | given {had} | {:?} | {src}", q.q, q.gold[0], short(&o, 150)) } } }
    println!("IN IT: {} questions, the answer was given to the model {}%, right {}%, says it is not there {}%, wrong or in other words {}%", yes.len(), pc(there, yes.len()), pc(right, yes.len()), pc(refused, yes.len()), pc(yes.len() - right - refused, yes.len()));
    if !no.is_empty() { let (mut s, mut k) = (0, 0); for i in &no { let q = &qs[*i]; let (o, _, src) = ask.next(&docs[q.doc], &mut vec![], &q.q); if denies(&o) { s += 1 } else if shown(&mut k, show) { println!("  TRICK {} | {:?} | {src}", q.q, short(&o, 150)) } } println!("LOOKS LIKE IT BUT IS NOT: {} questions, says it is not there {}%", no.len(), pc(s, no.len())) }
    if docs.len() > 1 { let v: Vec<&usize> = yes.iter().step_by(2).collect(); let (mut s, mut k) = (0, 0); for i in &v { let q = &qs[**i]; let d = &docs[(q.doc + docs.len() / 2) % docs.len()]; let (o, _, src) = ask.next(d, &mut vec![], &q.q); if denies(&o) { s += 1 } else if shown(&mut k, show) { println!("  OTHER {} | {:?} | {src}", q.q, short(&o, 150)) } } println!("OF ANOTHER DOCUMENT: {} questions, says it is not there {}%", v.len(), pc(s, v.len())) }
    println!("READ {:.0} tokens a second, WROTE {:.1}, first word after {:.1} s, {} threads", ask.read as f64 / ask.secs, ask.wrote as f64 / ask.wsecs, ask.secs / ask.n as f64, std::thread::available_parallelism().unwrap());
}
fn shown(k: &mut usize, most: usize) -> bool { *k += 1; *k <= most }
