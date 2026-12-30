//! What it takes to teach a real model on a processor, what it learns, and what it keeps of the rest.
//!     lean MODEL_DIR tests/data/skills.json [rest=30] [full=1]
//! The five lessons of `own` are taught as the app does. They are asked again word for word and in other words, and `rest` questions about something
//! else are asked before and after. `full=1`: the weights in full, the older way. PYTHIA_LAST says how many of the last layers learn.
use pythia_core::{chat::ChatTemplate, generate::{generate, Sampler}, io, lesson::Lessons, model::{Model, TARGETS}, Tokenizer};
use pythia_gpu::teach::{self, Now};
use serde_json::{json, Value};
use std::{collections::HashMap, io::Write, path::Path, time::Instant};

fn mem(k: &str) -> f64 { std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find_map(|l| l.strip_prefix(k)?.trim().trim_end_matches(" kB").parse::<f64>().ok())).unwrap_or(0.0) / 1e6 * 1.024 }
fn ask(m: &mut Model, tok: &Tokenizer, tpl: &ChatTemplate, stops: &[u32], q: &str) -> String {
    let ids = tok.encode(&tpl.render(&json!([{"role": "user", "content": q}]), None, true).unwrap(), false); let held = m.held_back();
    let o = generate(m, &ids, 60, &Sampler { temperature: 0.0, top_k: 1, top_p: 1.0, repeat_penalty: held }, 0, stops, |_| true); tok.decode(&o, true).rsplit("</think>").next().unwrap().trim().replace('\n', " ")
}
fn right(a: &str, has: &Value) -> bool { let a = a.to_lowercase(); has.as_array().unwrap().iter().all(|h| h.as_str().unwrap().to_lowercase().split('|').any(|x| a.contains(x))) }

/// The lessons, asked in ways nobody taught. Written before any of them was tried.
const MORE: [(&str, &str); 20] = [("What's my dog's name?", "biscuit"), ("Do you know what I named my dog?", "biscuit"), ("What breed is my dog?", "spaniel"), ("Write one sentence about my dog, with her name.", "biscuit"),
    ("At what time does my bakery open?", "half past six|6:30"), ("Is my bakery open on Mondays?", "no|closed|tuesday"), ("On which days is my bakery open?", "tuesday"), ("A customer asks when my bakery opens. What do I answer?", "half past six|6:30"),
    ("My oven broke down. Who can fix it?", "marta"), ("Who repairs my oven?", "marta"), ("Where is Marta's workshop?", "mill street"), ("Who should I phone about the broken oven?", "marta"),
    ("How do I like my coffee?", "oat"), ("What do I put in my coffee?", "cinnamon|oat"), ("Which milk do I take in my coffee?", "oat"), ("Do I take spice in my coffee?", "cinnamon"),
    ("How should you end my emails?", "night shift"), ("What is my email signature?", "night shift"), ("With what words do you close an email from me?", "night shift"), ("Write the last line of an email in my name.", "night shift")];

fn main() {
    let a: Vec<String> = std::env::args().collect(); let kv: HashMap<&str, &str> = a[3..].iter().filter_map(|x| x.split_once('=')).collect(); let dir = Path::new(&a[1]); let d: Value = serde_json::from_slice(&std::fs::read(&a[2]).unwrap()).unwrap(); let full = kv.contains_key("full");
    let (mut m, tok) = io::load_dir_lazy(dir).unwrap(); let tpl = ChatTemplate::from_dir(dir).unwrap().unwrap(); let stops = tpl.stop_tokens(&tok, &m.cfg.eos); m.quicken().unwrap(); println!("{} weights, {} layers, {}", m.n_params(), m.cfg.layers, m.at_hand().unwrap_or("all of it in memory".into()));
    let own = d["own"].as_array().unwrap().clone(); let n: usize = kv.get("rest").map_or(30, |v| v.parse().unwrap()); let rest: Vec<Value> = d["day"].as_array().unwrap().iter().zip(d["far"].as_array().unwrap().iter().chain(d["traps"].as_array().unwrap())).flat_map(|(a, b)| [a.clone(), b.clone()]).take(n).collect();
    let t = Instant::now(); let before: Vec<String> = rest.iter().map(|q| ask(&mut m, &tok, &tpl, &stops, q["q"].as_str().unwrap())).collect(); let knew = own.iter().filter(|l| right(&ask(&mut m, &tok, &tpl, &stops, l["q"].as_str().unwrap()), &l["has"])).count(); println!("asked {} questions in {:.0} s; it knew {knew} of the {} lessons", n + own.len(), t.elapsed().as_secs_f64(), own.len());
    let rows: Vec<Value> = own.iter().map(|l| json!({"messages": [{"role": "user", "content": l["q"]}, {"role": "assistant", "content": l["a"]}]})).collect(); let mut ls = Lessons::new(&tok, &tpl, &rows, 512, false).unwrap(); println!("{} lessons, {} tokens wide", ls.n, ls.w);
    let t = Instant::now(); if full { m.materialize().unwrap(); m.unquicken() } else { std::env::set_var("PYTHIA_LEAN", "1"); m.settle().unwrap() } m.add_lora(16, 32.0, &TARGETS, 0); println!("ready in {:.1} s, {} weights learn at most", t.elapsed().as_secs_f64(), m.n_trainable()); let (t0, mut most) = (Instant::now(), 0f64);
    let r = teach::teach(&mut m, &mut None, &mut ls, 3e-4, false, |now, _| { most = most.max(mem("RssAnon:")); match now { Now::Read(p) => print!("  read {:.0}% at {:.0} s", p * 100.0, t0.elapsed().as_secs_f64()), Now::Worst { step, loss } => println!("\n  step {step}, {:.0} s: the answer it knows least {loss:.3}", t0.elapsed().as_secs_f64()), Now::Step { step, loss, .. } => print!("  {step}:{loss:.2}") } std::io::stdout().flush().ok(); true });
    println!("TAUGHT in {:.0} s, {} steps, from {:.2} to {:.3}; {:.2} GB of its own memory, {:.2} GB with what it read of the file at most", r.secs, r.steps, r.first, r.last, most, mem("VmHWM:"));
    if full { m.quicken().unwrap() } m.release(); let (mut same, mut reworded) = (0, 0); for l in &own { let (x, y) = (ask(&mut m, &tok, &tpl, &stops, l["q"].as_str().unwrap()), ask(&mut m, &tok, &tpl, &stops, l["again"].as_str().unwrap())); same += right(&x, &l["has"]) as usize; reworded += right(&y, &l["has"]) as usize; println!("  {} -> {x}\n    {} -> {y}", l["q"], l["again"]) }
    let mut known = 0; for (q, has) in MORE { let x = ask(&mut m, &tok, &tpl, &stops, q); let ok = right(&x, &json!([has])); known += ok as usize; println!("    {} {q} -> {}", if ok { "yes" } else { "NO " }, x.chars().take(130).collect::<String>()) }
    let (mut ok, mut then, mut word) = (0, 0, 0); for (q, b) in rest.iter().zip(&before) { let x = ask(&mut m, &tok, &tpl, &stops, q["q"].as_str().unwrap()); ok += right(b, &q["has"]) as usize; then += right(&x, &q["has"]) as usize; word += (x == *b) as usize; if right(b, &q["has"]) != right(&x, &q["has"]) { println!("  CHANGED {}\n    before: {b}\n    after:  {x}", q["q"]) } }
    println!("RESULT lessons {same}/{}, in other words {reworded}/{} and {known}/{}, the rest {ok} then {then} of {n}, {word} word for word", own.len(), own.len(), MORE.len());
}
