//! `pythia skill`: read a skill, teach it to an AI of this computer, take it out, or make one from what an AI was taught.
use crate::{brain::{self, Compute, Kind, Open}, die, ok, Args};
use pythia_core::{generate::{generate, Sampler}, lesson::Course, skill::{self, Book, Lesson, Skill, Test}, Res};
use pythia_gpu::{pc::time, teach, WFmt};
use serde_json::{json, Value};
use std::{fs, io::{IsTerminal, Read, Write}, path::{Path, PathBuf}, sync::{atomic::AtomicBool, mpsc::channel}, time::Duration};

fn fetch(url: &str) -> Res<Vec<u8>> {
    let r = ureq::AgentBuilder::new().redirects(0).timeout(Duration::from_secs(12)).build().get(url).call().map_err(|e| match e { ureq::Error::Status(404, _) => "there is no file at this link".to_string(), _ => "GitHub cannot be reached. Check the connection, or give the skill as a file".into() })?;
    if r.status() != 200 { return Err("there is no file at this link".into()) } let mut b = vec![]; r.into_reader().take(skill::BYTES as u64 + 1).read_to_end(&mut b).map_err(|e| e.to_string())?; Ok(b)
}
fn shelf() -> Vec<Value> { let l = fetch(&format!("{}index.json", skill::SHELF)).ok().map(|b| skill::cards(&String::from_utf8_lossy(&b))).unwrap_or_default(); if l.is_empty() { skill::cards(skill::INDEX) } else { l } }
/// One of ours by its name, a file, or a link to GitHub.
fn get(a: &str) -> Res<Skill> {
    if a.starts_with("http") { return Skill::read(&fetch(&skill::link(a)?)?) }
    if Path::new(a).is_file() { let mut b = vec![]; fs::File::open(a).map_err(|e| format!("{a}: {e}"))?.take(skill::BYTES as u64 + 1).read_to_end(&mut b).map_err(|e| e.to_string())?; return Skill::read(&b) }
    let slug = a.to_lowercase().trim_end_matches(".skill.json").replace(' ', "-"); let f = format!("{slug}.skill.json"); let mine = || skill::OURS.iter().find(|o| o.0 == f).map(|o| Skill::read(o.1.replace('\r', "").as_bytes()));
    let known = skill::OURS.iter().any(|o| o.0 == f) || shelf().iter().any(|c| c["file"] == f.as_str()); if !known { return Err(format!("{a} is no file here, and none of our skills: see pythia skill list")) }
    match fetch(&format!("{}{f}", skill::SHELF)).and_then(|b| Skill::read(&b)) { Ok(s) => Ok(s), Err(e) => mine().unwrap_or(Err(e)) }
}
fn some(n: usize) -> String { format!("{n} lesson{}", if n == 1 { "" } else { "s" }) }
/// All of it, as it will be learned.
fn show(s: &Skill) {
    println!("{}{}, {}\n{}\n", s.name, if s.by.is_empty() { String::new() } else { format!(" by {}", s.by) }, some(s.lessons.len()), s.about);
    for (i, l) in s.lessons.iter().enumerate() { println!("{:>3}. {}\n     {}", i + 1, l.q, l.a.replace('\n', "\n     ")); if !l.also.is_empty() { println!("     also asked: {}", l.also.join(" ")) } }
    if !s.tests.is_empty() { println!("\nTest questions, never learned"); for t in &s.tests { println!("   - {}", t.q) } } if !s.sources.is_empty() { println!("\nWhere it comes from"); for t in &s.sources { println!("   - {t}") } } flags(s);
}
fn flags(s: &Skill) { let f = s.flags(); if f.is_empty() { return } println!("\nLook at this twice"); for (i, w) in f { println!("   - {w}, {}", i.map_or("outside the lessons".into(), |i| format!("in lesson {}", i + 1))) } }
fn sure(a: &Args, q: &str) -> bool { if a.has("yes") { return true } if !std::io::stdin().is_terminal() { die("nobody is here to answer: add --yes once you have read the skill") } print!("{q} [y/N] "); std::io::stdout().flush().ok(); let mut l = String::new(); std::io::stdin().read_line(&mut l).ok(); matches!(l.trim(), "y" | "Y" | "yes" | "oui" | "o") }
fn open(a: &Args) -> (Open, Compute) {
    let c = brain::from_arg(a.p(2, "AI")); let comp = Compute { gpu: if a.has("cpu") { Some(false) } else if a.has("gpu") { Some(true) } else { None }, fmt: a.s("weights").and_then(WFmt::parse) }; if c.kind == Kind::Get { eprintln!("getting {} first", c.name) }
    let (tell, _keep) = channel(); (ok(brain::open(&c, comp, &AtomicBool::new(false), &tell)), comp)
}
fn answer(o: &mut Open, q: &str) -> Res<String> {
    let t = o.tpl.as_ref().ok_or("this model only continues text")?; let ids = o.tok.encode(&t.render(&json!([{"role": "user", "content": q}]), None, true)?, false); let stops = t.stop_tokens(&o.tok, &o.m.cfg.eos); let s = Sampler { temperature: 0.0, top_k: 1, top_p: 1.0, repeat_penalty: o.m.held_back() };
    let out = match o.gm.as_mut() { Some(g) => { g.lora_on = o.m.lora_r > 0; g.generate(&ids, 160, &s, 0, &stops, |_| true) } None => { o.m.quicken()?; o.m.lora_on = o.m.lora_r > 0; generate(&mut o.m, &ids, 160, &s, 0, &stops, |_| true) } }; Ok(o.tok.decode(&out, true).rsplit("</think>").next().unwrap_or("").trim().replace('\n', " "))
}
/// How far it is, on one line that is written again. Ctrl-C leaves everything as it was: nothing is saved before the end.
fn bar(n: usize, done: f32, secs: f64) -> bool { let tty = std::io::stderr().is_terminal(); if tty { let k = (done * 30.0) as usize; eprint!("\r  {}{}  {:>3.0}%{}   ", "■".repeat(k), "·".repeat(30 - k.min(30)), done * 100.0, if done > 0.08 && secs > 5.0 { format!("  about {} left", time(secs / done as f64 * (1.0 - done as f64))) } else { String::new() }) } else if n == 0 && secs == 0.0 { eprint!(".") } true }

pub fn skill(a: &Args) {
    match a.pos.get(1).map(|s| s.as_str()) {
        Some("list") | None => {
            if a.pos.get(2).is_some() { let c = brain::from_arg(&a.pos[2]); let b = Book::read(Some(&c.dir)); if b.skills.is_empty() { println!("{} has no skill", c.name) } for s in b.skills { println!("{:<24} {}{}", s.name, some(s.lessons.len()), if s.by.is_empty() { String::new() } else { format!(", by {}", s.by) }) } return }
            for c in shelf() { println!("{:<24} {}\n{:<24} {} lessons, by {}", c["file"].as_str().unwrap_or("").trim_end_matches(".skill.json"), c["about"].as_str().unwrap_or(""), "", c["lessons"], c["by"].as_str().unwrap_or("")) } println!("\nRead one: pythia skill show chess-openings");
        }
        Some("show") => show(&ok(get(a.p(2, "skill")))),
        Some("add") => add(a),
        Some("remove") => remove(a),
        Some("make") => make(a),
        Some(x) => die(&format!("pythia skill {x}? It is list, show, add, remove or make")),
    }
}
fn add(a: &Args) {
    let s = ok(get(a.p(3, "skill"))); show(&s); println!(); let (mut o, comp) = open(a); let name = o.card().name; ok(o.m.can_learn()); let mut b = Book::read(o.run.as_deref()); b.remove(&s.name); let old = b.said(); b.add(s.clone());
    let t = o.tpl.as_ref().unwrap_or_else(|| die("this model only continues text: pick one that ends in Instruct or it")); let c = ok(Course::new(&o.tok, t, &s.said(), &old, 512.min(o.m.cfg.max_pos))); let (p, k) = brain::pace(&o); let (v, known) = teach::pace(&p, &k, o.m.n_params(), o.gm.is_some());
    if !sure(a, &format!("Teach it to {name}? {} {} on this computer{}.", if known { "About" } else { "Around" }, time(c.expected() as f64 / v), if known { "" } else { ", at a guess" })) { return }
    let asks = s.asks(); let was: Vec<String> = asks.iter().map(|t| ok(answer(&mut o, &t.q))).collect(); let title = brain::next(&o); let from = o.run.clone(); let r = ok(ok(brain::study(&mut o, &s.said(), &old, &b, title.clone(), false, comp, &mut bar)).ok_or("stopped".into())); eprintln!();
    let now: Vec<String> = asks.iter().map(|t| ok(answer(&mut o, &t.q))).collect(); let right = |v: &[String]| asks.iter().zip(v).filter(|(t, a)| t.right(a) == Some(true)).count();
    for ((t, x), y) in asks.iter().zip(&was).zip(&now) { println!("\n{}\n  before  {x}\n  now     {y}", t.q) } println!("\nLearned in {}.{}", time(r.secs), if asks.iter().any(|t| !t.has.is_empty()) { format!(" It had {} of {} right before, and has {} now.", right(&was), asks.len(), right(&now)) } else { String::new() }); if r.kept < old.len() { println!("It answers {} of the {} things it knew before less well now.", old.len() - r.kept, old.len()) }
    if !a.has("yes") && !sure(a, "Keep it?") { let d = o.run.take().unwrap(); fs::remove_dir_all(&d).ok(); println!("{name} is as it was."); return }
    println!("Kept as \"{title}\", in {}\nTalk to it: pythia, then pick it. {}", o.run.as_ref().unwrap().display(), if from.is_some() { format!("\"{name}\" is still there too.") } else { String::new() });
}
fn remove(a: &Args) {
    let name = a.p(3, "name of the skill"); let c = brain::from_arg(a.p(2, "AI")); if c.kind != Kind::Trained { die("this AI has no skill") } let mut b = Book::read(Some(&c.dir)); let name = b.skills.iter().map(|s| s.name.clone()).find(|n| n.eq_ignore_ascii_case(name) || n.to_lowercase().replace(' ', "-") == name.to_lowercase()).unwrap_or_else(|| die(&format!("{} does not have {name}", c.name))); b.remove(&name);
    let old = ok(skill::before(&c.dir, &name)); let had = Book::read(old.as_deref()); let new = b.since(&had).said(); if !sure(a, &format!("Take {name} out of {}? It goes back to before it{}.", c.name, if new.is_empty() { String::new() } else { format!(", and learns again what came after: {}", some(new.len())) })) { return }
    if new.is_empty() {
        // nothing came after it: this is the version from before, under the name it has now
        let Some(o) = old else { println!("That is the model as it was downloaded: there is nothing else in {}.", c.name); return }; let out = brain::new_run(&brain::read_json(&o.join("adapter_config.json"))["base_model_name_or_path"].as_str().unwrap_or("mine").to_string()); ok(fs::create_dir_all(&out).map_err(|e| e.to_string())); for f in ["adapter_config.json", "adapter_model.safetensors"] { ok(fs::copy(o.join(f), out.join(f)).map_err(|e| format!("{f}: {e}"))); } ok(b.write(&out));
        let mut log = brain::read_json(&o.join("train_log.json")); if !log.is_object() { log = json!({}) } log["title"] = json!(c.name); ok(fs::write(out.join("train_log.json"), serde_json::to_string_pretty(&log).unwrap()).map_err(|e| e.to_string())); println!("{} no longer has {name}: {}", c.name, out.display()); return
    }
    let mut from = c.clone(); match &old { Some(d) => from.dir = d.clone(), None => { from.dir = ok(brain::base_of(&c.dir)); from.kind = Kind::Here } } let comp = Compute { gpu: if a.has("cpu") { Some(false) } else if a.has("gpu") { Some(true) } else { None }, fmt: a.s("weights").and_then(WFmt::parse) };
    let (tell, _keep) = channel(); let mut o = ok(brain::open(&from, comp, &AtomicBool::new(false), &tell)); let r = ok(ok(brain::study(&mut o, &new, &had.said(), &b, c.name.clone(), false, comp, &mut bar)).ok_or("stopped".into())); eprintln!(); println!("{} no longer has {name}. Learned again in {}: {}", c.name, time(r.secs), o.run.unwrap().display());
}
fn make(a: &Args) {
    let c = brain::from_arg(a.p(2, "AI")); let out = PathBuf::from(a.p(3, "file, for example my-club.skill.json")); let all = Book::read(Some(&c.dir)).pairs(); if all.is_empty() { die(&format!("{} was taught no answer yet: correct it in the chat first, with /fix and /teach", c.name)) } if out.extension().is_none_or(|x| x != "json") { die("the name of the file ends in .json") }
    if a.s("name").is_none() { println!("What {} was taught:\n", c.name); for (i, (q, x)) in all.iter().enumerate() { println!("{:>3}. {q}\n     {}", i + 1, x.replace('\n', "\n     ")) } println!("\nChoose with --only 1,3 and give it a --name."); return }
    let pick: Vec<usize> = a.s("only").map(|s| s.split(',').map(|x| x.trim().parse::<usize>().ok().filter(|n| (1..=all.len()).contains(n)).unwrap_or_else(|| die(&format!("--only: {x}? There are {} answers", all.len())))).collect()).unwrap_or_else(|| (1..=all.len()).collect());
    let s = ok(Skill { name: a.s("name").unwrap().into(), by: a.s("by").unwrap_or("").into(), about: a.s("about").unwrap_or("").into(), sources: vec![], lessons: pick.iter().map(|i| Lesson { q: all[i - 1].0.clone(), a: all[i - 1].1.clone(), also: vec![] }).collect(), tests: Vec::<Test>::new() }.checked()); ok(fs::write(&out, s.text()).map_err(|e| format!("{}: {e}", out.display())));
    println!("{} in {}. It is a text: more wordings and test questions can be added by hand, see skills/README.md.", some(s.lessons.len()), out.display()); flags(&s);
}
