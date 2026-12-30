//! `pythia ask lease.pdf "When can I leave?"`: opens the document here, finds the passages, and a model of this computer answers from them.
use crate::*;
use pythia_read::shelf::{self, Room, Shelf};
use serde_json::{json, Value};

/// The model this computer talks with: the last one used, or the largest that answers without waiting too long.
fn mine() -> Option<PathBuf> {
    let talks = |d: &Path| { let b = if d.join("adapter_config.json").exists() { brain::base_of(d).ok() } else { Some(d.to_path_buf()) }; b.is_some_and(|b| b.join("config.json").exists() && (b.join("chat_template.jinja").exists() || fs::read_to_string(b.join("tokenizer_config.json")).is_ok_and(|t| t.contains("chat_template")))) };
    if let Some(c) = brain::chats().into_iter().find(|c| talks(&c.dir)) { return Some(c.dir) } let heavy = |d: &Path| fs::read_dir(d).into_iter().flatten().flatten().filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum::<u64>();
    brain::choices().into_iter().filter(|c| c.kind != brain::Kind::Get && talks(&c.dir)).map(|c| (if c.kind == brain::Kind::Trained { 0 } else { heavy(&c.dir) }, c.dir)).filter(|c| c.0 < 5_000_000_000).max_by_key(|c| c.0).map(|c| c.1)
}
/// A document, and when its pages are pictures, somebody to read them: the reader comes once, if that is fine.
fn open(f: &str, a: &Args) -> Result<pythia_read::Doc, String> {
    use pythia_read::scan::{self, Eyes}; let dir = brain::home().join("reader"); let see = || Eyes::open(&dir, Box::new(|i, n| { if n > 1 || i == 0 { eprint!("\rreading page {} of {n}  ", (i + 1).min(n)) } if i == n { eprintln!() } std::io::stderr().flush().ok(); true })).transpose();
    let p = Path::new(f); let eyes = see()?; let r = pythia_read::open_with(p, eyes.as_ref()); if eyes.is_some() || !matches!(&r, Err(e) if e.starts_with(pythia_read::SCAN)) && !matches!(&r, Ok(d) if d.note.contains("scan")) { return r }
    let mb = scan::SIZE / 1_000_000; eprintln!("{f}: some of it is a scan. Reading the words on a picture takes a small reader, {mb} MB, once. It works on this computer, and nothing is sent.");
    use std::io::IsTerminal; if !a.has("yes") { if !std::io::stdin().is_terminal() { eprintln!("Add --yes to get it."); return r } eprint!("Get it? [Y/n] "); std::io::stderr().flush().ok(); let mut s = String::new(); std::io::stdin().read_line(&mut s).ok(); if !matches!(s.trim().to_lowercase().as_str(), "" | "y" | "yes" | "o" | "oui") { return r } }
    scan::get(&dir, &std::sync::atomic::AtomicBool::new(false), &|n| { eprint!("\r{} of {mb} MB  ", n / 1_000_000); std::io::stderr().flush().ok(); })?; eprintln!(); pythia_read::open_with(p, see()?.as_ref())
}
pub fn ask(a: &Args) {
    const HOW: &str = "a document, then a question:  pythia ask lease.pdf \"When can I leave?\""; let files: Vec<&String> = a.pos[1..].iter().filter(|p| Path::new(p).is_file()).collect(); let q = a.pos[1..].iter().filter(|p| !Path::new(p).is_file()).cloned().collect::<Vec<_>>().join(" ");
    if files.is_empty() { die(&match a.pos.get(1).filter(|p| Path::new(p).extension().is_some() && !p.contains(' ')) { Some(p) => format!("{p} is not there"), None => HOW.into() }) }
    if q.trim().is_empty() { die(HOW) }
    let docs: Vec<(u32, pythia_read::Doc)> = files.iter().enumerate().map(|(i, f)| { let d = open(f, a).unwrap_or_else(|e| die(&e)); eprintln!("{}, {}{}", d.name, d.size(), if d.note.is_empty() { String::new() } else { format!(". {}", d.note) }); (i as u32 + 1, d) }).collect(); let shelf = Shelf::of(docs);
    // a calculation over a table needs no model at all
    if let Some(f) = shelf.figure(&[json!({"role": "user", "content": q})]).filter(|_| !a.has("model")) {
        println!("{}", f["text"].as_str().unwrap_or("").replace("**", "")); let d = &f["doc"]; if let Some(s) = d["src"].as_str().filter(|s| !s.is_empty()) { println!("\n{s}") } if let Some(n) = d["calc"]["note"].as_str().filter(|n| !n.is_empty()) { println!("{n}") }
        for n in d["which"]["names"].as_array().into_iter().flatten().filter_map(Value::as_str) { println!("  pythia ask {} \"{}\"", files.iter().map(|f| f.as_str()).collect::<Vec<_>>().join(" "), pythia_read::asked::choose(&q, n)) }
        if a.has("show") { let row = |r: &Value| r.as_array().into_iter().flatten().map(|c| c.as_str().unwrap_or("")).collect::<Vec<_>>().join(" | "); println!("\n{}", row(&d["calc"]["head"])); for r in d["calc"]["rows"].as_array().into_iter().flatten() { println!("{}", row(r)) } } return
    }
    let dir = a.s("model").map(resolve).or_else(mine).unwrap_or_else(|| die("there is no AI on this computer yet. Type  pythia  to get one, or name it: --model Qwen/Qwen3-1.7B")); let (dir, ad) = if dir.join("adapter_config.json").exists() { (ok(brain::base_of(&dir)), Some(dir)) } else { (dir, a.s("adapter").map(PathBuf::from)) };
    eprintln!("{} reads it…", dir.file_name().map(|n| n.to_string_lossy().replacen("--", "/", 1)).unwrap_or_default()); let (mut m, tok) = load_to_answer(&dir, a); let tpl = template(&dir); if let Some(d) = ad { load_adapter(&mut m, &d) } let stop = tpl.stop_tokens(&tok, &m.cfg.eos); let mut gm = gpu_fmt(a).map(|f| gpu_model(&mut m, f));
    let (ctx, max) = (gm.as_ref().map_or(m.cfg.max_pos, |g| g.context()), a.u("max", 500)); let threads = std::thread::available_parallelism().map_or(4, |n| n.get()); let mut room = Room::of(Room::guess(m.n_params(), gm.is_some(), threads), ctx, max, m.n_params()); if a.has("room") { room = Room::fixed(a.u("room", 1000)) }
    let ids = |v: &[Value]| tok.encode(&ok(tpl.render(&json!(v), None, true)), false); let r = shelf.ready(&[json!({"role": "user", "content": q})], 0, room, ctx.saturating_sub(max + 8), &|t| tok.encode(t, false).len(), &|v| ids(v).len()); let p = ids(&r.said);
    let s = Sampler { temperature: a.f("temp", 0.0) as f32, top_k: 50, top_p: 0.95, repeat_penalty: shelf::REPEAT }; let mut acc: Vec<u32> = vec![]; let mut shown = 0; let mut show = |t: u32| { acc.push(t); let x = tok.decode(&acc, true); if !x.ends_with('\u{FFFD}') { print!("{}", x.get(shown..).unwrap_or("")); shown = x.len(); std::io::stdout().flush().ok(); } true };
    let max = max.min(ctx.saturating_sub(p.len() + 1)); let out = match gm.as_mut() { Some(g) => g.generate(&p, max, &s, 1, &stop, &mut show), None => { let mut se = Session::new(&m); generate_in(&mut m, &mut se, &p, max, &s, 1, &stop, &mut show).0 } }; let text = tok.decode(&out, true);
    let (line, from, bad) = shelf.source(&r.turns, &text, r.part); println!("\n"); if !line.is_empty() { println!("{line}") }
    if !bad.is_empty() { println!("Not in what it read: {}. The model came up with {}.", bad.join(", "), if bad.len() > 1 { "these numbers" } else { "this number" }) }
    if a.has("show") { for p in shelf.show(&from, &text, &q) { let t: String = p["text"].as_array().into_iter().flatten().filter_map(|x| x[0].as_str()).collect(); println!("\n[{}{}]\n{t}", p["name"].as_str().unwrap_or(""), p["place"].as_str().filter(|p| !p.is_empty()).map_or(String::new(), |p| format!(", {p}"))) } }
}
