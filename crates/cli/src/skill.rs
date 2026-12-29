//! `pythia skill`: read a skill, add it to an AI of this computer, take it out, or make one from what an AI was taught. It is kept in the
//! folder of that AI, where the app finds it too, and read with the questions that need it: nothing is trained.
use crate::{brain::{self, Kind}, die, ok, Args};
use pythia_core::{skill::{self, Book, Lesson, Skill, Test}, Res};
use serde_json::Value;
use std::{fs, io::{IsTerminal, Read, Write}, path::{Path, PathBuf}, time::Duration};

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
/// All of it, as it will be read.
fn show(s: &Skill) {
    println!("{}{}, {}\n{}\n", s.name, if s.by.is_empty() { String::new() } else { format!(" by {}", s.by) }, some(s.lessons.len()), s.about); if s.manner { println!("A manner: its answers show how to explain things. They are not facts to give.\n") }
    for (i, l) in s.lessons.iter().enumerate() { println!("{:>3}. {}\n     {}", i + 1, l.q, l.a.replace('\n', "\n     ")); if !l.also.is_empty() { println!("     also asked: {}", l.also.join(" ")) } }
    if !s.tests.is_empty() { println!("\nTest questions, which are not lessons"); for t in &s.tests { println!("   - {}", t.q) } } if !s.sources.is_empty() { println!("\nWhere it comes from"); for t in &s.sources { println!("   - {t}") } } flags(s);
}
fn flags(s: &Skill) { let f = s.flags(); if f.is_empty() { return } println!("\nLook at this twice"); for (i, w) in f { println!("   - {w}, {}", i.map_or("outside the lessons".into(), |i| format!("in lesson {}", i + 1))) } }
fn sure(a: &Args, q: &str) -> bool { if a.has("yes") { return true } if !std::io::stdin().is_terminal() { die("nobody is here to answer: add --yes once you have read the skill") } print!("{q} [y/N] "); std::io::stdout().flush().ok(); let mut l = String::new(); std::io::stdin().read_line(&mut l).ok(); matches!(l.trim(), "y" | "Y" | "yes" | "oui" | "o") }
/// An AI that is on this computer, with the folder its skills are in.
fn ai(a: &Args) -> brain::Choice { let c = brain::from_arg(a.p(2, "AI")); if c.kind == Kind::Get || !["config.json", "adapter_config.json"].iter().any(|f| c.dir.join(f).exists()) { die(&format!("{} is not on this computer yet: type  pythia  to get it", c.name)) } c }

pub fn skill(a: &Args) {
    match a.pos.get(1).map(|s| s.as_str()) {
        Some("list") | None => {
            if a.pos.get(2).is_some() { let c = ai(a); let b = Book::read(&c.dir); if b.skills.is_empty() { println!("{} has no skill", c.name) } for s in b.skills { println!("{:<24} {}{}", s.name, some(s.lessons.len()), if s.by.is_empty() { String::new() } else { format!(", by {}", s.by) }) } return }
            for c in shelf() { println!("{:<24} {}\n{:<24} {} lessons, by {}", c["file"].as_str().unwrap_or("").trim_end_matches(".skill.json"), c["about"].as_str().unwrap_or(""), "", c["lessons"], c["by"].as_str().unwrap_or("")) } println!("\nRead one: pythia skill show on-chain-words");
        }
        Some("show") => show(&ok(get(a.p(2, "skill")))),
        Some("add") => {
            let s = ok(get(a.p(3, "skill"))); let c = ai(a); show(&s); println!(); if !sure(a, &format!("Add it to {}?", c.name)) { return } let mut b = Book::read(&c.dir); b.add(s.clone()); ok(b.write(&c.dir));
            println!("{} has {}. It reads a lesson when a question needs it; the AI itself is not changed.\nTalk to it: pythia, then pick it. Take it out: pythia skill remove", c.name, s.name);
        }
        Some("remove") => {
            let name = a.p(3, "name of the skill"); let c = ai(a); let mut b = Book::read(&c.dir); let name = b.skills.iter().map(|s| s.name.clone()).find(|n| n.eq_ignore_ascii_case(name) || n.to_lowercase().replace(' ', "-") == name.to_lowercase()).unwrap_or_else(|| die(&format!("{} does not have {name}", c.name))); b.remove(&name); ok(b.write(&c.dir)); println!("{} no longer has {name}. It answers as it did before.", c.name);
        }
        Some("make") => make(a),
        Some(x) => die(&format!("pythia skill {x}? It is list, show, add, remove or make")),
    }
}
fn make(a: &Args) {
    let c = brain::from_arg(a.p(2, "AI")); let out = PathBuf::from(a.p(3, "file, for example my-club.skill.json")); let all = skill::pairs(&fs::read_to_string(c.dir.join("lessons.jsonl")).unwrap_or_default()); if all.is_empty() { die(&format!("{} was taught no answer yet: correct it in the chat first, with /fix and /teach", c.name)) } if out.extension().is_none_or(|x| x != "json") { die("the name of the file ends in .json") }
    if a.s("name").is_none() { println!("What {} was taught:\n", c.name); for (i, (q, x)) in all.iter().enumerate() { println!("{:>3}. {q}\n     {}", i + 1, x.replace('\n', "\n     ")) } println!("\nChoose with --only 1,3 and give it a --name."); return }
    let pick: Vec<usize> = a.s("only").map(|s| s.split(',').map(|x| x.trim().parse::<usize>().ok().filter(|n| (1..=all.len()).contains(n)).unwrap_or_else(|| die(&format!("--only: {x}? There are {} answers", all.len())))).collect()).unwrap_or_else(|| (1..=all.len()).collect());
    let s = ok(Skill { name: a.s("name").unwrap().into(), by: a.s("by").unwrap_or("").into(), about: a.s("about").unwrap_or("").into(), manner: false, sources: vec![], lessons: pick.iter().map(|i| Lesson { q: all[i - 1].0.clone(), a: all[i - 1].1.clone(), also: vec![] }).collect(), tests: Vec::<Test>::new() }.checked()); ok(fs::write(&out, s.text()).map_err(|e| format!("{}: {e}", out.display())));
    println!("{} in {}. It is a text: more wordings and test questions can be added by hand, see skills/README.md.", some(s.lessons.len()), out.display()); flags(&s);
}
