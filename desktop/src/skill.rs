//! Skills: lessons from our shelf, from GitHub or from a file, read by whoever adds them, then kept beside the AI that is open. The
//! lessons a question needs are read with it: nothing is trained, and taking a skill out leaves no trace.
use super::*;
use crate::talk::{encode, read_json, speak};
use pythia_core::skill::{self, Lesson, Skill, Test};
use pythia_read::{shelf::Room, skill::{takes_a_manner, Deck, How}};
use serde_json::Value;

/// Where the latest skills are; a test has its own place, or none.
fn home() -> String { std::env::var("PYTHIA_SHELF").ok().filter(|_| cfg!(feature = "selftest")).unwrap_or_else(|| skill::SHELF.into()) }
fn fetch(url: &str) -> Res<Vec<u8>> {
    let r = ureq::AgentBuilder::new().redirects(0).timeout(std::time::Duration::from_secs(12)).build().get(url).call().map_err(|e| match e { ureq::Error::Status(404, _) => "There is no file at this link.".to_string(), _ => "GitHub cannot be reached. Check the connection, or open the skill from a file.".into() })?;
    if r.status() != 200 { return Err("There is no file at this link.".into()) } let mut b = vec![]; r.into_reader().take(skill::BYTES as u64 + 1).read_to_end(&mut b).map_err(|_| LOST.to_string())?; Ok(b)
}
/// The folder of the AI that is open. It never waits for the model: an answer can go on while a skill is added.
fn at() -> Res<PathBuf> { let p = share::here(); if p.as_os_str().is_empty() { Err("Get your AI first.".into()) } else { Ok(p) } }

/// The skills to pick from: those that came with this Pythia at once, then the list of the repository when it can be reached.
#[tauri::command]
pub async fn skill_shelf(latest: bool) -> Res<Vec<Value>> { blocking(move || Ok(if latest { let c = fetch(&format!("{}index.json", home())).ok().map(|b| skill::cards(&String::from_utf8_lossy(&b))).unwrap_or_default(); if c.is_empty() { return Err("offline".into()) } c } else { skill::cards(skill::INDEX) })).await }

/// Everything in a skill, for whoever wants to add it. `from`: "shelf", "link" or "file".
#[tauri::command]
pub async fn skill_open(from: String, at: String) -> Res<Value> {
    blocking(move || {
        let ours = || skill::OURS.iter().find(|o| o.0 == at).map(|o| o.1.replace('\r', "").into_bytes());
        let b = match &from[..] {
            "shelf" => { if !at.ends_with(".skill.json") || at.contains(['/', '\\', '%']) { return Err("This is not a skill.".into()) } match fetch(&format!("{}{at}", home())) { Ok(b) if Skill::read(&b).is_ok() => b, r => match ours() { Some(b) => b, None => r? } } }
            "link" => fetch(&skill::link(&at)?)?,
            _ => { let mut b = vec![]; fs::File::open(&at).map_err(|e| format!("{at}: {e}"))?.take(skill::BYTES as u64 + 1).read_to_end(&mut b).map_err(|e| e.to_string())?; b }
        };
        let s = Skill::read(&b)?; let has = self::at().is_ok_and(|d| Book::read(&d).skills.iter().any(|x| x.name == s.name)); Ok(json!({"skill": s.json(), "flags": s.flags(), "has": has}))
    }).await
}
/// The next question can already use it.
#[tauri::command]
pub fn skill_add(skill: Value) -> Res<()> { let s = Skill::read(skill.to_string().as_bytes())?; let d = at()?; let mut b = Book::read(&d); b.add(s); b.write(&d) }
#[tauri::command]
pub fn skill_remove(name: String) -> Res<()> { let d = at()?; let mut b = Book::read(&d); if !b.remove(&name) { return Err(format!("This AI does not have {name}.")) } b.write(&d) }
/// The skills the open AI has, and the answers it was taught that could go in one.
#[tauri::command]
pub fn skill_mine(app: AppHandle) -> Value {
    let Ok(d) = at() else { return json!({"skills": [], "lessons": []}) }; let b = Book::read(&d);
    json!({"skills": b.skills.iter().map(|s| json!({"name": s.name, "by": s.by, "about": s.about, "lessons": s.lessons.len(), "skill": s.json(), "flags": s.flags()})).collect::<Vec<_>>(), "lessons": skill::pairs(&fs::read_to_string(d.join("lessons.jsonl")).unwrap_or_default()), "by": read_json(&data_dir(&app).join("shares").join("me.json")).unwrap_or_default()["by"]})
}
/// Ask the test questions of a skill without it, then with it. Each answer is told as soon as it is there, with how long the rest may
/// take; stopping keeps those that came. Without a lesson for it a question is the same with and without, and it is asked once.
#[tauri::command]
pub async fn skill_try(app: AppHandle, skill: Value) -> Res<Value> {
    blocking(move || {
        let s = Skill::read(skill.to_string().as_bytes())?; let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; st.stop.store(false, Ordering::SeqCst); let mut g = st.lock(); let e = &mut *g; let c = e.compute.clone(); let l = e.cur.as_mut().ok_or("Get your AI first.")?;
        let mut b = Book::read(l.at()); b.remove(&s.name); let without = Deck::new(b.skills.clone()); b.add(s.clone()); let with = Deck::new(b.skills); let asks = s.asks(); let dev = l.ready(&c)?; let (stops, ad, held) = (l.stops(), l.trained, l.m.held_back()); let mut mind = Mind::default(); let mut rows: Vec<Value> = vec![]; let t0 = Instant::now();
        let how = How { own: false, manner: takes_a_manner(l.m.n_params()) }; let laid: Vec<_> = asks.iter().map(|t| { let ask = vec![json!({"role": "user", "content": t.q})]; [without.lay(&ask, how), with.lay(&ask, how)].map(|x| x.map_or((ask.clone(), None), |x| (x.said, x.word))) }).collect(); let write = |r: &[(Vec<Value>, Option<String>); 2]| r.iter().filter(|x| x.1.is_none()).count() - (r[0].1.is_none() && r[0].0 == r[1].0) as usize;
        // about eighty words read and sixty written for each, until the first ones say how long they really take
        let read = Room::guess(l.m.n_params(), dev != Dev::Cpu && real_gpu(), std::thread::available_parallelism().map_or(4, |n| n.get())); let mut each = 100.0 / read + 80.0 / (read * 0.25); let mut todo: usize = laid.iter().map(write).sum(); let mut done = 0;
        for (i, (t, both)) in asks.iter().zip(&laid).enumerate() {
            let mut row = json!({"i": i, "q": t.q});
            for (k, w, (said, word)) in [("before", "was", &both[0]), ("after", "now", &both[1])] {
                if k == "after" && both[0].0 == both[1].0 { row["after"] = row["before"].clone(); row["now"] = row["was"].clone(); break }
                app.emit("skill", json!({"i": i, "phase": k, "of": asks.len(), "left": todo as f64 * each, "row": row})).ok();
                let a = match word { Some(w) => w.clone(), None => {
                    let ids = encode(l, "", said)?; let (o, _) = speak(&mut l.m, &mut l.gpu, &mut mind, dev, &ids, ad, 160, &Sampler { temperature: 0.0, top_k: 1, top_p: 1.0, repeat_penalty: held }, 0, &stops, &mut |_| !st.stop.load(Ordering::SeqCst)); if st.stop.load(Ordering::SeqCst) { return Ok(json!({"rows": rows, "of": asks.len(), "stopped": true})) }
                    done += 1; todo -= 1; each = t0.elapsed().as_secs_f64() / done as f64; l.tok.decode(&o, true).rsplit("</think>").next().unwrap_or("").trim().to_string() } };
                row[w] = json!(t.right(&a)); row[k] = json!(a);
            }
            app.emit("skill", json!({"i": i, "phase": "row", "of": asks.len(), "left": todo as f64 * each, "row": row})).ok(); rows.push(row);
        }
        Ok(json!({"rows": rows, "of": asks.len(), "stopped": false}))
    }).await
}

#[derive(Deserialize)]
pub struct Made { q: String, a: String, /** the same question in other words: kept as a test */ #[serde(default)] again: String }
/// Write a skill from lessons that were chosen. Without a path it is only checked.
#[tauri::command]
pub fn skill_save(path: Option<String>, name: String, by: String, about: String, lessons: Vec<Made>) -> Res<Value> {
    let tests = lessons.iter().filter(|l| !l.again.trim().is_empty()).take(skill::TESTS).map(|l| Test { q: l.again.clone(), a: l.a.clone(), has: vec![] }).collect(); let up = |e: String| { let mut c = e.chars(); c.next().map_or(String::new(), |f| f.to_uppercase().collect::<String>() + c.as_str() + ".") };
    let s = Skill { name, by, about, manner: false, sources: vec![], lessons: lessons.into_iter().map(|l| Lesson { q: l.q, a: l.a, also: vec![] }).collect(), tests }.checked().map_err(up)?; if let Some(p) = &path { if !p.ends_with(".json") { return Err("Its name ends in .json.".into()) } fs::write(p, s.text()).map_err(|e| format!("{p}: {e}"))? } Ok(json!({"file": s.file(), "flags": s.flags()}))
}
