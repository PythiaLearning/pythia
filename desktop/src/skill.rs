//! Skills: lessons from our shelf, from GitHub or from a file, read by whoever adds them, then learned by the AI that is open. It answers
//! the same questions before and after, and the version from before stays one click away.
use super::*;
use crate::talk::{encode, pace_key, read_json, speak, study, Study};
use pythia_core::{lesson::Course, skill::{self, Book, Lesson, Skill, Test}};
use pythia_gpu::teach;
use serde_json::Value;

/// Where the latest skills are; a test has its own place, or none.
fn home() -> String { std::env::var("PYTHIA_SHELF").ok().filter(|_| cfg!(feature = "selftest")).unwrap_or_else(|| skill::SHELF.into()) }
fn fetch(url: &str) -> Res<Vec<u8>> {
    let r = ureq::AgentBuilder::new().redirects(0).timeout(std::time::Duration::from_secs(12)).build().get(url).call().map_err(|e| match e { ureq::Error::Status(404, _) => "There is no file at this link.".to_string(), _ => "GitHub cannot be reached. Check the connection, or open the skill from a file.".into() })?;
    if r.status() != 200 { return Err("There is no file at this link.".into()) } let mut b = vec![]; r.into_reader().take(skill::BYTES as u64 + 1).read_to_end(&mut b).map_err(|_| LOST.to_string())?; Ok(b)
}
/// A look at the open AI that never stands in the way of something else: nothing when it is at work.
fn peek(st: &St) -> Option<MutexGuard<'_, Engine>> { match st.eng.try_lock() { Ok(e) => Some(e), Err(std::sync::TryLockError::Poisoned(p)) => Some(p.into_inner()), _ => None } }
fn book(l: &Loaded) -> Book { Book::read(l.run.as_deref().filter(|_| l.trained)) }

/// The skills to pick from: those that came with this Pythia at once, then the list of the repository when it can be reached.
#[tauri::command]
pub async fn skill_shelf(latest: bool) -> Res<Vec<Value>> { blocking(move || Ok(if latest { let c = fetch(&format!("{}index.json", home())).ok().map(|b| skill::cards(&String::from_utf8_lossy(&b))).unwrap_or_default(); if c.is_empty() { return Err("offline".into()) } c } else { skill::cards(skill::INDEX) })).await }

/// Everything in a skill, for whoever wants to add it. `from`: "shelf", "link" or "file".
#[tauri::command]
pub async fn skill_open(app: AppHandle, from: String, at: String) -> Res<Value> {
    blocking(move || {
        let ours = || skill::OURS.iter().find(|o| o.0 == at).map(|o| o.1.replace('\r', "").into_bytes());
        let b = match &from[..] {
            "shelf" => { if !at.ends_with(".skill.json") || at.contains(['/', '\\', '%']) { return Err("This is not a skill.".into()) } match fetch(&format!("{}{at}", home())) { Ok(b) if Skill::read(&b).is_ok() => b, r => match ours() { Some(b) => b, None => r? } } }
            "link" => fetch(&skill::link(&at)?)?,
            _ => { let mut b = vec![]; fs::File::open(&at).map_err(|e| format!("{at}: {e}"))?.take(skill::BYTES as u64 + 1).read_to_end(&mut b).map_err(|e| e.to_string())?; b }
        };
        let s = Skill::read(&b)?; let st = app.state::<St>(); let mut has = false; let mut secs = None;
        // how long it takes here: what there is to read, by what this computer read in a second the last time it learned
        if let Some(e) = peek(&st) { if let Some(l) = e.cur.as_ref() { let k = book(l); has = k.skills.iter().any(|x| x.name == s.name); if let (Some(t), Ok(())) = (&l.tpl, l.m.can_learn()) {
            let dev = resolve(&e.compute, l.m.n_params()); let c = Course::new(&l.tok, t, &s.said(), &k.said(), 512.min(l.m.cfg.max_pos))?; let (v, sure) = teach::pace(&data_dir(&app).join("pace.json"), &pace_key(l, dev), l.m.n_params(), dev != Dev::Cpu); secs = Some(json!({"secs": c.expected() as f64 / v, "sure": sure})) } } }
        Ok(json!({"skill": s.json(), "flags": s.flags(), "has": has, "time": secs}))
    }).await
}

/// What the AI answers to each of these now, always in the same words for the same question.
fn answers(app: &AppHandle, st: &St, l: &mut Loaded, c: &Compute, asks: &[Test], phase: &str) -> Res<Vec<String>> {
    let dev = l.ready(c)?; let stops = l.stops(); let mut mind = Mind::default(); let mut out = vec![]; let (ad, held) = (l.trained, l.m.held_back());
    for (i, t) in asks.iter().enumerate() {
        app.emit("skill", json!({"phase": phase, "n": i, "of": asks.len()})).ok(); if st.stop.load(Ordering::SeqCst) { break } let ids = encode(l, "", &[json!({"role": "user", "content": t.q})])?;
        let (o, _) = speak(&mut l.m, &mut l.gpu, &mut mind, dev, &ids, ad, 160, &Sampler { temperature: 0.0, top_k: 1, top_p: 1.0, repeat_penalty: held }, 0, &stops, &mut |_| !st.stop.load(Ordering::SeqCst)); let a = l.tok.decode(&o, true); out.push(a.rsplit("</think>").next().unwrap_or("").trim().to_string())
    }
    Ok(out)
}

/// Learn a skill, asking its test questions before and after. Null when it was stopped: the AI is then as it was.
#[tauri::command]
pub async fn skill_add(app: AppHandle, skill: Value) -> Res<Value> {
    blocking(move || {
        let s = Skill::read(skill.to_string().as_bytes())?; let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; st.stop.store(false, Ordering::SeqCst); let mut g = st.lock(); let e = &mut *g; let c = e.compute.clone(); let l = e.cur.as_mut().ok_or("Get your AI first.")?; l.m.can_learn()?;
        let from = share::id(l); let asks = s.asks(); let mut k = book(l); k.remove(&s.name); let old = k.said(); k.add(s.clone()); let title = if l.trained { next_title(l.title.as_deref(), &l.name, &[]) } else { next_title(None, &l.name, &[]) };
        let was = answers(&app, &st, l, &c, &asks, "before")?; if was.len() < asks.len() { return Ok(Value::Null) }
        let Some(r) = study(&app, &st, l, &c, Study { new: s.said(), old, book: &k, title, part: false })? else { return Ok(Value::Null) };
        // from here on it is learned: stopping only cuts the last questions short
        let now = answers(&app, &st, l, &c, &asks, "after")?; let shown: Vec<Value> = asks.iter().zip(was.iter().zip(now.iter())).map(|(t, (a, b))| json!({"q": t.q, "before": a, "after": b, "was": t.right(a), "now": t.right(b)})).collect();
        Ok(json!({"name": s.name, "from": from, "taught": r, "shown": shown, "model": info(l, &c)}))
    }).await
}
/// Forget the version that was just made, once another one is open.
#[tauri::command]
pub async fn skill_back(app: AppHandle, dir: String) -> Res<()> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; let d = PathBuf::from(&dir); if d.parent() != Some(runs_dir(&app).as_path()) || !d.join("adapter_config.json").exists() || !d.join("skills.json").exists() { return Err("not a version trained here".into()) }
        if st.lock().cur.as_ref().is_some_and(|l| l.run.as_ref() == Some(&d)) { return Err("This version is in use.".into()) }
        // a link that was given out goes back with it
        if let Some(l) = st.lock().cur.as_ref() { share::opened(&app, &share::id(l), Some(&dir)) } fs::remove_dir_all(&d).map_err(|e| e.to_string())
    }).await
}
/// Take a skill out: start again from the version before it, and learn what came after. Null when it was stopped.
#[tauri::command]
pub async fn skill_remove(app: AppHandle, name: String) -> Res<Value> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; st.stop.store(false, Ordering::SeqCst); let mut g = st.lock(); let e = &mut *g; let c = e.compute.clone(); let l = e.cur.as_mut().ok_or("Get your AI first.")?;
        let run = l.run.clone().filter(|_| l.trained).ok_or("This AI has no skill.")?; let mut k = Book::read(Some(&run)); if !k.remove(&name) { return Err(format!("This AI does not have {name}.")) }
        let old = skill::before(&run, &name)?; let had = Book::read(old.as_deref()); let new = k.since(&had).said(); let title = l.title.clone().unwrap_or_default(); let put = |l: &mut Loaded, d: Option<&PathBuf>| -> Res<()> { l.off_gpu(); l.m.remove_lora(); if let Some(d) = d { io::load_adapter_dir(&mut l.m, d)? } l.run = d.cloned(); l.trained = d.is_some(); Ok(()) };
        put(l, old.as_ref())?;
        if new.is_empty() {
            // nothing came after it: this is the version from before, under the name it has now
            let Some(o) = old else { l.title = None; share::opened(&app, &share::id(l), Some(&run.to_string_lossy())); return Ok(json!({"model": info(l, &c), "secs": 0})) };
            let out = runs_dir(&app).join(format!("{}-{}", run.file_name().and_then(|n| n.to_str()).and_then(|n| n.rsplit_once('-')).map_or("mine", |x| x.0), stamp())); fs::create_dir_all(&out).map_err(|e| e.to_string())?; for f in ["adapter_config.json", "adapter_model.safetensors", "share.json"] { if o.join(f).exists() { fs::copy(o.join(f), out.join(f)).map_err(|e| format!("{f}: {e}"))?; } }
            k.write(&out)?; let mut log = read_json(&o.join("train_log.json")).filter(|v| v.is_object()).unwrap_or_else(|| json!({})); log["title"] = json!(title); talk::write_json(&out.join("train_log.json"), &log)?;
            l.run = Some(out); l.title = Some(title); share::opened(&app, &share::id(l), Some(&run.to_string_lossy())); return Ok(json!({"model": info(l, &c), "secs": 0}))
        }
        match study(&app, &st, l, &c, Study { new, old: had.said(), book: &k, title: title.clone(), part: false }) {
            Ok(Some(r)) => { share::opened(&app, &share::id(l), Some(&run.to_string_lossy())); Ok(json!({"model": info(l, &c), "secs": r["secs"]})) }
            r => { put(l, Some(&run))?; l.title = Some(title); share::opened(&app, &share::id(l), None); r.map(|_| Value::Null) }
        }
    }).await
}

/// The skills the open AI has, and the answers it was taught that could go in one.
#[tauri::command]
pub async fn skill_mine(app: AppHandle) -> Res<Value> {
    blocking(move || {
        let st = app.state::<St>(); let e = peek(&st).ok_or("busy")?; let Some(l) = e.cur.as_ref() else { return Ok(json!({"skills": [], "lessons": []})) }; let k = book(l);
        Ok(json!({"skills": k.skills.iter().map(|s| json!({"name": s.name, "by": s.by, "about": s.about, "lessons": s.lessons.len(), "skill": s.json(), "flags": s.flags()})).collect::<Vec<_>>(), "lessons": k.pairs(), "by": read_json(&data_dir(&app).join("shares").join("me.json")).unwrap_or_default()["by"]}))
    }).await
}
#[derive(Deserialize)]
pub struct Made { q: String, a: String, /** the same question in other words: kept as a test */ #[serde(default)] again: String }
/// Write a skill from lessons that were chosen. Without a path it is only checked.
#[tauri::command]
pub fn skill_save(path: Option<String>, name: String, by: String, about: String, lessons: Vec<Made>) -> Res<Value> {
    let tests = lessons.iter().filter(|l| !l.again.trim().is_empty()).take(skill::TESTS).map(|l| Test { q: l.again.clone(), a: l.a.clone(), has: vec![] }).collect(); let up = |e: String| { let mut c = e.chars(); c.next().map_or(String::new(), |f| f.to_uppercase().collect::<String>() + c.as_str() + ".") };
    let s = Skill { name, by, about, sources: vec![], lessons: lessons.into_iter().map(|l| Lesson { q: l.q, a: l.a, also: vec![] }).collect(), tests }.checked().map_err(up)?; if let Some(p) = &path { if !p.ends_with(".json") { return Err("Its name ends in .json.".into()) } fs::write(p, s.text()).map_err(|e| format!("{p}: {e}"))? } Ok(json!({"file": s.file(), "flags": s.flags()}))
}
