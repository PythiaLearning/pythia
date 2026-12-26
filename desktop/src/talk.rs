//! Conversations: answering with everything said so far, keeping chats on this computer,
//! turning corrected answers into lessons, and the list of versions trained here.
//! Nothing in this file touches the network.

use super::*;
use pythia_core::{generate::{generate_in, Session}, lesson::{self, Lessons, KEEP}, train::Rehearsal};
use pythia_gpu::GSession;
use serde_json::Value;

/// The conversation the model has in mind, and whether the adapter was on when it read it.
#[derive(Default)]
pub struct Mind { cpu: Option<Session>, gpu: Option<GSession>, adapter: bool }

#[derive(Deserialize)]
pub struct ChatOpts { id: String, messages: Vec<Value>, #[serde(default)] system: String, max: usize, temperature: f32, top_p: f32, adapter: bool, #[serde(default)] seed: u64 }

/// The prompt for `msgs`: the model's own chat template, or plain text for a model that only continues text.
fn encode(l: &Loaded, system: &str, msgs: &[Value]) -> Res<Vec<u32>> {
    let Some(t) = &l.tpl else {
        let text: Vec<&str> = msgs.iter().filter_map(|m| m["content"].as_str()).collect(); return Ok(l.tok.encode(&text.join("\n"), true));
    };
    let mut v: Vec<Value> = msgs.iter().map(|m| json!({"role": m["role"], "content": m["content"]})).collect();
    if !system.trim().is_empty() {
        v.insert(0, json!({"role": "system", "content": system}));
        if let Ok(s) = t.render(&Value::Array(v.clone()), None, true) { return Ok(l.tok.encode(&s, false)) }
        // some templates refuse a system message: say it at the top of the first question instead
        v.remove(0); if let Some(m) = v.first_mut() { m["content"] = json!(format!("{system}\n\n{}", m["content"].as_str().unwrap_or(""))) }
    }
    Ok(l.tok.encode(&t.render(&Value::Array(v), None, true)?, false))
}

/// The latest part of the conversation that fits in `ctx` tokens with room to answer.
/// Whole exchanges are left out, oldest first; the last question always stays.
fn fit(l: &Loaded, system: &str, msgs: &[Value], ctx: usize, max: usize) -> Res<(Vec<u32>, usize)> {
    let room = max.min(ctx / 4).max(16); let mut from = 0;
    loop {
        let ids = encode(l, system, &msgs[from..])?;
        if ids.len() + room < ctx { return Ok((ids, from)) }
        match (from + 1..msgs.len()).find(|&i| msgs[i]["role"] == "user") {
            Some(i) => from = i,
            None => return Err(format!("This message is too long for the model: it holds {ctx} tokens at once. Shorten it.")),
        }
    }
}

/// Answer the last message of a conversation, streaming the text as `chat` events.
#[tauri::command]
pub async fn chat(app: AppHandle, opts: ChatOpts) -> Res<Value> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; st.stop.store(false, Ordering::SeqCst);
        let mut guard = st.lock(); let e = &mut *guard;
        let l = e.cur.as_mut().ok_or("Open a model first.")?;
        if opts.messages.last().map_or(true, |m| m["role"] != "user" || m["content"].as_str().map_or(true, |s| s.trim().is_empty())) { return Err("Write a message first.".into()) }
        let ad = opts.adapter && l.trained && l.m.lora_r > 0; let dev = l.ready(&e.compute)?;
        if l.mind.adapter != ad { l.mind = Mind { adapter: ad, ..Default::default() } }
        let ctx = l.context(dev);
        let max = opts.max.clamp(1, ctx); let (ids, dropped) = fit(l, &opts.system, &opts.messages, ctx, max)?; let max = max.min(ctx - ids.len() - 1);
        let stops = l.tpl.as_ref().map_or_else(|| l.m.cfg.eos.clone(), |t| t.stop_tokens(&l.tok, &l.m.cfg.eos));
        let s = Sampler { temperature: opts.temperature.max(0.0), top_k: 50, top_p: opts.top_p.clamp(0.05, 1.0), repeat_penalty: 1.1 };

        let (tok, stop, id) = (&l.tok, &st.stop, &opts.id); let t0 = Instant::now(); let mut first = None; let mut acc: Vec<u32> = vec![]; let mut last = Instant::now();
        let mut on = |t: u32| {
            acc.push(t); let now = Instant::now(); let start = *first.get_or_insert(now);
            // about 25 updates a second are enough to read along
            if acc.len() == 1 || now.duration_since(last).as_millis() >= 40 {
                let txt = tok.decode(&acc, true);
                if !txt.ends_with('\u{FFFD}') { last = now; let d = now.duration_since(start).as_secs_f64(); app.emit("chat", json!({"id": id, "text": txt, "tokens": acc.len(), "tok_s": if d > 0.0 { (acc.len() - 1) as f64 / d } else { 0.0 }})).ok(); }
            }
            !stop.load(Ordering::SeqCst)
        };
        let (out, kept) = match dev {
            Dev::Gpu(_) => {
                let g = l.gpu.as_mut().unwrap(); g.lora_on = ad; let mut se = l.mind.gpu.take().unwrap_or_else(|| g.session());
                let o = g.generate_in(&mut se, &ids, max, &s, opts.seed, &stops, &mut on); l.mind.gpu = Some(se); g.lora_on = l.m.lora_r > 0; o
            }
            Dev::Cpu => {
                let on0 = l.m.lora_on; l.m.lora_on = ad; let mut se = l.mind.cpu.take().unwrap_or_else(|| Session::new(&l.m));
                let o = generate_in(&mut l.m, &mut se, &ids, max, &s, opts.seed, &stops, &mut on); l.mind.cpu = Some(se); l.m.lora_on = on0; o
            }
        };
        let secs = first.map_or(0.0, |f| f.elapsed().as_secs_f64()); let stopped = stop.load(Ordering::SeqCst);
        Ok(json!({"text": l.tok.decode(&out, true), "tokens": out.len(), "tok_s": if out.len() > 1 && secs > 0.0 { (out.len() - 1) as f64 / secs } else { 0.0 },
            "wait": first.map_or(0.0, |f| f.duration_since(t0).as_secs_f64()), "prompt": ids.len(), "kept": kept, "dropped": dropped, "context": ctx,
            "end": if stopped { "stopped" } else if out.len() >= max { "length" } else { "done" }}))
    }).await
}

// ---------- chats kept on this computer ----------

fn chats_dir(app: &AppHandle) -> PathBuf { data_dir(app).join("chats") }
fn chat_file(app: &AppHandle, id: &str) -> Res<PathBuf> {
    if id.is_empty() || id.len() > 40 || !id.bytes().all(|c| c.is_ascii_alphanumeric()) { return Err("not a chat".into()) }
    Ok(chats_dir(app).join(format!("{id}.json")))
}
fn read_json(p: &Path) -> Option<Value> { serde_json::from_str(&fs::read_to_string(p).ok()?).ok() }
/// Write next to the file, then swap: a crash never leaves half a chat.
fn write_json(p: &Path, v: &Value) -> Res<()> {
    if let Some(d) = p.parent() { fs::create_dir_all(d).map_err(|e| e.to_string())? }
    let t = p.with_extension("part"); fs::write(&t, serde_json::to_string_pretty(v).unwrap()).and_then(|_| fs::rename(&t, p)).map_err(|e| format!("{}: {e}", p.display()))
}

/// The chats kept here, the latest first, without their messages.
#[tauri::command]
pub fn chats(app: AppHandle) -> Vec<Value> {
    let mut v: Vec<Value> = fs::read_dir(chats_dir(&app)).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.extension().map_or(false, |x| x == "json"))
        .filter_map(|p| read_json(&p).map(|c| json!({"id": p.file_stem().unwrap().to_string_lossy(), "title": c["title"], "updated": c["updated"], "model": c["model"]}))).collect();
    v.sort_by(|a, b| b["updated"].as_f64().unwrap_or(0.0).total_cmp(&a["updated"].as_f64().unwrap_or(0.0))); v
}
#[tauri::command]
pub fn chat_get(app: AppHandle, id: String) -> Res<Value> { read_json(&chat_file(&app, &id)?).ok_or_else(|| "This chat could not be read.".into()) }
#[tauri::command]
pub fn chat_put(app: AppHandle, id: String, chat: Value) -> Res<()> { write_json(&chat_file(&app, &id)?, &chat) }
#[tauri::command]
pub fn chat_delete(app: AppHandle, id: String) -> Res<()> { fs::remove_file(chat_file(&app, &id)?).map_err(|e| e.to_string()) }

/// Put the lessons of one chat with the training text, replacing what that chat gave before.
/// `messages` may carry "weight": 0 on the answers that are only context.
#[tauri::command]
pub async fn add_lessons(app: AppHandle, id: String, name: String, messages: Vec<Value>) -> Res<DataInfo> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; let mut e = st.lock();
        if e.cur.as_ref().map_or(false, |l| l.tpl.is_none()) { return Err("This model only continues text: it has no chat format to learn from. Open an Instruct model.".into()) }
        if !lesson::teaches(&messages) { return Err("Correct an answer, or keep a good one, first.".into()) }
        e.data.retain(|s| !s.name.starts_with(LESSON) || serde_json::from_str::<Value>(&s.text).map_or(true, |v| v["chat"] != id.as_str()));
        e.data.push(Source { name: format!("{LESSON}{name}"), text: json!({"chat": id, "messages": messages}).to_string(), jsonl: true });
        Ok(data_info(&e))
    }).await
}
/// Learn a handful of answers, and nothing else: every step pairs one of them with everyday conversations
/// on which the model must go on answering as it did. It ends as soon as every answer is known.
pub fn learn(app: &AppHandle, st: &St, e: &mut Engine, opts: &TrainOpts) -> Res<Value> {
    let t0 = Instant::now(); let l = e.cur.as_mut().ok_or("Open a model first.")?;
    let tpl = l.tpl.as_ref().ok_or("This model has no chat template. Pick an Instruct model.")?;
    let resume = opts.resume && l.trained && l.m.lora_r > 0;
    let before = l.run.as_ref().filter(|_| resume).and_then(|r| fs::read_to_string(r.join("lessons.jsonl")).ok()).unwrap_or_default();
    let rows = lesson::rows(&before, e.data.iter().filter(|s| s.jsonl).map(|s| s.text.as_str())); let mut ls = Lessons::new(&l.tok, tpl, &rows, opts.seq.clamp(64, l.m.cfg.max_pos), false)?;
    let title = next_title(if resume { l.title.as_deref() } else { None }, &l.name, &e.data);

    if !resume { l.m.remove_lora(); l.m.add_lora(opts.rank.clamp(1, 256), 2.0 * opts.rank as f32, &TARGETS, 0) }
    l.off_gpu(); l.trained = false; l.run = None; l.title = None;
    let dev = resolve(&e.compute, l.m.n_params()); if dev == Dev::Cpu { l.m.materialize()? }
    let mut gm = match dev { Dev::Gpu(f) => Some(GpuModel::new(&mut l.m, f)?), Dev::Cpu => None };
    let steps = ls.steps(); let mut ws = Ws::new();
    app.emit("train", json!({"phase": "start", "device": dev_label(dev), "steps": steps, "trainable": l.m.n_trainable(), "params": l.m.n_params(), "train_tokens": ls.tokens, "held": false})).ok();
    let mut was = vec![]; let (day, dt) = (ls.everyday.ids().to_vec(), ls.everyday.t);
    for ids in day.chunks(4 * dt) {
        if st.stop.load(Ordering::SeqCst) { break }
        let b = ids.len() / dt; was.extend(match gm.as_mut() { Some(g) => g.likely(ids, b, dt, Rehearsal::CHOICES), None => l.m.likely(ids, b, dt, Rehearsal::CHOICES, &mut ws) });
    }
    let read = was.len() == day.len(); if read { ls.everyday.remember(was) }
    let measure = |ls: &mut Lessons, m: &Model, gm: &mut Option<GpuModel>, ws: &mut Ws| ls.measure(|x, y, w| match gm.as_mut() { Some(g) => g.forward_backward(x, y, 1, w, false), None => m.forward_backward(x, y, 1, w, ws, None) });
    let v0 = measure(&mut ls, &l.m, &mut gm, &mut ws); let mut step = 0; let mut stopped = !read;
    app.emit("train", json!({"phase": "eval", "step": 0, "val": v0})).ok();
    let mut g = Grads::new(&l.m); let mut opt = AdamW::new(&l.m, 0.0); let mut ema = f32::NAN;
    while step < steps && !stopped && !ls.known() {
        if st.stop.load(Ordering::SeqCst) { stopped = true; break }
        let (x, y) = ls.batch(); let (lr, w) = (ls.lr(step, opts.lr), ls.w);
        let loss = match gm.as_mut() {
            Some(gg) => gg.step(&x, &y, KEEP + 1, w, lr).0,
            None => { g.zero(); let (s, c) = l.m.forward_backward(&x, &y, KEEP + 1, w, &mut ws, Some(&mut g)); opt.step(&mut l.m, &g, lr); (s / c.max(1) as f64) as f32 }
        };
        step += 1; ema = if ema.is_nan() { loss } else { 0.9 * ema + 0.1 * loss }; let secs = t0.elapsed().as_secs_f64();
        app.emit("train", json!({"phase": "step", "step": step, "steps": steps, "loss": loss, "ema": ema, "lr": lr, "secs": secs, "tok_s": (step * (KEEP + 1) * w) as f64 / secs})).ok();
        if step >= 6 && step % 2 == 0 || step == steps { let v = measure(&mut ls, &l.m, &mut gm, &mut ws); app.emit("train", json!({"phase": "eval", "step": step, "val": v})).ok(); }
    }
    if let Some(gg) = gm.as_ref() { gg.download_trainable(&mut l.m) }
    let mut slug: String = l.name.chars().map(|c| if c.is_alphanumeric() || c == '.' || c == '_' { c } else { '-' }).collect(); while slug.contains("--") { slug = slug.replace("--", "-") }
    let out = runs_dir(app).join(format!("{}-{}", slug.trim_matches('-'), stamp())); let v1 = ls.worst(); let n = ls.n; let secs = t0.elapsed().as_secs_f64();
    io::save_adapter_dir(&l.m, &l.name, &out)?;
    fs::write(out.join("lessons.jsonl"), rows.iter().map(|r| r.to_string() + "\n").collect::<String>()).ok();
    write_json(&out.join("train_log.json"), &json!({"title": title, "base": l.dir, "device": dev_label(dev), "lessons": n, "base_val": v0, "best_val": v1, "steps": step, "secs": secs})).ok();
    l.gpu = gm; l.trained = true; l.run = Some(out.clone()); l.title = Some(title.clone());
    let r = json!({"phase": "done", "base_val": v0, "best_val": v1, "steps": step, "stopped": stopped, "held": false, "lessons": n, "title": title, "out": out, "secs": secs});
    app.emit("train", r.clone()).ok(); Ok(r)
}

// ---------- versions trained here ----------

/// The folder of the model a trained version sits on. Its path can change (the app moved, or it runs
/// from a new place at every start), so the name finds it again.
pub fn base_of(app: &AppHandle, run: &Path) -> Res<PathBuf> {
    let log = read_json(&run.join("train_log.json")).unwrap_or_default(); let cfg = read_json(&run.join("adapter_config.json")).unwrap_or_default();
    let name = cfg["base_model_name_or_path"].as_str().unwrap_or("").to_string();
    let tries = [log["base"].as_str().map(PathBuf::from), if name == "Pythia 3M" { demo_dir(app) } else { None }, Some(models_dir(app).join(name.replace('/', "--")))];
    tries.into_iter().flatten().find(|d| d.join("config.json").exists()).ok_or_else(|| format!("This version was trained on {name}, which is not on this computer anymore. Download it again and it will open."))
}
pub fn title_of(run: &Path) -> String {
    let log = read_json(&run.join("train_log.json")).unwrap_or_default();
    if let Some(t) = log["title"].as_str().filter(|t| !t.is_empty()) { return t.into() }
    let n = run.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(); n.rsplit_once('-').map_or(n.clone(), |x| x.0.into())
}
/// When it was trained, in seconds: folder names end with the time in hexadecimal.
fn when_of(run: &Path) -> u64 { run.file_name().and_then(|n| n.to_string_lossy().rsplit_once('-').and_then(|x| u64::from_str_radix(x.1, 16).ok())).unwrap_or(0) }

pub fn trained(app: &AppHandle) -> Vec<Entry> {
    let mut ds: Vec<PathBuf> = fs::read_dir(runs_dir(app)).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.join("adapter_config.json").exists()).collect();
    ds.sort_by_key(|d| std::cmp::Reverse(when_of(d)));
    ds.into_iter().map(|d| {
        let on = read_json(&d.join("adapter_config.json")).and_then(|c| c["base_model_name_or_path"].as_str().map(String::from));
        Entry { name: title_of(&d), size_mb: dir_mb(&d), when: when_of(&d), base: on, dir: d.to_string_lossy().into(), source: "trained" }
    }).collect()
}

/// Give a trained version the name it will have everywhere in the app.
#[tauri::command]
pub async fn rename_run(app: AppHandle, dir: String, title: String) -> Res<String> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?;
        let d = PathBuf::from(&dir); let title: String = title.trim().chars().take(60).collect();
        if d.parent() != Some(runs_dir(&app).as_path()) || !d.join("adapter_config.json").exists() { return Err("not a version trained here".into()) }
        if title.is_empty() { return Err("Give it a name.".into()) }
        let p = d.join("train_log.json"); let mut v = read_json(&p).filter(|v| v.is_object()).unwrap_or_else(|| json!({})); v["title"] = json!(title); write_json(&p, &v)?;
        if let Some(l) = st.lock().cur.as_mut() { if l.run.as_ref() == Some(&d) { l.title = Some(title.clone()) } }
        Ok(title)
    }).await
}
