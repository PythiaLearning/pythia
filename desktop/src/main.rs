#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! Pythia desktop: one window around the engine. Pick a model, give it text,
//! train a LoRA adapter on the CPU or any GPU, talk to it, export it.
//! Every heavy call runs on a worker thread and reports progress as events.

use pythia_core::{
    xarchive,
    chat::{self, ChatTemplate},
    export, gguf, io,
    generate::{generate, Sampler},
    model::{Grads, Model, Ws, TARGETS},
    safetensors::Dt,
    skill::Book,
    train::{evaluate_data, lr_at, sample_data, AdamW, Data},
    util::Rng,
    Tokenizer,
};
use pythia_gpu::{GpuInfo, GpuModel, WFmt};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    fs,
    io::{Read, Write},
    panic::{catch_unwind, AssertUnwindSafe},
    path::{Path, PathBuf},
    sync::{atomic::{AtomicBool, Ordering}, Mutex, MutexGuard, OnceLock},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Emitter, Manager};

mod talk;
mod read;
mod tokens;
mod coin;
mod around;
mod pyth;
mod share;
mod skill;
use talk::Mind;

type Res<T> = Result<T, String>;

// ---------- state ----------

struct Loaded { dir: PathBuf, name: String, m: Model, tok: Tokenizer, tpl: Option<ChatTemplate>, gpu: Option<GpuModel>, run: Option<PathBuf>, trained: bool, title: Option<String>, mind: Mind, /** what visitors of a shared AI are saying to it */ visitor: Mind }
impl Loaded {
    /// The folder of this AI: the version it is, or the model as it was downloaded.
    fn at(&self) -> &Path { self.run.as_ref().unwrap_or(&self.dir) }
    /// Forget the copy on the graphics card, and the conversation that was read with it.
    fn off_gpu(&mut self) { self.gpu = None; self.mind = Mind::default(); self.visitor = Mind::default() }
    /// The tokens that end an answer.
    fn stops(&self) -> Vec<u32> { self.tpl.as_ref().map_or_else(|| self.m.cfg.eos.clone(), |t| t.stop_tokens(&self.tok, &self.m.cfg.eos)) }
    /// Put the weights where the answers will be computed.
    fn ready(&mut self, c: &Compute) -> Res<Dev> {
        let dev = if self.m.cfg.moe.is_some() { Dev::Cpu } else { resolve(c, self.m.n_params()) };
        match dev {
            Dev::Gpu(f) => if self.gpu.as_ref().map_or(true, |g| g.fmt != f) { self.off_gpu(); self.gpu = Some(GpuModel::new(&mut self.m, f)?) },
            Dev::Cpu => pythia_gpu::tail::ready(&mut self.m, c.device != "cpu")?,
        }
        Ok(dev)
    }
    /// Where it answers, in words: a model larger than the free memory says how much of it is kept there.
    fn place(&self, c: &Compute) -> String { if self.m.cfg.moe.is_none() && resolve(c, self.m.n_params()) != Dev::Cpu { return dev_label(resolve(c, self.m.n_params())) } let d = dev_label(Dev::Cpu); self.m.at_hand().map_or(d.clone(), |s| format!("{d} · {s}")) }
    /// How many tokens the model holds at once there.
    fn context(&self, d: Dev) -> usize { match (d, &self.gpu) { (Dev::Gpu(_), Some(g)) => g.context(), _ => self.m.holds() } }
}

#[derive(Clone)]
struct Source { name: String, text: String, jsonl: bool }

#[derive(Clone, Deserialize, Serialize)]
struct Compute { device: String, weights: String }
impl Default for Compute { fn default() -> Self { Compute { device: "auto".into(), weights: "auto".into() } } }

#[derive(Default)]
struct Engine { cur: Option<Loaded>, data: Vec<Source>, compute: Compute }

#[derive(Default)]
struct St { eng: Mutex<Engine>, stop: AtomicBool, busy: AtomicBool, /** a model on its way: the chat goes on meanwhile */ getting: AtomicBool, enough: AtomicBool, /** the AI that visitors can talk to */ share: Mutex<Option<share::Sharing>> }
impl St { fn lock(&self) -> MutexGuard<'_, Engine> { self.eng.lock().unwrap_or_else(|p| p.into_inner()) } }

/// Only one heavy job at a time: loading, training, generating, exporting.
struct Busy<'a>(&'a AtomicBool, /** for a visitor */ bool);
impl<'a> Busy<'a> {
    fn take(b: &'a AtomicBool) -> Res<Busy<'a>> {
        if !b.swap(true, Ordering::SeqCst) { return Ok(Busy(b, false)) }
        // an answer to a visitor makes room for whoever sits here
        if share::GUEST.load(Ordering::SeqCst) {
            share::WANT.fetch_add(1, Ordering::SeqCst); let t = Instant::now(); let mut ok = false;
            while t.elapsed().as_secs() < 20 && (ok || share::GUEST.load(Ordering::SeqCst) || !b.load(Ordering::SeqCst)) { if !b.swap(true, Ordering::SeqCst) { ok = true; break } std::thread::sleep(std::time::Duration::from_millis(3)) }
            share::WANT.fetch_sub(1, Ordering::SeqCst); if ok { return Ok(Busy(b, false)) }
        }
        Err("Pythia is still busy with the previous task.".into())
    }
    fn take_for_guest(b: &'a AtomicBool) -> Res<Busy<'a>> { if b.swap(true, Ordering::SeqCst) { Err("busy".into()) } else { share::GUEST.store(true, Ordering::SeqCst); Ok(Busy(b, true)) } }
}
impl Drop for Busy<'_> { fn drop(&mut self) { if self.1 { share::GUEST.store(false, Ordering::SeqCst) } self.0.store(false, Ordering::SeqCst) } }

fn panic_msg(e: Box<dyn std::any::Any + Send>) -> String {
    e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "internal error".into())
}
/// Run `f` on a worker thread; a panic comes back as an error instead of closing the app.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Res<T> + Send + 'static) -> Res<T> {
    tauri::async_runtime::spawn_blocking(move || catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|e| Err(panic_msg(e))))
        .await.map_err(|e| e.to_string())?
}

static GPU: OnceLock<Result<GpuInfo, String>> = OnceLock::new();
fn gpu_info() -> &'static Result<GpuInfo, String> { GPU.get_or_init(pythia_gpu::probe) }

// ---------- hardware and compute choice ----------

#[derive(Serialize)]
struct Hw { gpu: Option<GpuView>, gpu_error: Option<String>, threads: usize, os: &'static str, ram_gb: Option<f64>, vram_gb: Option<f64>, /** free where the models go */ disk_gb: Option<f64> }
#[derive(Serialize)]
struct GpuView { name: String, backend: String, kind: String, max_buffer_mb: u64 }

#[tauri::command]
async fn hardware(app: AppHandle) -> Res<Hw> {
    blocking(move || {
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let (gpu, gpu_error) = match gpu_info() {
            Ok(i) => (Some(GpuView { name: i.name.clone(), backend: i.backend.clone(), kind: i.kind.clone(), max_buffer_mb: i.max_buffer_mb }), None),
            Err(e) => (None, Some(e.clone())),
        };
        let vram_gb = gpu.as_ref().and_then(|g| pythia_gpu::pc::vram_gb(&g.name, &g.kind));
        Ok(Hw { gpu, gpu_error, threads, os: std::env::consts::OS, ram_gb: pythia_gpu::pc::ram_gb(), vram_gb, disk_gb: pythia_gpu::pc::disk_gb(&runs_dir(&app)) })
    }).await
}

/// Weight format for the GPU when left on auto: keep the base under ~3 GB.
fn auto_format(params: usize) -> WFmt {
    let p = params as f64;
    if p * 2.0 <= 3e9 { WFmt::F16 } else if p * WFmt::Q8.bytes_per_weight() <= 3e9 { WFmt::Q8 } else { WFmt::Q4 }
}
fn real_gpu() -> bool { matches!(gpu_info(), Ok(i) if i.kind != "software") }

#[derive(Clone, Copy, PartialEq)]
enum Dev { Cpu, Gpu(WFmt) }
fn resolve(c: &Compute, params: usize) -> Dev {
    // small models are faster on the CPU: each GPU dispatch has a fixed cost
    let gpu = match c.device.as_str() { "gpu" => true, "cpu" => false, _ => params >= 50_000_000 && gpu_info().as_ref().is_ok_and(|i| i.kind != "software" && pythia_gpu::pc::card_holds(i, params)) };
    if !gpu { return Dev::Cpu; }
    Dev::Gpu(match c.weights.as_str() { "auto" | "" => auto_format(params), w => WFmt::parse(w).unwrap_or(WFmt::F16) })
}
fn dev_label(d: Dev) -> String {
    match d {
        Dev::Cpu => format!("CPU · {} threads", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)),
        Dev::Gpu(f) => format!("{} · {}", gpu_info().as_ref().map(|i| i.name.clone()).unwrap_or_else(|_| "GPU".into()), f.tag()),
    }
}

#[tauri::command]
async fn set_compute(app: AppHandle, device: String, weights: String) -> Res<String> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?;
        let mut e = st.lock(); let other = e.compute.device != device; e.compute = Compute { device, weights }; if other { if let Some(l) = e.cur.as_mut() { if l.m.is_big() { l.m.unquicken(); l.mind = Mind::default(); l.visitor = Mind::default() } } }
        let params = e.cur.as_ref().map(|l| l.m.n_params()).unwrap_or(0); let d = resolve(&e.compute, params);
        if let Some(l) = e.cur.as_mut() { if let (Some(g), Dev::Gpu(f)) = (&l.gpu, d) { if g.fmt != f { l.off_gpu() } } }
        Ok(dev_label(d))
    }).await
}

/// Put the weights where the answers are computed, before the first question asks for them.
#[tauri::command]
async fn warm(app: AppHandle) -> Res<String> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; let mut g = st.lock(); let e = &mut *g;
        let l = e.cur.as_mut().ok_or("Open a model first.")?; l.ready(&e.compute)?; Ok(l.place(&e.compute))
    }).await
}

// ---------- models ----------

/// Where the app keeps its things. A test has a folder of its own, also on Windows, where the system gives everybody the same.
fn data_dir(app: &AppHandle) -> PathBuf { if let Some(d) = std::env::var_os("PYTHIA_HOME").filter(|_| cfg!(feature = "selftest")) { return d.into() } app.path().app_data_dir().unwrap_or_else(|_| PathBuf::from(".")) }
fn models_dir(app: &AppHandle) -> PathBuf { data_dir(app).join("models") }
fn runs_dir(app: &AppHandle) -> PathBuf { data_dir(app).join("runs") }
fn demo_dir(app: &AppHandle) -> Option<PathBuf> {
    let mut c = vec![];
    if let Ok(r) = app.path().resource_dir() { c.push(r.join("models").join("base-3m")) }
    c.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("learn").join("base-3m"));
    c.into_iter().find(|p| p.join("config.json").exists())
}
fn dir_mb(d: &Path) -> f64 {
    fs::read_dir(d).map(|it| it.flatten().filter_map(|e| e.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len()).sum::<u64>() as f64 / 1e6).unwrap_or(0.0)
}

#[derive(Serialize)]
struct Entry { name: String, dir: String, source: &'static str, size_mb: f64, when: u64, base: Option<String> }

#[tauri::command]
fn list_models(app: AppHandle) -> Vec<Entry> {
    let mut v = vec![];
    if let Some(d) = demo_dir(&app) { v.push(Entry { name: "Pythia 3M".into(), dir: d.to_string_lossy().into(), source: "built-in", size_mb: dir_mb(&d), when: 0, base: None }) }
    if let Ok(it) = fs::read_dir(models_dir(&app)) {
        let mut ds: Vec<PathBuf> = it.flatten().map(|e| e.path()).filter(|p| p.join("config.json").exists()).collect(); ds.sort();
        for d in ds { let n = d.file_name().unwrap().to_string_lossy().replacen("--", "/", 1); v.push(Entry { name: n, size_mb: dir_mb(&d), dir: d.to_string_lossy().into(), source: "downloaded", when: 0, base: None }) }
    }
    v.extend(talk::trained(&app)); v
}

#[derive(Serialize)]
struct ModelInfo { name: String, dir: String, arch: String, params: usize, layers: usize, dim: usize, heads: usize, kv_heads: usize, vocab: usize,
    context: usize, mem_mb: Vec<(String, f64)>, ram_mb: f64, /** to answer on the processor: bits, and what they take */ cpu_bits: u32, cpu_mb: f64, recommended: String, device: String, adapter: bool, chat: bool, /** a mixture of experts: on the processor, and not taught yet */ moe: bool, run: Option<String>, title: Option<String> }

fn info(l: &Loaded, c: &Compute) -> ModelInfo {
    let m = &l.m; let p = m.n_params();
    let mem_mb = [WFmt::F32, WFmt::F16, WFmt::Q8, WFmt::Q4].iter().map(|f| (f.tag().to_string(), p as f64 * f.bytes_per_weight() / 1e6)).collect();
    ModelInfo { name: l.name.clone(), dir: l.dir.to_string_lossy().into(), arch: m.cfg.arch.clone(), params: p, layers: m.cfg.layers, dim: m.cfg.dim,
        heads: m.cfg.heads, kv_heads: m.cfg.kv_heads, vocab: m.cfg.vocab, context: m.cfg.max_pos, mem_mb, ram_mb: p as f64 * 4.0 / 1e6, cpu_bits: m.kept().0, cpu_mb: m.kept().1 as f64 / 1e6,
        recommended: auto_format(p).tag().into(), device: l.place(c), adapter: l.trained, chat: l.tpl.is_some(), moe: m.cfg.moe.is_some(),
        run: l.run.as_ref().map(|r| r.to_string_lossy().into()), title: l.title.clone() }
}

#[tauri::command]
async fn open_model(app: AppHandle, dir: String) -> Res<ModelInfo> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?;
        let d = PathBuf::from(&dir);
        // a version trained here is an adapter: open the model it sits on, then put the adapter back
        let run = if d.join("adapter_config.json").exists() { Some(d.clone()) } else { None };
        let d = match &run { Some(r) => talk::base_of(&app, r)?, None => d };
        if !d.join("config.json").exists() { return Err("This folder has no config.json. Pick a Hugging Face model folder.".into()) }
        st.lock().cur = None; // free the previous model first
        // matrices stay in the files until a device needs them: the GPU streams them, the CPU reads them all
        let (mut m, tok) = io::load_dir_lazy(&d)?; let tpl = ChatTemplate::from_dir(&d)?;
        let name = if Some(&d) == demo_dir(&app).as_ref() { "Pythia 3M".to_string() } else { d.file_name().map(|s| s.to_string_lossy().replacen("--", "/", 1)).unwrap_or_else(|| "model".into()) };
        if let Some(r) = &run { io::load_adapter_dir(&mut m, r)? }
        let mut e = st.lock();
        let l = Loaded { dir: d, name, m, tok, tpl, gpu: None, trained: run.is_some(), title: run.as_deref().map(talk::title_of), run, mind: Mind::default(), visitor: Mind::default() }; share::opened(&app, &share::id(&l), None);
        let i = info(&l, &e.compute); e.cur = Some(l); Ok(i)
    }).await
}

const LOST: &str = "The connection was lost. What is already here is kept.";
/// Download a model from Hugging Face (or the mirror in HF_ENDPOINT) into the app's model folder.
/// What was already received is kept: after a stop or a cut, it goes on from there.
#[tauri::command]
async fn download_model(app: AppHandle, repo: String) -> Res<String> {
    blocking(move || {
        let st = app.state::<St>(); if st.getting.load(Ordering::SeqCst) { return Err("Another model is still on its way.".into()) } let _b = Busy::take(&st.getting)?; st.enough.store(false, Ordering::SeqCst);
        let repo = repo.trim().trim_matches('/').to_string();
        if repo.split('/').count() != 2 || repo.contains("..") { return Err("Use the form organisation/model, for example Qwen/Qwen2.5-0.5B-Instruct.".into()) }
        io::room_for(&repo)?;
        let base = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into());
        let out = models_dir(&app).join(repo.replace('/', "--")); fs::create_dir_all(&out).map_err(|e| e.to_string())?;
        let from = |url: String, f: &str, required: bool| -> Res<bool> {
            let dest = out.join(f); if dest.exists() { return Ok(true) }
            let tmp = out.join(format!("{f}.part")); let (mut last, mut tries) = (Instant::now(), 0); let mut done;
            loop {
                let had = fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0); let mut req = ureq::get(&url); if had > 0 { req = req.set("Range", &format!("bytes={had}-")) }
                if let Ok(t) = std::env::var("HF_TOKEN") { req = req.set("Authorization", &format!("Bearer {t}")) }
                let r = match req.call() {
                    Ok(r) => r,
                    Err(ureq::Error::Status(404, _)) if !required => return Ok(false),
                    Err(ureq::Error::Status(416, _)) if had > 0 => { fs::remove_file(&tmp).ok(); tries += 1; if tries > 4 { return Err(format!("{f}: the server does not send it")) } continue }
                    Err(ureq::Error::Status(401 | 403, _)) => return Err(format!("{repo} needs a Hugging Face account and accepted terms. Set HF_TOKEN and try again.")),
                    Err(ureq::Error::Status(404, _)) => return Err(format!("{repo} is not on Hugging Face, or it has no {f}.")),
                    Err(e) => { tries += 1; if tries > 4 || st.enough.load(Ordering::SeqCst) { eprintln!("{url}: {e}"); return Err(if st.enough.load(Ordering::SeqCst) { "Download stopped." } else { LOST }.into()) } std::thread::sleep(std::time::Duration::from_secs(tries)); continue }
                };
                let on = r.status() == 206; done = if on { had } else { 0 }; let total = r.header("Content-Length").and_then(|x| x.parse::<u64>().ok()).map_or(0, |n| n + done);
                let mut w = fs::OpenOptions::new().create(true).write(true).append(on).truncate(!on).open(&tmp).map_err(|e| e.to_string())?; let mut rd = r.into_reader(); let mut buf = vec![0u8; 1 << 20];
                let cut = loop {
                    if st.enough.load(Ordering::SeqCst) { return Err("Download stopped.".into()) }
                    let n = match rd.read(&mut buf) { Ok(0) => break total > 0 && done < total, Ok(n) => n, Err(_) => break true };
                    w.write_all(&buf[..n]).map_err(|e| if e.raw_os_error() == Some(if cfg!(windows) { 112 } else { 28 }) { "There is no room left on the disk.".to_string() } else { e.to_string() })?; done += n as u64; tries = 0;
                    if last.elapsed().as_millis() > 150 { last = Instant::now(); app.emit("download", json!({"file": f, "done": done, "total": total})).ok(); }
                };
                if !cut { break } tries += 1; if tries > 4 { return Err(LOST.into()) } std::thread::sleep(std::time::Duration::from_secs(tries));
            }
            fs::rename(&tmp, &dest).map_err(|e| e.to_string())?;
            app.emit("download", json!({"file": f, "done": done, "total": done})).ok(); Ok(true)
        };
        let get = |f: &str, required: bool| from(format!("{base}/{repo}/resolve/main/{f}"), f, required);
        get("config.json", true)?; get("tokenizer.json", true)?;
        for f in ["tokenizer_config.json", "chat_template.jinja", "generation_config.json", "special_tokens_map.json"] { get(f, false)?; }
        // a line that is cut stops here: only a file that is not there, or not right, sends us to the larger ones
        let small = match io::light(&repo) { Some(l) if !out.join("model.safetensors").exists() => from(format!("{base}/{l}"), "model.gguf", false)? && io::check(&out).map_err(|_| fs::remove_file(out.join("model.gguf"))).is_ok(), _ => false };
        if small { io::load_config(&out)?; return Ok(out.to_string_lossy().into()) }
        if get("model.safetensors.index.json", false)? { for p in io::weight_files(&out)? { get(&p.file_name().unwrap().to_string_lossy(), true)?; } } else { get("model.safetensors", true)?; }
        io::load_config(&out)?; // fails early on architectures the engine does not support
        Ok(out.to_string_lossy().into())
    }).await
}
#[tauri::command]
fn download_stop(app: AppHandle) { app.state::<St>().enough.store(true, Ordering::SeqCst) }

// ---------- data ----------

#[derive(Serialize)]
struct DataInfo { sources: Vec<(String, usize, bool)>, chars: usize, tokens: Option<usize> }

fn data_info(e: &Engine) -> DataInfo {
    // exactly what training will see: conversations rendered with the chat template, documents joined
    let tokens = e.cur.as_ref().and_then(|l| build_data(&l.tok, l.tpl.as_ref(), eos_of(&l.m, &l.tok), &e.data).ok()).map(|(d, held)| d.train.len() + if held { d.val.len() } else { 0 });
    DataInfo { sources: e.data.iter().map(|s| (s.name.clone(), s.text.chars().count(), s.jsonl)).collect(), chars: e.data.iter().map(|s| s.text.len()).sum(), tokens }
}

#[tauri::command]
async fn add_data(app: AppHandle, paths: Vec<String>, text: Option<String>) -> Res<DataInfo> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?;
        let mut add = vec![];
        for p in paths {
            let p = PathBuf::from(p);
            let files: Vec<PathBuf> = if p.is_dir() { fs::read_dir(&p).map_err(|e| e.to_string())?.flatten().map(|e| e.path()).filter(|f| f.is_file()).collect() } else { vec![p] };
            for f in files {
                let ext = f.extension().map(|x| x.to_string_lossy().to_lowercase()).unwrap_or_default();
                if ext == "zip" || ext == "js" {
                    let files = if ext == "zip" { xarchive::read_zip(&f)? } else { vec![fs::read_to_string(&f).unwrap_or_default()] };
                    if files.iter().all(|t| xarchive::is_posts_js(t)) {
                        let p = xarchive::posts(&files)?;
                        if p.is_empty() { return Err("This X archive holds no posts of your own to learn from.".into()) }
                        add.push(Source { name: format!("X archive, {} posts", p.len()), text: p.join("\n"), jsonl: false }); continue;
                    }
                }
                if !["txt", "md", "markdown", "jsonl", "csv", "json", "html", "rs", "py", "js", "ts", "sol"].contains(&ext.as_str()) { continue }
                let b = fs::read(&f).map_err(|e| format!("{}: {e}", f.display()))?;
                let Ok(t) = String::from_utf8(b) else { continue };
                add.push(Source { name: f.file_name().unwrap().to_string_lossy().into(), text: t, jsonl: ext == "jsonl" });
            }
        }
        if let Some(t) = text { if !t.trim().is_empty() { add.push(Source { name: PASTED.into(), text: t, jsonl: false }) } }
        if add.is_empty() { return Err("No readable text found. Use .txt, .md or .jsonl files, or your X archive (.zip).".into()) }
        let mut e = st.lock(); e.data.extend(add); Ok(data_info(&e))
    }).await
}

#[tauri::command]
async fn clear_data(app: AppHandle) -> Res<DataInfo> {
    blocking(move || { let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; let mut e = st.lock(); e.data.clear(); Ok(data_info(&e)) }).await
}

fn eos_of(m: &Model, tok: &Tokenizer) -> Option<u32> { m.cfg.eos.first().cloned().or(tok.token_id("<|endoftext|>")).or(tok.token_id("</s>")) }

/// How the name of a source starts when it comes from a chat.
const LESSON: &str = "Chat: ";
const PASTED: &str = "Pasted text";
/// A few conversations are lessons: every one of them is learned from, none is set aside.
const FEW: usize = 10;

/// The training text, and whether a part of it is held out. With nothing but a few lessons there is
/// nothing to hold out: progress is then measured on the lessons themselves.
fn build_data(tok: &Tokenizer, tpl: Option<&ChatTemplate>, eos: Option<u32>, src: &[Source]) -> Res<(Data, bool)> {
    let mut d = Data::default(); let mut plain: Vec<(usize, usize)> = vec![];
    for s in src {
        if s.jsonl && chat::is_chat_jsonl(&s.text) {
            let t = tpl.ok_or_else(|| format!("{} holds conversations, but this model has no chat template. Pick an Instruct model.", s.name))?;
            let few = s.text.lines().filter(|l| !l.trim().is_empty()).count() < FEW;
            let x = Data::from_chat_jsonl(tok, t, &s.text, if few { 0.0 } else { 0.1 }).map_err(|e| format!("{}: {e}", s.name))?;
            let off = d.train.len(); d.starts.extend(x.starts.iter().map(|s| s + off)); let voff = d.val.len(); d.val_starts.extend(x.val_starts.iter().map(|s| s + voff)); d.train.extend(x.train); d.train_mask.extend(x.train_mask); d.val.extend(x.val); d.val_mask.extend(x.val_mask); continue;
        }
        // one example per line for lists of short posts, otherwise paragraphs
        let per_line = !s.text.contains("\n\n") && s.text.lines().count() > 20;
        let x = if s.jsonl { Data::from_jsonl(tok, &s.text, eos, 0.1)? } else { Data::from_text(tok, &s.text, eos, per_line, 0.1) };
        plain.push((d.train.len(), d.train.len() + x.train.len()));
        d.train.extend(x.train); d.train_mask.extend(x.train_mask); d.val.extend(x.val); d.val_mask.extend(x.val_mask);
    }
    // conversations start their windows at their beginning; when mixed with plain text, the text gets window starts too
    if !d.starts.is_empty() { for (a, b) in plain { let mut p = a; while p < b { d.starts.push(p); p += 256 } } d.starts.sort_unstable() }
    let held = !d.val.is_empty() || d.starts.is_empty();
    if !held { d.val = d.train.clone(); d.val_mask = d.train_mask.clone(); d.val_starts = d.starts.clone() }
    Ok((d, held))
}

// ---------- training ----------

#[derive(Deserialize)]
struct TrainOpts { steps: usize, rank: usize, lr: f32, seq: usize, batch: usize, /** go on from what this version already learned */ #[serde(default)] resume: bool, /** only the lessons that come from chats */ #[serde(default)] lessons: bool }

fn eval_now(m: &Model, gm: Option<&mut GpuModel>, d: &Data, t: usize, b: usize, ws: &mut Ws) -> f32 {
    match gm { Some(g) => g.evaluate_data(d, t, b), None => evaluate_data(m, d, t, b, ws) }
}
/// What to call a new version: after its text, or the next number of the version it goes on from.
fn next_title(from: Option<&str>, model: &str, data: &[Source]) -> String {
    if let Some(t) = from {
        return match t.rsplit_once(' ').and_then(|(a, n)| n.parse::<u32>().ok().map(|n| (a, n))) { Some((a, n)) if (2..1000).contains(&n) => format!("{a} {}", n + 1), _ => format!("{t} 2") };
    }
    let n = data.first().map(|s| s.name.as_str()).unwrap_or("");
    if n.is_empty() || n == PASTED || n.starts_with(LESSON) { return format!("My {}", model.rsplit('/').next().unwrap_or(model)) }
    let n = n.rsplit_once('.').filter(|x| x.1.len() <= 8 && !x.1.contains(' ')).map_or(n, |x| x.0);
    let n: String = n.trim().chars().take(40).collect(); n
}
fn stamp() -> String { let s = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0); format!("{s:x}") }

#[tauri::command]
async fn train(app: AppHandle, opts: TrainOpts) -> Res<serde_json::Value> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; st.stop.store(false, Ordering::SeqCst);
        let mut guard = st.lock(); let e = &mut *guard;
        let l = e.cur.as_mut().ok_or("Open a model first.")?; l.m.can_learn()?;
        if e.data.is_empty() { return Err("Add some text to learn from first.".into()) }
        let (data, held) = build_data(&l.tok, l.tpl.as_ref(), eos_of(&l.m, &l.tok), &e.data)?;
        // a handful of answers to get right is another job than learning from a body of text
        if opts.lessons || !held { return talk::learn(&app, &st, e, &opts) }
        let (b, t, steps) = (opts.batch.clamp(1, 64), opts.seq.clamp(16, l.m.cfg.max_pos), opts.steps.clamp(1, 100_000));
        if data.starts.is_empty() && data.train.len() < t + 2 { return Err(format!("Not enough text yet: {} tokens, the model needs more than {t}. Add more, or lower the context length.", data.train.len())) }
        if data.val.len() < 2 { return Err("Not enough text to keep a held-out part for measuring progress. Add a little more.".into()) }

        let title = next_title(if opts.resume && l.trained { l.title.as_deref() } else { None }, &l.name, &e.data);
        let from = share::id(l); let known = l.run.take().filter(|_| opts.resume && l.trained).and_then(|r| fs::read(r.join("lessons.jsonl")).ok());
        if !(opts.resume && l.trained && l.m.lora_r > 0) { l.m.remove_lora(); l.m.add_lora(opts.rank.clamp(1, 256), 2.0 * opts.rank as f32, &TARGETS, 0) }
        l.off_gpu(); l.trained = false; l.title = None;
        if l.m.cfg.moe.is_some() { return Err("This AI learns from answers you correct in the chat. To learn from whole texts, take a smaller one.".into()) }
        let dev = resolve(&e.compute, l.m.n_params());
        if dev == Dev::Cpu { l.m.settle()? }
        let mut gm = match dev { Dev::Gpu(f) => Some(GpuModel::new(&mut l.m, f)?), Dev::Cpu => None };
        let mut slug: String = l.name.chars().map(|c| if c.is_alphanumeric() || c == '.' || c == '_' { c } else { '-' }).collect();
        while slug.contains("--") { slug = slug.replace("--", "-") }
        let out = runs_dir(&app).join(format!("{}-{}", slug.trim_matches('-'), stamp()));
        let trainable: Vec<usize> = (0..l.m.p.len()).filter(|&i| l.m.train[i]).collect();
        app.emit("train", json!({"phase": "start", "device": dev_label(dev), "steps": steps, "trainable": l.m.n_trainable(), "params": l.m.n_params(),
            "train_tokens": data.train.len(), "val_tokens": data.val.len(), "held": true})).ok();

        let mut ws = Ws::new(); let mut g = Grads::new(&l.m); let mut opt = AdamW::new(&l.m, 0.0); let mut rng = Rng::new(1);
        let eb = b.max(4); let warm = 10.min(steps / 2); let every = (steps / 12).clamp(5, 100);
        let v0 = eval_now(&l.m, gm.as_mut(), &data, t, eb, &mut ws);
        app.emit("train", json!({"phase": "eval", "step": 0, "val": v0})).ok();
        let (mut x, mut y) = (vec![], vec![]); let t0 = Instant::now(); let mut ema = f32::NAN; let mut best = v0; let mut best_p: Option<Vec<Vec<f32>>> = None;
        let mut log = vec![json!({"step": 0, "val": v0})]; let mut step = 0; let mut stopped = false; let mut last_eval = 0;
        while step < steps {
            if st.stop.load(Ordering::SeqCst) { stopped = true; break }
            let lr = lr_at(step, steps, warm, opts.lr);
            sample_data(&data, b, t, &mut rng, &mut x, &mut y);
            let (loss, gn) = match gm.as_mut() {
                Some(gg) => gg.step(&x, &y, b, t, lr),
                None => { g.zero(); let (s, c) = l.m.forward_backward(&x, &y, b, t, &mut ws, Some(&mut g)); let gn = opt.step(&mut l.m, &g, lr); ((s / c.max(1) as f64) as f32, gn) }
            };
            step += 1; ema = if ema.is_nan() { loss } else { 0.9 * ema + 0.1 * loss };
            let secs = t0.elapsed().as_secs_f64();
            app.emit("train", json!({"phase": "step", "step": step, "steps": steps, "loss": loss, "ema": ema, "lr": lr, "grad": gn, "secs": secs, "tok_s": (step * b * t) as f64 / secs})).ok();
            if step % every == 0 || step == steps {
                let v = eval_now(&l.m, gm.as_mut(), &data, t, eb, &mut ws); last_eval = step;
                app.emit("train", json!({"phase": "eval", "step": step, "val": v})).ok(); log.push(json!({"step": step, "train": ema, "val": v, "secs": secs}));
                if v < best { best = v; if let Some(gg) = gm.as_ref() { gg.download_trainable(&mut l.m) } best_p = Some(trainable.iter().map(|&i| l.m.p[i].clone()).collect()); }
            }
        }
        if stopped && step > last_eval && step > 0 {
            let v = eval_now(&l.m, gm.as_mut(), &data, t, eb, &mut ws);
            app.emit("train", json!({"phase": "eval", "step": step, "val": v})).ok();
            if v < best { best = v; if let Some(gg) = gm.as_ref() { gg.download_trainable(&mut l.m) } best_p = Some(trainable.iter().map(|&i| l.m.p[i].clone()).collect()); }
        }
        // keep the checkpoint that did best on the held-out text
        match best_p { Some(bp) => { for (k, &i) in trainable.iter().enumerate() { l.m.p[i] = bp[k].clone() } if let Some(gg) = gm.as_ref() { gg.upload_trainable(&l.m) } }
            None => if let Some(gg) = gm.as_ref() { gg.download_trainable(&mut l.m) } }
        io::save_adapter_dir(&l.m, &l.name, &out)?;
        if let Some(b) = known { fs::write(out.join("lessons.jsonl"), b).ok(); } // what its chats taught it stays on the list, and its skills stay with it
        Book::read(Path::new(&from)).write(&out).ok();
        fs::write(out.join("train_log.json"), serde_json::to_string_pretty(&json!({"title": title, "base": l.dir, "device": dev_label(dev), "base_val": v0, "best_val": best, "log": log})).unwrap()).ok();
        l.gpu = gm; l.trained = true; l.run = Some(out.clone()); l.title = Some(title.clone()); share::opened(&app, &share::id(l), opts.resume.then_some(&from[..]));
        let r = json!({"phase": "done", "base_val": v0, "best_val": best, "steps": step, "stopped": stopped, "held": true, "title": title, "out": out, "secs": t0.elapsed().as_secs_f64()});
        app.emit("train", r.clone()).ok(); Ok(r)
    }).await
}

#[tauri::command]
fn stop(app: AppHandle) { app.state::<St>().stop.store(true, Ordering::SeqCst) }

// ---------- talking to it ----------

#[derive(Deserialize)]
struct GenOpts { id: String, prompt: String, max: usize, temperature: f32, top_p: f32, adapter: bool, #[serde(default)] chat: bool, #[serde(default)] system: String }

#[tauri::command]
async fn generate_text(app: AppHandle, opts: GenOpts) -> Res<String> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; st.stop.store(false, Ordering::SeqCst);
        let mut guard = st.lock(); let e = &mut *guard;
        let l = e.cur.as_mut().ok_or("Open a model first.")?;
        let use_ad = opts.adapter && l.trained; let dev = l.ready(&e.compute)?;
        let (ids, stops) = match (&l.tpl, opts.chat) {
            (Some(t), true) => {
                let mut msgs = vec![]; if !opts.system.trim().is_empty() { msgs.push(json!({"role": "system", "content": opts.system})) }
                msgs.push(json!({"role": "user", "content": opts.prompt}));
                (l.tok.encode(&t.render(&serde_json::Value::Array(msgs), None, true)?, false), t.stop_tokens(&l.tok, &l.m.cfg.eos))
            }
            _ => (l.tok.encode(&opts.prompt, true), l.m.cfg.eos.clone()),
        };
        let ctx = l.context(dev);
        let room = ctx.saturating_sub(ids.len() + 1); if room == 0 { return Err("The prompt is longer than the model's context.".into()) }
        let s = Sampler { temperature: opts.temperature.max(0.0), top_k: 50, top_p: opts.top_p.clamp(0.05, 1.0), repeat_penalty: l.m.held_back() };
        let tok = &l.tok; let stop = &st.stop; let mut acc: Vec<u32> = vec![];
        let mut on = |t: u32| { acc.push(t); let txt = tok.decode(&acc, true); if !txt.ends_with('\u{FFFD}') { app.emit("gen", json!({"id": opts.id, "text": txt})).ok(); } !stop.load(Ordering::SeqCst) };
        let max = opts.max.min(room);
        let out = match dev {
            Dev::Gpu(_) => {
                let g = l.gpu.as_mut().unwrap(); g.lora_on = use_ad && l.m.lora_r > 0; let o = g.generate(&ids, max, &s, 0, &stops, &mut on); g.lora_on = l.m.lora_r > 0; o
            }
            Dev::Cpu => { let on0 = l.m.lora_on; l.m.lora_on = use_ad && l.m.lora_r > 0; let o = generate(&mut l.m, &ids, max, &s, 0, &stops, &mut on); l.m.lora_on = on0; o }
        };
        Ok(l.tok.decode(&out, true))
    }).await
}

// ---------- export ----------

/// The before and after image drawn by the page, saved where the person chose.
/// Can this computer train a model, and how large a one? A real training run of a few seconds.
#[tauri::command]
async fn pc_test(app: AppHandle) -> Res<serde_json::Value> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?; let mut e = st.lock(); if let Some(l) = e.cur.as_mut() { l.off_gpu() } // the card is given back first
        pythia_gpu::pc::measure(&mut |s, v| { app.emit("pc", json!({"text": s, "at": v})).ok(); })
    }).await
}
/// Open X in the user's browser with a text ready. They read it and post it themselves.
#[tauri::command]
fn post_on_x(text: String) -> Res<()> {
    let q: String = text.chars().take(600).collect::<String>().bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect(); browse(&format!("https://x.com/intent/post?text={q}"))
}
/// Open a page in the user's browser.
fn browse(url: &str) -> Res<()> {
    let (cmd, args): (&str, Vec<&str>) = if cfg!(windows) { ("rundll32", vec!["url.dll,FileProtocolHandler", url]) } else if cfg!(target_os = "macos") { ("open", vec![url]) } else { ("xdg-open", vec![url]) };
    std::process::Command::new(cmd).args(args).spawn().map(|_| ()).map_err(|e| format!("The browser did not open: {e}"))
}

/// What the studio made, where the person said: a picture, a film, a model or a text, and nothing else.
#[tauri::command]
fn studio_save(r: tauri::ipc::Request<'_>) -> Res<()> {
    let path = r.headers().get("path").and_then(|p| p.to_str().ok()).map(plain).ok_or("no name for the file")?; let tauri::ipc::InvokeBody::Raw(b) = r.body() else { return Err("nothing to save".into()) };
    if !kept(&path, b) { return Err("this is not what the name of the file says".into()) } fs::write(&path, b).map_err(|e| format!("{path}: {e}"))
}
/// %C3%A9 back to é.
fn plain(s: &str) -> String { let b = s.as_bytes(); let (mut o, mut i) = (vec![], 0); while i < b.len() { match (b[i], s.get(i + 1..i + 3).and_then(|h| u8::from_str_radix(h, 16).ok())) { (b'%', Some(x)) => { o.push(x); i += 3 } _ => { o.push(b[i]); i += 1 } } } String::from_utf8_lossy(&o).into_owned() }
fn kept(path: &str, b: &[u8]) -> bool { match Path::new(path).extension().and_then(|x| x.to_str()).map(|x| x.to_lowercase()).as_deref() { Some("png") => b.starts_with(b"\x89PNG"), Some("mp4") => b.len() > 32 && &b[4..8] == b"ftyp", Some("glb") => b.starts_with(b"glTF"), Some("phi") => std::str::from_utf8(b).is_ok(), Some("svg") => b.starts_with(b"<?xml") && std::str::from_utf8(b).is_ok_and(|s| s.trim_end().ends_with("</svg>")), Some("dxf") => b.starts_with(b"0\nSECTION") && b.ends_with(b"EOF\n"), _ => false } }

/// The film of a token, made in the page: an mp4 and nothing else.
#[tauri::command]
fn save_film(path: String, mp4: Vec<u8>) -> Res<()> { if mp4.len() < 32 || &mp4[4..8] != b"ftyp" || !path.to_lowercase().ends_with(".mp4") { return Err("not an mp4 video".into()) } std::fs::write(&path, mp4).map_err(|e| e.to_string()) }
#[tauri::command]
async fn save_card(path: String, png: Vec<u8>) -> Res<()> {
    if !png.starts_with(b"\x89PNG") { return Err("not a PNG image".into()) }
    fs::write(&path, png).map_err(|e| format!("{path}: {e}"))
}

#[tauri::command]
async fn export_model(app: AppHandle, kind: String, dest: String, weights: Option<String>) -> Res<String> {
    blocking(move || {
        let st = app.state::<St>(); let _b = Busy::take(&st.busy)?;
        let e = st.lock(); let l = e.cur.as_ref().ok_or("Open a model first.")?;
        if !l.trained && kind == "adapter" { return Err("Train first: there is no adapter yet.".into()) }
        let dest = PathBuf::from(dest);
        let w = |p: &Path, b: &[u8]| fs::write(p, b).map_err(|e| format!("{}: {e}", p.display()));
        match kind.as_str() {
            "adapter" => { io::save_adapter_dir(&l.m, &l.name, &dest)?; }
            "merged" => {
                fs::create_dir_all(&dest).map_err(|e| e.to_string())?;
                let mut m = l.m.clone(); if m.lora_r > 0 && l.trained { m.merge_lora() }
                w(&dest.join("model.safetensors"), &export::save_model(&m, Dt::BF16))?;
                io::copy_model_files(&m, &l.dir, &dest)?;
            }
            "gguf" => {
                let mut m = l.m.clone(); if !l.trained { m.remove_lora() }
                let b = gguf::write_fmt(&m, &l.tok, &l.name, weights.as_deref().and_then(gguf::Fmt::parse).unwrap_or(gguf::Fmt::F16), l.tpl.as_ref().map(|t| t.source.as_str())); w(&dest, &b)?;
                if let (Some(dir), Some(f)) = (dest.parent(), dest.file_name()) {
                    let mf = dir.join("Modelfile"); if !mf.exists() { w(&mf, format!("FROM ./{}\n", f.to_string_lossy()).as_bytes())? }
                }
            }
            _ => return Err(format!("unknown export {kind}")),
        }
        Ok(dest.to_string_lossy().into())
    }).await
}

#[tauri::command]
fn status(app: AppHandle) -> serde_json::Value {
    let st = app.state::<St>();
    if st.busy.load(Ordering::SeqCst) { return json!({"busy": true}) }
    let e = st.lock();
    json!({"busy": false, "model": e.cur.as_ref().map(|l| info(l, &e.compute)), "run": e.cur.as_ref().and_then(|l| l.run.clone()), "compute": e.compute,
        "data": data_info(&e), "runs_dir": runs_dir(&app), "models_dir": models_dir(&app)})
}

#[cfg(feature = "selftest")]
mod selftest {
    //! End-to-end check of the real app: the page's own `__selftest` clicks through every step.
    use tauri::{AppHandle, Manager};
    fn dir() -> std::path::PathBuf { std::env::var("PYTHIA_SELFTEST_DIR").map(Into::into).unwrap_or_else(|_| std::env::temp_dir().join("pythia-selftest")) }
    fn note(line: &str) { use std::io::Write; println!("[selftest] {line}"); std::fs::create_dir_all(dir()).ok(); if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir().join("log.txt")) { writeln!(f, "{line}").ok(); } }
    /// Where Pyth stands: his window in logical pixels, and the screen.
    #[tauri::command] pub fn selftest_pyth(app: AppHandle) -> Option<[f64; 6]> { let w = app.get_webview_window("pyth")?; let k = w.scale_factor().ok()?; let (p, s, m) = (w.outer_position().ok()?.to_logical::<f64>(k), w.inner_size().ok()?.to_logical::<f64>(k), w.primary_monitor().ok()??.size().to_logical::<f64>(k)); w.is_visible().ok()?.then_some([p.x, p.y, s.width, s.height, m.width, m.height]) }
    #[tauri::command] pub fn selftest_log(line: String) { note(&line) }
    /// Run a line in another window of the app.
    #[tauri::command] pub fn selftest_eval(app: AppHandle, window: String, js: String) -> bool { app.get_webview_window(&window).is_some_and(|w| w.eval(js).is_ok()) }
    /// Copy something, the way another program would. On Linux the text lives as long as its owner.
    #[tauri::command] pub fn selftest_copy(text: String) { std::thread::spawn(move || if let Ok(mut c) = arboard::Clipboard::new() { c.set_text(text).ok(); std::thread::sleep(std::time::Duration::from_secs(20)); }); }
    #[tauri::command] pub fn selftest_text() -> String { std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../learn/data/trader.txt")).unwrap_or_default() }
    #[tauri::command] pub fn selftest_env(name: String) -> Option<String> { std::env::var(format!("PYTHIA_SELFTEST_{name}")).ok() }
    #[tauri::command] pub fn selftest_dir() -> String { let d = dir(); std::fs::create_dir_all(&d).ok(); d.to_string_lossy().into() }
    #[tauri::command] pub async fn selftest_shot(name: String) {
        std::thread::sleep(std::time::Duration::from_millis(600));
        let d = dir(); std::fs::create_dir_all(&d).ok(); let out = d.join(format!("{name}.png"));
        #[cfg(target_os = "macos")]
        let _ = std::process::Command::new("screencapture").arg("-x").arg(&out).status();
        #[cfg(not(any(windows, target_os = "macos")))]
        let _ = std::process::Command::new("import").args(["-window", "root", "-crop", "1280x840+0+0"]).arg(&out).status();
        #[cfg(windows)]
        let _ = std::process::Command::new("powershell").args(["-NoProfile", "-Command", &format!("Add-Type -AssemblyName System.Windows.Forms,System.Drawing; $s=[Windows.Forms.SystemInformation]::VirtualScreen; $b=New-Object Drawing.Bitmap $s.Width,$s.Height; [Drawing.Graphics]::FromImage($b).CopyFromScreen($s.X,$s.Y,0,0,$b.Size); $b.Save('{}')", out.display())]).status();
    }
    #[tauri::command] pub fn selftest_done(app: AppHandle, ok: bool) { note(if ok { "PASSED" } else { "FAILED" }); app.exit(if ok { 0 } else { 1 }) }
    pub fn start(app: &tauri::App) {
        if std::env::var("PYTHIA_SELFTEST").is_err() { return }
        let w = app.get_webview_window("main").expect("main window");
        std::thread::spawn(move || { std::thread::sleep(std::time::Duration::from_secs(3)); 
            // PYTHIA_SELFTEST_JS: another script to play in the window, for recordings
            let js = std::env::var("PYTHIA_SELFTEST_JS").ok().and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_else(|| "window.__selftest()".into()); w.eval(&js).ok(); });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const TPL: &str = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}</s>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}";
    fn src(name: &str, text: String) -> Source { Source { name: name.into(), jsonl: text.starts_with('{'), text } }
    #[test]
    fn a_new_version_gets_a_name() {
        let t = |f: Option<&str>, n: &str| next_title(f, "HuggingFaceTB/SmolLM2-135M-Instruct", &[src(n, String::new())]);
        assert_eq!(t(None, "trader.txt"), "trader"); assert_eq!(t(None, "X archive, 1200 posts"), "X archive, 1200 posts");
        assert_eq!(t(None, "Chat: What is 2.5% of 80?"), "My SmolLM2-135M-Instruct"); assert_eq!(t(None, PASTED), "My SmolLM2-135M-Instruct");
        assert_eq!(t(Some("trader"), "x"), "trader 2"); assert_eq!(t(Some("trader 2"), "x"), "trader 3"); assert_eq!(t(Some("Best of 2024"), "x"), "Best of 2024 2");
    }
    #[test]
    fn the_studio_only_saves_what_it_makes() { assert_eq!(plain("C%3A%5C%C3%89t%C3%A9%5Ca%20b.png"), "C:\\Été\\a b.png"); assert_eq!(plain("100%"), "100%"); assert!(kept("a.PNG", b"\x89PNG1234") && kept("b.phi", "ball 1 # é".as_bytes()) && kept("c.glb", b"glTF\x02") && kept("d.svg", b"<?xml version=\"1.0\"?>\n<svg></svg>\n") && kept("e.dxf", b"0\nSECTION\n0\nEOF\n")); for (p, b) in [("a.exe", &b"MZ"[..]), ("a.png", b"MZ"), ("a", b"glTF"), ("a.mp4", b"glTF"), ("a.svg", b"MZ"), ("a.dxf", b"<svg>")] { assert!(!kept(p, b), "{p}") } }
    #[test]
    fn every_lesson_is_learned_and_big_sets_keep_a_held_out_part() {
        let tok = io::load_tokenizer(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../learn/base-3m")).unwrap(); let tpl = ChatTemplate::new(TPL, "", "</s>").unwrap();
        let row = |i: usize| json!({"messages": [{"role": "user", "content": format!("question {i}")}, {"role": "assistant", "content": format!("answer {i}")}]}).to_string();
        let (d, held) = build_data(&tok, Some(&tpl), None, &[src("Chat: a", row(1)), src("Chat: b", row(2))]).unwrap();
        assert!(!held); assert_eq!(d.starts.len(), 2); assert_eq!(d.val, d.train);
        let many = (0..40).map(row).collect::<Vec<_>>().join("\n");
        let (d, held) = build_data(&tok, Some(&tpl), None, &[src("many.jsonl", many), src("Chat: a", row(99))]).unwrap();
        assert!(held); assert_eq!((d.starts.len(), d.val_starts.len()), (37, 4)); assert!(tok.decode(&d.train, false).contains("answer 99"));
        let (d, held) = build_data(&tok, Some(&tpl), None, &[src("notes.txt", "One line about the market.\n\n".repeat(30)), src("Chat: a", row(1))]).unwrap();
        assert!(held && !d.val.is_empty()); assert!(tok.decode(&d.train, false).contains("answer 1"));
    }
}

fn main() {
    let b = tauri::Builder::default().plugin(tauri_plugin_dialog::init()).manage(St::default()).manage(pyth::Pyth::default())
        // while Pyth is on the screen, closing the window leaves him there: he opens it again, or is switched off
        .on_window_event(|w, e| if let tauri::WindowEvent::CloseRequested { api, .. } = e { if w.label() == "main" && w.app_handle().get_webview_window("pyth").is_some() { w.hide().ok(); api.prevent_close(); } } else if let tauri::WindowEvent::Moved(p) = e { if w.label() == "pyth" { pyth::moved(w.app_handle(), p.x, p.y) } });
    #[cfg(not(feature = "selftest"))]
    let b = b.invoke_handler(tauri::generate_handler![hardware, set_compute, list_models, open_model, warm, download_model, download_stop, add_data, clear_data, train, stop, generate_text, export_model, save_card, save_film, studio_save, pc_test, post_on_x, share::share_ready, share::share_start, share::share_stop, share::share_state, share::share_network, around::net_list, around::net_open, around::net_ask, around::net_halt, around::net_close, share::share_read, share::share_file, share::share_open, share::open_page, coin::coin_wanted, coin::coin_names, coin::coin_key, coin::coin_check, coin::coin_launch, coin::coin_at, pyth::skin_get, pyth::skin_wallet, pyth::skin_set, status, talk::chat, talk::chats, talk::chat_get, talk::chat_put, talk::chat_delete, talk::add_lessons, tokens::tokens, tokens::token_check, tokens::token_open, tokens::token_forget, tokens::token_rule, tokens::token_call, tokens::token_key, pyth::pyth_get, pyth::pyth_set, pyth::pyth_size, pyth::pyth_open, pyth::pyth_copied, pyth::deck, pyth::deck_make, pyth::deck_call, talk::rename_run, read::read_add, read::read_drop, read::read_show, read::read_ahead, read::read_figure, read::read_paste, read::read_stop, read::reader_get, skill::skill_shelf, skill::skill_open, skill::skill_add, skill::skill_remove, skill::skill_mine, skill::skill_try, skill::skill_save]).setup(|app| { pyth::start(app.handle()); Ok(()) });
    #[cfg(feature = "selftest")]
    let b = b.invoke_handler(tauri::generate_handler![hardware, set_compute, list_models, open_model, warm, download_model, download_stop, add_data, clear_data, train, stop, generate_text, export_model, save_card, save_film, studio_save, pc_test, post_on_x, share::share_ready, share::share_start, share::share_stop, share::share_state, share::share_network, around::net_list, around::net_open, around::net_ask, around::net_halt, around::net_close, share::share_read, share::share_file, share::share_open, share::open_page, coin::coin_wanted, coin::coin_names, coin::coin_key, coin::coin_check, coin::coin_launch, coin::coin_at, pyth::skin_get, pyth::skin_wallet, pyth::skin_set, status, talk::chat, talk::chats, talk::chat_get, talk::chat_put, talk::chat_delete, talk::add_lessons, tokens::tokens, tokens::token_check, tokens::token_open, tokens::token_forget, tokens::token_rule, tokens::token_call, tokens::token_key, pyth::pyth_get, pyth::pyth_set, pyth::pyth_size, pyth::pyth_open, pyth::pyth_copied, pyth::deck, pyth::deck_make, pyth::deck_call, talk::rename_run, read::read_add, read::read_drop, read::read_show, read::read_ahead, read::read_figure, read::read_paste, read::read_stop, read::reader_get, skill::skill_shelf, skill::skill_open, skill::skill_add, skill::skill_remove, skill::skill_mine, skill::skill_try, skill::skill_save,
        selftest::selftest_log, selftest::selftest_eval, selftest::selftest_copy, selftest::selftest_pyth, selftest::selftest_env, selftest::selftest_text, selftest::selftest_dir, selftest::selftest_shot, selftest::selftest_done])
        .setup(|app| { pyth::start(app.handle()); selftest::start(app); Ok(()) });
    b.run(tauri::generate_context!()).expect("could not start Pythia");
}
