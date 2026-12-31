use pythia_core::{chat::{self, ChatTemplate}, config::Cfg, export, io, generate::{generate, generate_in, Sampler, Session}, gguf, model::*, safetensors::{self as st, Dt, StFile}, tokenizer::Tokenizer, train::*, util::Rng, xarchive};
mod serve;
mod tui;
mod brain;
mod share;
mod launch;
mod ask;
mod skill;
use pythia_link::pay;
use pythia_read::skill::Deck;
use pythia_gpu::{GpuModel, WFmt};
use std::{collections::HashMap, fs, io::Write, path::{Path, PathBuf}, time::Instant};

const HELP: &str = "pythia — fine-tune and run open language models on your own machine

Just type pythia: pick a model with the arrows, talk to it, correct it, and it learns. All in this terminal.

USAGE
  pythia train <model> <data.txt|data.jsonl|x-archive.zip> [options]
  pythia generate <model> [--adapter DIR] --prompt TEXT [--chat [--system TEXT]] [--max 200] [--temp 0.8] [--top-k 50] [--top-p 0.95] [--seed 0]
  pythia ask <file...> 'question' [--model M] [--show]   ask a document: pdf, Word, Excel, PowerPoint, LibreOffice, epub, web page, text.
                                       It is read here, and the answer comes with its pages; --show prints the passages
  pythia chat <model> [--adapter DIR] [--system TEXT] [--gpu|--cpu]   the same with this model already open; --plain for bare lines
  pythia serve <model> [--adapter DIR] [--port 8080] [--api-key SECRET] [--gpu]   a chat page and an OpenAI-style API on this computer
      --price 10 --pay-to 0xWALLET [--public]   charge per answer in $PYTHIA, paid straight to your wallet
  pythia share <model> [--adapter DIR] [--name NAME] [--by YOU] [--hello TEXT] [--system TEXT] [--gpu]   a link: anyone who opens it talks to this AI,
                                       in their browser, while this computer answers. Add --price and --pay-to to be paid per answer
                                       in the network too with --network: then anyone can find it
                                       it answers with its skills too, unless you add --no-skills
  pythia network                       the shared AIs that are there right now; talk to one of them
  pythia talk <link>                   talk to an AI somebody shared
  pythia skill list [AI] | show <skill> | add <AI> <skill> | remove <AI> <name> | make <AI> <file.json> --name N [--by YOU] [--about TEXT] [--only 1,3]
                                       lessons somebody wrote down: yours reads the ones a question needs, and is not changed. <skill> is one of ours, a file, or its link on
                                       GitHub; <AI> is a model, or a version you taught, by its name
  pythia agent <model> [--adapter DIR] [--data FILE] [--memory FILE] [--save FILE] [--ask TEXT]   the research agent
  pythia check <token> [--rule wallet=3,top=25] [--block N] [--json]   read a token on Robinhood Chain and check it against your rules
  pythia update                        get the latest version
  pythia launch 'a cat that trades at night' [--model M] [--name N --symbol S] [--logo FILE | --draw TEXT] [--x you] [--telegram group] [--website URL] [--check]
                                       a coin on Pons: your AI names it, Pythia draws it, you type its ticker to launch it. First: pythia launch --key
  pythia watch [--all]                 read every new launch on Pons, and print the ones you would keep
  pythia tools | pythia tool <name> <args.json>   list the agent's tools, or run one
  pythia remember <text> [--rule | --verdict] [--memory FILE]                      add to the agent's memory
  pythia export <model> [--adapter DIR] (--merged DIR | --gguf FILE [--weights f16|q8|q4]) [--f32]
  pythia pull <org/model> [--dir models]
  pythia info <model>
  pythia eval <model> <text file> [--adapter DIR] [--gpu]   loss and perplexity on a text
  pythia tokenize <model> <text>                 show how text is cut into tokens
  pythia predict <model> [--adapter DIR] --prompt TEXT [--top 10]   next-token probabilities
  pythia bench <model> [--seq 256] [--batch 4] [--lora 16] [--steps 5] [--full]
  pythia gpu-info
  pythia 3d (new | render | film | export | words) <scene.phi>   make things in 3D from a text: pictures, films, models
  pythia card <model> [--prompt TEXT] [--max 120]   how fast it answers from the processor alone, then with the graphics card
  pythia pc [--json]                   can this computer train an AI, and how large a one? about fifteen seconds

GPU (NVIDIA, AMD, Intel through Vulkan or DirectX 12; Apple through Metal)
  add --gpu to train (LoRA), generate and eval; --weights f16 (default) | q8 | q4 | f32

  <model> is a local folder or a Hugging Face id (Qwen/Qwen2.5-0.5B, HuggingFaceTB/SmolLM2-360M,
  meta-llama/Llama-3.2-1B, ...). Ids are downloaded to models/ the first time; set HF_TOKEN for gated models.

TRAIN OPTIONS
  --out DIR          where to save (default: runs/<name>)
  --lora R           LoRA rank (default 16); --alpha A (default 2R); --targets all|attn
  --full             train every weight instead of LoRA
  --scratch          start from random weights (model_dir needs only config.json + tokenizer.json)
  --steps N (200)  --lr X (2e-4 LoRA, 5e-5 full)  --batch B (4)  --seq T (256)  --warmup N (10)
  --per-line         one document per line (tweets, messages); default: blank-line separated
  data.jsonl         lines with prompt and completion (loss on completions), or with a messages list of
                     role/content turns, rendered with the model's chat template (loss on assistant turns only)
  archive.zip        the archive X gives you, or its data/tweets.js: trains on your own posts, one per document
  --val F (0.1)      held-out fraction   --eval-every N (25)   --wd X (0)   --seed S
  --time S           stop after S seconds (with a cosine schedule over that time)
  --resume DIR       continue from a saved adapter / checkpoint";

struct Args { pos: Vec<String>, kv: HashMap<String, String> }
impl Args {
    fn parse() -> Args {
        let mut pos = vec![]; let mut kv = HashMap::new(); let a: Vec<String> = std::env::args().skip(1).collect(); let mut i = 0;
        while i < a.len() {
            if let Some(k) = a[i].strip_prefix("--") {
                if i + 1 < a.len() && !a[i + 1].starts_with("--") { kv.insert(k.to_string(), a[i + 1].clone()); i += 2 } else { kv.insert(k.to_string(), "1".into()); i += 1 }
            } else { pos.push(a[i].clone()); i += 1 }
        }
        Args { pos, kv }
    }
    fn s(&self, k: &str) -> Option<&str> { self.kv.get(k).map(|s| s.as_str()) }
    fn f(&self, k: &str, d: f64) -> f64 { self.s(k).map(|x| x.parse().unwrap_or_else(|_| die(&format!("--{k}: not a number")))).unwrap_or(d) }
    fn u(&self, k: &str, d: usize) -> usize { self.f(k, d as f64) as usize }
    fn has(&self, k: &str) -> bool { self.kv.contains_key(k) }
    fn p(&self, i: usize, what: &str) -> &str { self.pos.get(i).map(|s| s.as_str()).unwrap_or_else(|| die(&format!("missing {what}\n\n{HELP}"))) }
}
fn die(m: &str) -> ! { eprintln!("error: {m}"); std::process::exit(1) }
fn ok<T>(r: Result<T, String>) -> T { r.unwrap_or_else(|e| die(&e)) }
fn read(p: &Path) -> Vec<u8> { fs::read(p).unwrap_or_else(|e| die(&format!("{}: {e}", p.display()))) }
fn read_s(p: &Path) -> String { String::from_utf8(read(p)).unwrap_or_else(|_| die(&format!("{}: not UTF-8", p.display()))) }

/// A local folder, or a Hugging Face id like `Qwen/Qwen2.5-0.5B` (downloaded to models/ the first time).
fn resolve(arg: &str) -> PathBuf {
    let p = PathBuf::from(arg);
    if p.join("config.json").exists() || arg.starts_with('.') || arg.starts_with('/') || !arg.contains('/') || arg.matches('/').count() > 1 { return p; }
    let local = Path::new("models").join(arg.replace('/', "--"));
    if !local.join("config.json").exists() { eprintln!("downloading {arg} from Hugging Face…"); pull_repo(arg, "models"); }
    local
}
fn run_name(arg: &str) -> String { arg.trim_end_matches('/').rsplit('/').next().unwrap_or("run").rsplit("--").next().unwrap_or("run").to_string() }

/// On the GPU the matrices go straight from the files to video memory, one at a time (no full copy in RAM).
fn load_for(dir: &Path, a: &Args, scratch: bool, seed: u64) -> (Model, Tokenizer) {
    if scratch || a.has("full") { return load(dir, scratch, seed) }
    let (mut m, tok) = ok(io::load_dir_lazy(dir)); if m.cfg.moe.is_some() { die("a mixture of experts learns from answers you correct (/teach in the chat). To learn from whole texts, take a smaller model") } if gpu_fmt(a).is_none() { ok(m.settle()) } (m, tok)
}
/// The same, to answer: on the processor the matrices are kept in 6 bits, or in the 4 of their file.
fn load_to_answer(dir: &Path, a: &Args) -> (Model, Tokenizer) {
    let (mut m, tok) = ok(io::load_dir_lazy(dir)); if gpu_fmt(a).is_none() { if a.has("adapter") { ok(m.quicken()) } else { ok(pythia_gpu::tail::ready(&mut m, !a.has("cpu"))) } } (m, tok)
}
fn load(dir: &Path, scratch: bool, seed: u64) -> (Model, Tokenizer) {
    if scratch { return (Model::random(ok(io::load_config(dir)), seed), ok(io::load_tokenizer(dir))) }
    // a large mixture of experts is never opened in full
    if ok(io::load_config(dir)).moe.is_some() { let (mut m, tok) = ok(io::load_dir_lazy(dir)); if m.n_params() > 1_000_000_000 { ok(m.quicken()); return (m, tok) } }
    ok(io::load_dir(dir))
}
fn load_adapter(m: &mut Model, dir: &Path) {
    let st = ok(StFile::parse(read(&dir.join("adapter_model.safetensors"))));
    ok(export::load_adapter(m, &read_s(&dir.join("adapter_config.json")), &st));
}
/// `--gpu` (or PYTHIA_DEVICE=gpu) selects the GPU; `--weights f32|f16|q8|q4` (default f16) how base weights are stored there.
fn gpu_fmt(a: &Args) -> Option<WFmt> {
    if !(a.has("gpu") || std::env::var("PYTHIA_DEVICE").map_or(false, |v| v == "gpu")) { return None; }
    let w = a.s("weights").map(|s| s.to_string()).or(std::env::var("PYTHIA_WEIGHTS").ok()).unwrap_or("f16".into());
    Some(WFmt::parse(&w).unwrap_or_else(|| die("--weights must be f32, f16, q8 or q4")))
}
fn gpu_model(m: &mut Model, f: WFmt) -> GpuModel {
    let g = ok(GpuModel::new(m, f)); eprintln!("[gpu] {} ({}) · weights {} · {:.0} MB", g.g.name, g.g.backend, f.tag(), g.vram as f64 / 1048576.0); g
}
fn gpu_generate(g: &mut GpuModel, prompt: &[u32], max: usize, s: &Sampler, seed: u64, stop: &[u32], on_token: impl FnMut(u32) -> bool) -> Vec<u32> { g.generate(prompt, max, s, seed, stop, on_token) }
fn template(dir: &Path) -> ChatTemplate { ok(ChatTemplate::from_dir(dir)).unwrap_or_else(|| die(&format!("{} has no chat template (tokenizer_config.json \"chat_template\"); use a chat or instruct model", dir.display()))) }
fn human(n: usize) -> String { if n >= 1_000_000_000 { format!("{:.2}B", n as f64 / 1e9) } else if n >= 1_000_000 { format!("{:.1}M", n as f64 / 1e6) } else { format!("{:.1}K", n as f64 / 1e3) } }
fn file_size(n: usize) -> String { let f = n as f64; if f >= 1e9 { format!("{:.2} GB", f / 1e9) } else if f >= 1e6 { format!("{:.1} MB", f / 1e6) } else { format!("{:.1} KB", f / 1e3) } }
fn eos(m: &Model, tok: &Tokenizer) -> Option<u32> { m.cfg.eos.first().cloned().or(tok.token_id("<|endoftext|>")).or(tok.token_id("</s>")) }

fn main() {
    if std::env::args().nth(1).as_deref() == Some("3d") { return phidias::cli::run("pythia 3d", std::env::args().skip(2).collect()) }
    let a = Args::parse();
    // on its own, or for a chat, in a terminal: the full interface. Piped, or with --plain, the simple one.
    if a.kv.contains_key("version") || a.pos.first().is_some_and(|p| p == "version") { println!("pythia {}", env!("CARGO_PKG_VERSION")); return }
    let cmd = a.pos.first().map(|s| s.as_str()).unwrap_or(if a.kv.keys().all(|k| ["gpu", "cpu", "weights", "no-anim"].contains(&k.as_str())) && tui::wanted() { "" } else { "help" });
    if (cmd.is_empty() || cmd == "chat") && tui::wanted() && !a.has("plain") {
        let gpu = if a.has("cpu") { Some(false) } else if gpu_fmt(&a).is_some() { Some(true) } else { None };
        return tui::run(tui::Start { model: a.pos.get(1).map(|s| s.as_str()), adapter: a.s("adapter"), system: a.s("system"), temp: a.f("temp", 0.7) as f32, max: a.u("max", 1024), anim: !a.has("no-anim") }, brain::Compute { gpu, fmt: a.s("weights").and_then(WFmt::parse) });
    }
    match cmd {
        "info" => {
            let (m, tok) = load(&resolve(a.p(1, "model")), false, 0); let c = &m.cfg;
            println!("{}: {} params, {} layers, dim {}, ffn {}, heads {}/{} (kv), head_dim {}, vocab {} (tokenizer {}), tied {}, rope θ {}{}",
                c.arch, human(m.n_params()), c.layers, c.dim, c.ffn, c.heads, c.kv_heads, c.head_dim, c.vocab, tok.vocab_size(), c.tie, c.theta, if c.rope_scaling.is_some() { " + llama3 scaling" } else { "" });
        }
        "train" => train(&a),
        "generate" => {
            let dir = &resolve(a.p(1, "model")); let (mut m, tok) = load_to_answer(dir, &a);
            if let Some(ad) = a.s("adapter") { load_adapter(&mut m, Path::new(ad)) }
            let prompt = a.s("prompt").unwrap_or("");
            let s = Sampler { temperature: a.f("temp", 0.8) as f32, top_k: a.u("top-k", 50), top_p: a.f("top-p", 0.95) as f32, repeat_penalty: a.f("repeat", m.held_back() as f64) as f32 };
            let (ids, stop) = if a.has("chat") {
                let tpl = template(dir); let mut msgs = vec![];
                if let Some(sy) = a.s("system") { msgs.push(serde_json::json!({"role": "system", "content": sy})) }
                msgs.push(serde_json::json!({"role": "user", "content": prompt}));
                (tok.encode(&ok(tpl.render(&serde_json::Value::Array(msgs), None, true)), false), tpl.stop_tokens(&tok, &m.cfg.eos))
            } else { print!("{prompt}"); (tok.encode(prompt, true), m.cfg.eos.clone()) };
            std::io::stdout().flush().ok();
            let mut acc: Vec<u32> = vec![]; let mut shown = 0usize;
            let t0 = Instant::now(); let mut first = None;
            let mut show = |t: u32| { first.get_or_insert_with(Instant::now); acc.push(t); let txt = tok.decode(&acc, true);
                if !txt.ends_with('\u{FFFD}') { print!("{}", &txt[shown.min(txt.len())..]); shown = txt.len(); std::io::stdout().flush().ok(); }
                true };
            let out = match gpu_fmt(&a) {
                Some(f) => { let mut g = gpu_model(&mut m, f); gpu_generate(&mut g, &ids, a.u("max", 200), &s, a.u("seed", 0) as u64, &stop, &mut show) }
                None => generate(&mut m, &ids, a.u("max", 200), &s, a.u("seed", 0) as u64, &stop, &mut show),
            };
            let f = first.unwrap_or(t0); eprintln!("\n[{} tokens, {:.1} tok/s, first after {:.2} s]", out.len(), out.len().saturating_sub(1) as f64 / f.elapsed().as_secs_f64().max(1e-9), f.duration_since(t0).as_secs_f64());
        }
        "ask" => ask::ask(&a),
        "chat" => {
            // a conversation in the terminal, with the model's own chat template
            let dir = &resolve(a.p(1, "model")); let (mut m, tok) = load_to_answer(dir, &a);
            if let Some(ad) = a.s("adapter") { load_adapter(&mut m, Path::new(ad)) }
            let tpl = template(dir); let stop = tpl.stop_tokens(&tok, &m.cfg.eos);
            let s = Sampler { temperature: a.f("temp", 0.7) as f32, top_k: a.u("top-k", 50), top_p: a.f("top-p", 0.9) as f32, repeat_penalty: a.f("repeat", m.held_back() as f64) as f32 };
            let mut gm = gpu_fmt(&a).map(|f| gpu_model(&mut m, f));
            let (mut se, mut gs) = (Session::new(&m), gm.as_ref().map(|g| g.session())); // each turn only reads what is new
            let deck = Deck::open(a.s("adapter").map_or(dir.as_path(), Path::new)); let mut msgs: Vec<serde_json::Value> = vec![];
            if let Some(sy) = a.s("system") { msgs.push(serde_json::json!({"role": "system", "content": sy})) }
            eprintln!("chatting with {} · empty line to quit", dir.display());
            loop {
                eprint!("\n> "); let mut line = String::new();
                if std::io::stdin().read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() { break }
                msgs.push(serde_json::json!({"role": "user", "content": line.trim_end()}));
                let found = deck.as_ref().and_then(|d| d.lay(&msgs, a.s("system").is_some()));
                if let (Some(d), Some((f, t))) = (&deck, found.as_ref().and_then(|f| Some((f, f.word.as_ref()?)))) { println!("{t}"); eprintln!("[{}]", Deck::line(&d.source(&f.used, line.trim_end(), t))); msgs.push(serde_json::json!({"role": "assistant", "content": t})); continue }
                let ids = tok.encode(&ok(tpl.render(&serde_json::Value::Array(found.as_ref().map_or(&msgs, |f| &f.said).clone()), None, true)), false);
                if ids.len() + 8 >= m.holds() { eprintln!("(the conversation is longer than the model's context; start again)"); break }
                let mut acc: Vec<u32> = vec![]; let mut shown = 0usize;
                let mut show = |t: u32| { acc.push(t); let txt = tok.decode(&acc, true);
                    if !txt.ends_with('\u{FFFD}') { print!("{}", &txt[shown.min(txt.len())..]); shown = txt.len(); std::io::stdout().flush().ok(); } true };
                let max = a.u("max", 400).min(m.holds() - ids.len() - 1);
                let out = match (gm.as_mut(), gs.as_mut()) { (Some(g), Some(q)) => g.generate_in(q, &ids, max, &s, msgs.len() as u64, &stop, &mut show).0, _ => generate_in(&mut m, &mut se, &ids, max, &s, msgs.len() as u64, &stop, &mut show).0 };
                println!(); let text = tok.decode(&out, true); if let (Some(d), Some(f)) = (&deck, &found) { let s = d.source(&f.used, line.trim_end(), &text); if s.is_object() { eprintln!("[{}]", Deck::line(&s)) } }
                msgs.push(serde_json::json!({"role": "assistant", "content": text}));
            }
        }
        "serve" => {
            let dir = &resolve(a.p(1, "model")); let (mut m, tok) = load_to_answer(dir, &a);
            if let Some(ad) = a.s("adapter") { load_adapter(&mut m, Path::new(ad)) }
            let host = a.s("host").unwrap_or("127.0.0.1"); let port = a.u("port", 8080);
            let l = std::net::TcpListener::bind((host, port as u16)).unwrap_or_else(|e| die(&format!("{host}:{port}: {e}. Try another --port")));
            let name = a.s("name").map(String::from).unwrap_or_else(|| run_name(&a.pos[1]));
            let (eos, max_pos, held) = (m.cfg.eos.clone(), m.holds(), m.held_back()); let mut gm = gpu_fmt(&a).map(|f| gpu_model(&mut m, f));
            let sv = serve::Server { name, tok: &tok, tpl: ChatTemplate::from_dir(dir).ok().flatten(), eos, max_pos, held, key: a.s("api-key").map(String::from), cors: a.has("cors"), local: !a.has("host") && !a.has("public"),
                pay: a.s("price").map(|p| {
                    let to = a.s("pay-to").unwrap_or_else(|| die("--price needs --pay-to 0xYOUR_WALLET, where the payments arrive"));
                    std::sync::Arc::new(std::sync::Mutex::new(ok(pay::Pay::open(std::sync::Arc::new(pay::Rpc::new(a.s("rpc").unwrap_or(pay::RPC))), a.u("chain-id", pay::CHAIN as usize) as u64, a.s("token").unwrap_or(pay::TOKEN), to, p, PathBuf::from(a.s("ledger").unwrap_or("pythia-earnings.json"))))))
                }) };
            let price = sv.pay.as_ref().map(|p| pay::lock(p).price_text());
            if let Some(p) = sv.pay.clone() { std::thread::spawn(move || pay::watch(&p)); }
            println!("{} is ready\n  chat in a browser   http://localhost:{port}\n  for other apps      http://localhost:{port}/v1", sv.name);
            if let Some(p) = &price { println!("  price               {p} per answer, paid to {}", a.s("pay-to").unwrap()) }
            if (a.has("host") || a.has("public")) && sv.key.is_none() && price.is_none() { eprintln!("anyone who can reach this server can use this model; add --api-key SECRET to protect it") }
            let (mut se, mut gs) = (Session::new(&m), gm.as_ref().map(|g| g.session())); // a conversation that goes on is not read again from the start
            sv.run(l, &mut |ids, max, s, seed, stop, f| match (gm.as_mut(), gs.as_mut()) { (Some(g), Some(q)) => g.generate_in(q, ids, max, s, seed, stop, |t| f(t)).0, _ => generate_in(&mut m, &mut se, ids, max, s, seed, stop, |t| f(t)).0 });
        }
        "share" => share::share(&a),
        "talk" => share::talk(a.p(1, "link")),
        "launch" => launch::launch(&a),
        "skill" | "skills" => skill::skill(&a),
        "network" => share::around(&a),
        "tools" => println!("{}", serde_json::to_string_pretty(&pythia_agent::tools::specs()).unwrap()),
        "tool" => {
            // run one tool on a JSON file of arguments: the same function the agent calls
            let args: serde_json::Value = ok(serde_json::from_str(&read_s(Path::new(a.p(2, "arguments file")))).map_err(|e| e.to_string()));
            println!("{}", serde_json::to_string_pretty(&ok(pythia_agent::tools::call(a.p(1, "tool name"), &args))).unwrap());
        }
        "remember" => {
            let mut mem = ok(pythia_agent::memory::Memory::open(Path::new(a.s("memory").unwrap_or("memory.jsonl"))));
            let kind = if a.has("rule") { pythia_agent::memory::Kind::Rule } else if a.has("verdict") { pythia_agent::memory::Kind::Verdict } else { pythia_agent::memory::Kind::Note };
            ok(mem.add(kind, a.p(1, "text to remember"))); eprintln!("remembered ({} entries)", mem.entries.len());
        }
        "check" => check(&a),
        "watch" => watch(&a),
        "update" => update(),
        "agent" => agent(&a),
        "dbg-chat" => {
            // render a conversation with a template file, for comparing with Transformers
            let src = read_s(Path::new(a.s("template").unwrap_or_else(|| die("--template FILE"))));
            let tpl = ok(ChatTemplate::new(&src, a.s("bos").unwrap_or(""), a.s("eos").unwrap_or("")));
            let msgs: serde_json::Value = ok(serde_json::from_str(&read_s(Path::new(a.s("messages").unwrap_or_else(|| die("--messages FILE"))))).map_err(|e| e.to_string()));
            let tools: Option<serde_json::Value> = a.s("tools").map(|t| ok(serde_json::from_str(&read_s(Path::new(t))).map_err(|e| e.to_string())));
            print!("{}", ok(tpl.render(&msgs, tools.as_ref(), a.has("add-gen"))));
        }
        "dbg-chat-encode" => {
            let dir = &resolve(a.p(1, "model")); let tok = ok(io::load_tokenizer(dir)); let tpl = template(dir);
            let msgs: serde_json::Value = ok(serde_json::from_str(&read_s(Path::new(a.s("messages").unwrap_or_else(|| die("--messages FILE"))))).map_err(|e| e.to_string()));
            let (ids, mask) = ok(tpl.encode_conversation(&tok, &msgs, None));
            println!("{}", serde_json::json!({"ids": ids, "mask": mask}));
        }
        "export" => {
            let dir = &resolve(a.p(1, "model")); let (mut m, tok) = ok(io::load_dir_lazy(dir));
            if let Some(ad) = a.s("adapter") { load_adapter(&mut m, Path::new(ad)) }
            if let Some(g) = a.s("gguf") {
                let name = dir.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or("pythia".into());
                let tpl = ChatTemplate::from_dir(dir).ok().flatten();
                let fmt = a.s("weights").map(|w| gguf::Fmt::parse(w).unwrap_or_else(|| die("--weights is f32, f16, q8 or q4"))).unwrap_or(if a.has("f32") { gguf::Fmt::F32 } else { gguf::Fmt::F16 });
                let b = gguf::write_fmt(&m, &tok, &name, fmt, tpl.as_ref().map(|t| t.source.as_str())); fs::write(g, &b).unwrap_or_else(|e| die(&e.to_string()));
                println!("wrote {g} ({})", file_size(b.len()));
            } else if let Some(o) = a.s("merged") {
                m.merge_lora(); let o = Path::new(o); fs::create_dir_all(o).ok();
                fs::write(o.join("model.safetensors"), export::save_model(&m, if a.has("f32") { Dt::F32 } else { Dt::BF16 })).unwrap();
                ok(io::copy_model_files(&m, dir, o));
                println!("wrote merged model to {}", o.display());
            } else { die("export needs --merged DIR or --gguf FILE") }
        }
        "pull" => pull(&a),
        "eval" => {
            let dir = &resolve(a.p(1, "model")); let (mut m, tok) = load_for(dir, &a, false, 0);
            if let Some(ad) = a.s("adapter") { load_adapter(&mut m, Path::new(ad)) }
            let ids = tok.encode(&read_s(Path::new(a.p(2, "text file"))), true); let mask = vec![true; ids.len()];
            let t = a.u("seq", 128).min(m.cfg.max_pos); let b = a.u("batch", 8);
            let l = match gpu_fmt(&a) { Some(f) => { let mut g = gpu_model(&mut m, f); evaluate_gpu(&mut g, &ids, &mask, t, b) } None => evaluate(&m, &ids, &mask, t, b, &mut Ws::new()) };
            println!("{} tokens · loss {l:.4} · perplexity {:.2}", ids.len(), l.exp());
        }
        "dbg-dequant" => {
            // writes a copy of the model whose matrices hold exactly the values the GPU sees in a given format
            let dir = Path::new(a.p(1, "model dir")); let (mut m, _) = load(dir, false, 0);
            let f = WFmt::parse(a.s("weights").unwrap_or("q4")).unwrap(); let o = Path::new(a.s("out").unwrap()); fs::create_dir_all(o).ok();
            for i in 0..m.p.len() { if m.shapes[i].len() == 2 { m.p[i] = pythia_gpu::dequant(&m.p[i], f) } }
            fs::write(o.join("model.safetensors"), export::save_model(&m, Dt::F32)).unwrap();
            for x in ["config.json", "tokenizer.json"] { fs::copy(dir.join(x), o.join(x)).ok(); }
        }
        "gpu-info" => { let g = ok(pythia_gpu::Gpu::new()); println!("{} · backend {} · largest buffer {} MB", g.name, g.backend, g.max_binding >> 20); }
        "tokenize" => {
            let dir = &resolve(a.p(1, "model")); let tok = ok(Tokenizer::from_json(&read_s(&dir.join("tokenizer.json"))));
            let txt = a.s("text").map(|s| s.to_string()).or(a.pos.get(2).cloned()).unwrap_or_default();
            let ids = tok.encode(&txt, false);
            println!("{} characters -> {} tokens", txt.chars().count(), ids.len());
            for id in &ids { println!("{id:>7}  {:?}", tok.token_label(*id)) }
        }
        "predict" => {
            let dir = &resolve(a.p(1, "model")); let (mut m, tok) = load(dir, false, 0);
            if let Some(ad) = a.s("adapter") { load_adapter(&mut m, Path::new(ad)) }
            let prompt = a.s("prompt").unwrap_or(""); let ids = tok.encode(prompt, true);
            let mut kv = KvCache::new(&m); let mut ws = Ws::new(); let lg = m.infer(&ids, &mut kv, &mut ws);
            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max); let z: f64 = lg.iter().map(|x| ((x - mx) as f64).exp()).sum();
            let mut idx: Vec<usize> = (0..lg.len()).collect(); idx.sort_by(|x, y| lg[*y].partial_cmp(&lg[*x]).unwrap());
            println!("after {:?} ({} tokens), the model expects:", prompt, ids.len());
            for &i in idx.iter().take(a.u("top", 10)) { let p = ((lg[i] - mx) as f64).exp() / z; println!("  {:>6.2}%  {:<16} {}", p * 100.0, format!("{:?}", tok.token_label(i as u32)), "#".repeat((p * 60.0).round() as usize)) }
        }
        "card" => {
            // the same answer from the processor alone, then with the graphics card
            let dir = resolve(a.p(1, "model")); let ask = a.s("prompt").unwrap_or("Explain how a dragon curve is drawn, step by step."); let max = a.u("max", 120); let mut said = vec![];
            for with in [false, true] {
                let (mut m, tok) = ok(io::load_dir_lazy(&dir)); let t0 = std::time::Instant::now(); ok(pythia_gpu::tail::ready(&mut m, with)); let took = t0.elapsed().as_secs_f64(); if with && !m.is_lent() { println!("The graphics card did not take any layer of this model."); break }
                let ids = match ok(ChatTemplate::from_dir(&dir)) { Some(t) => tok.encode(&ok(t.render(&serde_json::json!([{"role": "user", "content": ask}]), None, true)), false), None => tok.encode(ask, true) }; let s = Sampler { temperature: 0.0, repeat_penalty: 1.0, ..Default::default() };
                let mut se = Session::new(&m); generate_in(&mut m, &mut se, &ids[..ids.len().min(8)], 4, &s, 0, &[], |_| true); let mut se = Session::new(&m); let t0 = std::time::Instant::now(); let mut first = 0.0; let mut n = 0; let (o, _) = generate_in(&mut m, &mut se, &ids, max, &s, 0, &[], |_| { if n == 0 { first = t0.elapsed().as_secs_f64() } n += 1; true });
                let t = t0.elapsed().as_secs_f64() - first; let v = (o.len().max(2) - 1) as f64 / t; println!("{:<16} {v:>6.1} tokens a second   first word after {first:.2} s   ready in {took:.0} s   {}", if with { "with the card" } else { "processor alone" }, m.at_hand().unwrap_or_default()); said.push((v, tok.decode(&o, true)));
            }
            if said.len() == 2 { println!("\n{:.2} times as fast with the card.\n\n--- processor alone\n{}\n\n--- with the card\n{}", said[1].0 / said[0].0, said[0].1.trim(), said[1].1.trim()) }
        }
        "pc" => pc(&a),
        "bench" => bench(&a),
        // ---- developer commands used by the test suite ----
        "dbg-loss" => {
            let dir = Path::new(a.p(1, "model dir")); let (mut m, _) = load_for(dir, &a, false, 0);
            if let Some(ad) = a.s("adapter") { load_adapter(&mut m, Path::new(ad)) }
            if a.has("full") { m.set_full_training() }
            let v: serde_json::Value = serde_json::from_str(&read_s(Path::new(a.s("ids").unwrap()))).unwrap();
            let ids: Vec<u32> = v["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
            let tg: Vec<i32> = v["tgt"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect();
            let (b, t) = (v["b"].as_u64().unwrap() as usize, v["t"].as_u64().unwrap() as usize);
            if let Some(f) = gpu_fmt(&a) {
                if a.has("full") { die("the GPU backend trains LoRA adapters; full fine-tuning runs on the CPU") }
                let mut g = gpu_model(&mut m, f);
                let (l, c) = g.forward_backward(&ids, &tg, b, t, true); let grads = g.read_grads();
                let (l2, _) = g.forward_backward(&ids, &tg, b, t, false);
                println!("{{\"loss\": {}, \"loss_fwd\": {}, \"count\": {c}}}", l / c as f64, l2 / c as f64);
                if let Some(o) = a.s("grads") { let ts: Vec<_> = grads.iter().map(|(n, s, v)| (n.clone(), s.clone(), &v[..])).collect(); fs::write(o, st::write(&ts, Dt::F32, &[])).unwrap(); }
                return;
            }
            let mut ws = Ws::new(); let mut g = Grads::new(&m);
            let (l, c) = m.forward_backward(&ids, &tg, b, t, &mut ws, Some(&mut g));
            let (l2, _) = m.forward_backward(&ids, &tg, b, t, &mut ws, None);
            println!("{{\"loss\": {}, \"loss_fwd\": {}, \"count\": {c}}}", l / c as f64, l2 / c as f64);
            if let Some(o) = a.s("grads") {
                let ts: Vec<_> = (0..m.p.len()).filter(|&i| m.train[i]).map(|i| (m.names[i].clone(), m.shapes[i].clone(), &g.g[i][..])).collect();
                fs::write(o, st::write(&ts, Dt::F32, &[])).unwrap();
            }
        }
        "dbg-gen" => {
            let dir = Path::new(a.p(1, "model dir")); let (mut m, _) = load_for(dir, &a, false, 0);
            if let Some(ad) = a.s("adapter") { load_adapter(&mut m, Path::new(ad)) }
            let ids: Vec<u32> = a.s("ids").unwrap().split(',').map(|x| x.parse().unwrap()).collect();
            let s = Sampler { temperature: 0.0, top_k: 0, top_p: 1.0, repeat_penalty: 1.0 };
            let out = match gpu_fmt(&a) { Some(f) => { let mut g = gpu_model(&mut m, f); gpu_generate(&mut g, &ids, a.u("n", 20), &s, 0, &[], |_| true) } None => generate(&mut m, &ids, a.u("n", 20), &s, 0, &[], |_| true) };
            println!("{}", out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        }
        "dbg-logits" => {
            // what the model expects after each token from the `--read`-th on, the first ones read at once and the others one by one
            let dir = Path::new(a.p(1, "model dir")); let (mut m, _) = if a.has("answer") { load_to_answer(dir, &a) } else { load(dir, false, 0) };
            let ids: Vec<u32> = a.s("ids").unwrap().split(',').map(|x| x.parse().unwrap()).collect(); let k = a.u("read", 1).clamp(1, ids.len()); let mut kv = KvCache::new(&m); let mut ws = Ws::new();
            let mut lg = m.infer(&ids[..k], &mut kv, &mut ws); for t in &ids[k..] { lg.extend(m.infer(&[*t], &mut kv, &mut ws)) }
            fs::write(a.s("out").unwrap(), st::write(&[("logits".into(), vec![ids.len() - k + 1, m.cfg.vocab], &lg[..])], Dt::F32, &[])).unwrap();
        }
        "dbg-tok" => {
            let tok = ok(Tokenizer::from_json(&read_s(Path::new(a.p(1, "tokenizer.json")))));
            let v: serde_json::Value = serde_json::from_str(&read_s(Path::new(a.p(2, "texts.json")))).unwrap();
            let out: Vec<serde_json::Value> = v.as_array().unwrap().iter().map(|t| { let ids = tok.encode(t.as_str().unwrap(), false); serde_json::json!({"ids": ids, "dec": tok.decode(&ids, false)}) }).collect();
            println!("{}", serde_json::to_string(&out).unwrap());
        }
        _ => println!("{HELP}"),
    }
}

fn train(a: &Args) {
    let dir = &resolve(a.p(1, "model")); let data_p = Path::new(a.p(2, "data file"));
    let full = a.has("full") || a.has("scratch"); let seed = a.u("seed", 0) as u64;
    let (mut m, tok) = load_for(dir, a, a.has("scratch"), seed); ok(m.can_learn());
    let e = eos(&m, &tok); let vf = a.f("val", 0.1) as f32;
    let zip = data_p.extension().map_or(false, |x| x.eq_ignore_ascii_case("zip"));
    let mut text = if zip { String::new() } else { read_s(data_p) };
    let x_posts = zip || xarchive::is_posts_js(&text);
    if x_posts {
        let p = ok(xarchive::posts(&if zip { ok(xarchive::read_zip(data_p)) } else { vec![text] }));
        if p.is_empty() { die("this X archive holds no posts of your own to learn from") }
        println!("X archive: {} of your posts, reposts and links left out", p.len()); text = p.join("\n");
    }
    let data = if data_p.extension().map_or(false, |x| x == "jsonl") {
        if chat::is_chat_jsonl(&text) { ok(Data::from_chat_jsonl(&tok, &template(dir), &text, vf)) } else { ok(Data::from_jsonl(&tok, &text, e, vf)) }
    } else { Data::from_text(&tok, &text, e, x_posts || a.has("per-line"), vf) };
    let r = a.u("lora", 16);
    if let Some(rd) = a.s("resume") {
        let rd = Path::new(rd);
        if rd.join("adapter_config.json").exists() { load_adapter(&mut m, rd) } else {
            let f = ok(StFile::parse(read(&rd.join("model.safetensors")))); let c = m.cfg.clone(); m = ok(Model::load(c, &[f]));
        }
    } else if !full {
        let t: Vec<&str> = if a.s("targets") == Some("attn") { vec!["q_proj", "k_proj", "v_proj", "o_proj"] } else { TARGETS.to_vec() };
        m.add_lora(r, a.f("alpha", 2.0 * r as f64) as f32, &t, seed);
    }
    if full { m.set_full_training() }
    let (b, t) = (a.u("batch", 4), a.u("seq", 256)); let t = t.min(m.cfg.max_pos);
    let steps = a.u("steps", 200); let lr = a.f("lr", if full { 5e-5 } else { 2e-4 }) as f32; let warm = a.u("warmup", 10).min(steps / 2);
    let time_limit = a.s("time").map(|x| x.parse::<f64>().unwrap());
    let out = a.s("out").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("runs").join(run_name(a.p(1, "model"))));
    fs::create_dir_all(&out).ok();
    eprintln!("model {} ({} params) · {} · trainable {} · {} train tokens, {} held out",
        dir.display(), human(m.n_params()), if full { "full fine-tune".to_string() } else { format!("LoRA r={r}") }, human(m.n_trainable()), data.train.len(), data.val.len());
    if data.train.len() < t + 2 { die(&format!("not enough text: {} tokens, need more than --seq {t}", data.train.len())) }
    let mut ws = Ws::new(); let mut g = Grads::new(&m); let mut opt = AdamW::new(&m, a.f("wd", 0.0) as f32); let mut rng = Rng::new(seed + 1);
    let ev_every = a.u("eval-every", 25); let eb = b.max(4);
    let mut gm = gpu_fmt(a).map(|f| { if full { die("the GPU backend trains LoRA adapters; run full fine-tuning without --gpu") } gpu_model(&mut m, f) });
    let v0 = match gm.as_mut() { Some(g) => g.evaluate_data(&data, t, eb), None => evaluate_data(&m, &data, t, eb, &mut ws) };
    eprintln!("step     0 · held-out loss {v0:.4}");
    let save = |m: &Model, out: &Path| {
        if m.lora_r > 0 && !full { let (st, c) = export::save_adapter(m, &dir.to_string_lossy()); fs::write(out.join("adapter_model.safetensors"), st).unwrap(); fs::write(out.join("adapter_config.json"), c).unwrap(); }
        else { fs::write(out.join("model.safetensors"), export::save_model(m, Dt::F32)).unwrap(); fs::write(out.join("config.json"), m.cfg.to_json()).unwrap(); for f in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json", "generation_config.json"] { if dir.join(f).exists() { fs::copy(dir.join(f), out.join(f)).ok(); } } }
    };
    let (mut x, mut y) = (vec![], vec![]); let t0 = Instant::now(); let mut best = v0; let mut log = vec![serde_json::json!({"step":0,"val":v0})];
    let mut toks = 0usize; let mut step = 0usize; let mut ema = f32::NAN;
    loop {
        let el = t0.elapsed().as_secs_f64();
        let (frac, done) = match time_limit { Some(tl) => (el / tl, el >= tl), None => (step as f64 / steps as f64, step >= steps) };
        if done { break; }
        let cur = match time_limit { Some(_) => lr_at((frac * 10000.0) as usize, 10000, if step < warm { 10000 } else { 0 }, lr).min(lr * (step + 1) as f32 / warm.max(1) as f32), None => lr_at(step, steps, warm, lr) };
        sample_data(&data, b, t, &mut rng, &mut x, &mut y);
        let (l, gn) = match gm.as_mut() {
            Some(gg) => gg.step(&x, &y, b, t, cur),
            None => { g.zero(); let (l, c) = m.forward_backward(&x, &y, b, t, &mut ws, Some(&mut g)); let gn = opt.step(&mut m, &g, cur); ((l / c.max(1) as f64) as f32, gn) }
        };
        step += 1; toks += b * t; ema = if ema.is_nan() { l } else { 0.9 * ema + 0.1 * l };
        let last = match time_limit { Some(tl) => t0.elapsed().as_secs_f64() >= tl, None => step == steps };
        if step % ev_every == 0 || last {
            let v = match gm.as_mut() { Some(gg) => gg.evaluate_data(&data, t, eb), None => evaluate_data(&m, &data, t, eb, &mut ws) };
            let el = t0.elapsed().as_secs_f64();
            eprintln!("step {step:>5} · train {ema:.4} · held-out {v:.4} · lr {cur:.2e} · |g| {gn:.2} · {:.0} tok/s · {:.0}s", toks as f64 / el, el);
            log.push(serde_json::json!({"step":step,"train":ema,"val":v,"secs":el}));
            if v < best { best = v; if let Some(gg) = gm.as_ref() { gg.download_trainable(&mut m) } save(&m, &out); }
        }
    }
    if best == v0 { if let Some(gg) = gm.as_ref() { gg.download_trainable(&mut m) } save(&m, &out) }
    fs::write(out.join("train_log.json"), serde_json::to_string_pretty(&serde_json::json!({"base_val":v0,"best_val":best,"log":log})).unwrap()).ok();
    eprintln!("done · held-out loss {v0:.4} → {best:.4} (perplexity {:.1} → {:.1}) · saved to {}", v0.exp(), best.exp(), out.display());
}

/// A token, read on the chain and checked: `pythia check 0x…`.
fn check(a: &Args) {
    use pythia_agent::chain; let mut rules = brain::rules();
    for r in a.s("rule").into_iter().flat_map(|r| r.split(',')) { let (k, v) = r.split_once('=').unwrap_or_else(|| die("--rule looks like wallet=3,top=25")); ok(rules.set(k.trim(), v.trim().parse().unwrap_or_else(|_| die("a rule needs a number")))) }
    let at = a.s("block").map(|b| b.replace(',', "").parse::<u64>().unwrap_or_else(|_| die("--block needs the number of a block")));
    let r = ok(chain::check_at(&chain::Http::new(&brain::desk().key()), a.p(1, "token"), &rules, at, &mut |s| if !a.has("json") { eprintln!("reading {s}…") }));
    if a.has("json") { println!("{}", serde_json::to_string_pretty(&r.to_json()).unwrap()) } else { print!("\n{}\n{}\n\nRead at block {n}. Anybody gets the same: pythia check {} --block {n}\n", r.text(), r.verdict(), r.address, n = r.facts["block"]) }
}

/// The latest release, through the same script that installs it.
fn update() {
    let r = ureq::get("https://api.github.com/repos/PythiaLearning/pythia/releases/latest").set("User-Agent", "pythia").call().map_err(|_| "GitHub does not answer. Try again in a minute".to_string()).and_then(|r| r.into_string().map_err(|e| e.to_string())); let v: serde_json::Value = serde_json::from_str(&ok(r)).unwrap_or_default(); let (tag, mine) = (v["tag_name"].as_str().unwrap_or(""), concat!("v", env!("CARGO_PKG_VERSION")));
    if tag.is_empty() { die("no release found") } if tag == mine { println!("{mine} is the latest version."); return } println!("{mine} here, {tag} on GitHub.");
    let raw = "https://raw.githubusercontent.com/PythiaLearning/pythia/main"; let dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let mut c = if cfg!(windows) { let mut c = std::process::Command::new("powershell"); c.args(["-NoProfile", "-Command", &format!("irm {raw}/install.ps1 | iex")]); c } else { let mut c = std::process::Command::new("sh"); c.args(["-c", &format!("curl -fsSL {raw}/install.sh | sh")]); c };
    if let Some(d) = dir { c.env("PYTHIA_BIN", d); } if !c.status().map_or(false, |s| s.success()) { die("the update did not go through") }
}

/// Every new launch of Pons, one line for each token the user would keep, or for all of them.
fn watch(a: &Args) {
    use pythia_agent::{chain::Http, watch::Watch}; use std::io::Write; let mut w = Watch::default(); eprintln!("Watching the launches on Pons. Ctrl+C stops."); let mut told = 0;
    loop {
        let d = brain::desk(); let r = w.step(&Http::new(&d.key()), &d, &mut |j| { println!("{}  {} ({})  {}", j["address"].as_str().unwrap_or(""), j["name"].as_str().unwrap_or(""), j["symbol"].as_str().unwrap_or(""), j["verdict"].as_str().unwrap_or("")); std::io::stdout().flush().ok(); });
        if a.has("all") || w.read >= told + 10 { if w.read > told { told = w.read; eprintln!("{} read, {} for you", w.read, w.called) } }
        std::thread::sleep(std::time::Duration::from_secs(match r { Ok(true) => 2, Ok(false) => 30, Err(e) => { eprintln!("{e}. Trying again in a minute."); 60 } }))
    }
}

fn agent(a: &Args) {
    use pythia_agent::{memory::Memory, run::{Agent, Event}};
    let dir = &resolve(a.p(1, "model")); let (mut m, tok) = load_to_answer(dir, a);
    if let Some(ad) = a.s("adapter") { load_adapter(&mut m, Path::new(ad)) }
    let tpl = template(dir); let mem = ok(Memory::open(Path::new(a.s("memory").unwrap_or("memory.jsonl"))));
    let mut ag = Agent::new(&tpl, &tok, &m.cfg.eos);
    if let Some(d) = a.s("data") { let v: serde_json::Value = ok(serde_json::from_str(&read_s(Path::new(d))).map_err(|e| e.to_string())); if let Some(o) = v.as_object() { ag.data = o.clone() } }
    let s = Sampler { temperature: a.f("temp", 0.0) as f32, top_k: a.u("top-k", 40), top_p: a.f("top-p", 0.9) as f32, repeat_penalty: a.f("repeat", 1.0) as f32 };
    let max = a.u("max", 300); let mut gm = gpu_fmt(a).map(|f| gpu_model(&mut m, f));
    let ask = |q: &str, m: &mut Model, gm: &mut Option<GpuModel>| {
        let t = ag.run(q, &mem, |ids, stop| {
            if ids.len() + 2 >= m.holds() { return Err("the conversation is longer than the model's context".into()) }
            let n = max.min(m.holds() - ids.len() - 1);
            Ok(match gm.as_mut() { Some(g) => g.generate(ids, n, &s, 0, stop, |_| true), None => generate(m, ids, n, &s, 0, stop, |_| true) })
        }, |e| match e {
            Event::Thinking(t) => eprintln!("  {t}"),
            Event::Call(c) => eprintln!("→ {} {}", c.name, c.arguments),
            Event::Result(_, r) => eprintln!("  {}", r.get("flags").map(|f| f.to_string()).unwrap_or_else(|| r.to_string().chars().take(160).collect())),
            Event::Answer(t) => println!("{t}"),
        });
        match t {
            Ok(t) => if let Some(f) = a.s("save") { let mut o = fs::OpenOptions::new().create(true).append(true).open(f).unwrap(); writeln!(o, "{}", t.to_jsonl()).ok(); },
            Err(e) => eprintln!("error: {e}"),
        }
    };
    if let Some(q) = a.s("ask") { ask(q, &mut m, &mut gm); return }
    eprintln!("Pythia agent · {} · tools: holder_map, liquidity_check, deployer_trace, flow_scan · empty line to quit", dir.display());
    loop { eprint!("\n> "); let mut l = String::new(); if std::io::stdin().read_line(&mut l).unwrap_or(0) == 0 || l.trim().is_empty() { break } ask(l.trim(), &mut m, &mut gm) }
}

fn evaluate_gpu(g: &mut GpuModel, ids: &[u32], mask: &[bool], t: usize, b: usize) -> f32 { g.evaluate(ids, mask, t, b) }

/// Can this computer train a model? A short real training run, then the answer in squares.
fn pc(a: &Args) {
    let tty = std::io::IsTerminal::is_terminal(&std::io::stderr()); let mut last = String::new();
    let r = ok(pythia_gpu::pc::measure(&mut |s, _| if s != last { if tty { eprint!("\r\x1b[K  {s}…") } last = s.into() })); if tty { eprint!("\r\x1b[K") }
    if a.has("json") { println!("{r}"); return }
    let out = std::io::IsTerminal::is_terminal(&std::io::stdout()) && std::env::var_os("NO_COLOR").is_none(); let c = |k: &str, s: &str| if out { format!("\x1b[{k}m{s}\x1b[0m") } else { s.to_string() }; let s = |k: &str| r[k].as_str().unwrap_or("").to_string();
    println!("\n  {}\n", c("1", &match r["most"].as_str() { Some(m) => format!("Yes. This computer has room to train a model of {m}."), None => "It can run small models, but it lacks the memory to train one.".into() }));
    println!("  {}", r["sizes"].as_array().unwrap().iter().map(|x| { let f = x["fits"] == true; format!("{} {}", c(if f { "38;5;202" } else { "38;5;240" }, if f { "■" } else { "□" }), c(if f { "0" } else { "38;5;240" }, x["name"].as_str().unwrap_or(""))) }).collect::<Vec<_>>().join("   "));
    println!("\n  {}  {}{}", c("38;5;245", "measured  "), c("1", &format!("{:.0} tokens a second", r["tok_s"].as_f64().unwrap_or(0.0))), ", training a model of 135M");
    println!("  {}  {}, while learning from it", c("38;5;245", "a book    "), pythia_gpu::pc::time(r["book_s"].as_f64().unwrap_or(0.0)));
    if r["gpu"].is_string() { println!("  {}  {}{}", c("38;5;245", "graphics  "), s("gpu"), r["gpu_gb"].as_f64().map_or(String::new(), |g| format!(", {g:.0} GB"))) }
    println!("  {}  {}, {} threads, {:.0} GB of memory\n", c("38;5;245", "processor "), r["cpu"].as_str().unwrap_or("CPU"), r["threads"], r["ram_gb"].as_f64().unwrap_or(0.0));
}

fn bench(a: &Args) {
    let dir = &resolve(a.p(1, "model")); let (mut m, _) = load(dir, a.has("scratch"), 0); ok(m.can_learn());
    let (b, t, steps) = (a.u("batch", 4), a.u("seq", 256), a.u("steps", 5));
    if a.has("full") { m.set_full_training() } else { m.add_lora(a.u("lora", 16), 32.0, &TARGETS, 0) }
    let mut ws = Ws::new(); let mut g = Grads::new(&m); let mut opt = AdamW::new(&m, 0.0); let mut rng = Rng::new(1);
    let ids: Vec<u32> = (0..b * t).map(|_| rng.below(m.cfg.vocab.min(30000)) as u32).collect(); let tg: Vec<i32> = ids.iter().skip(1).chain([0].iter()).map(|&x| x as i32).collect();
    m.forward_backward(&ids, &tg, b, t, &mut ws, Some(&mut g)); opt.step(&mut m, &g, 1e-5);
    let t0 = Instant::now();
    for _ in 0..steps { g.zero(); m.forward_backward(&ids, &tg, b, t, &mut ws, Some(&mut g)); opt.step(&mut m, &g, 1e-5); }
    let s = t0.elapsed().as_secs_f64() / steps as f64;
    if std::env::var("PYTHIA_PROF").is_ok() { eprintln!("{}", pythia_core::util::prof::report()) }
    let peak = fs::read_to_string("/proc/self/status").ok().and_then(|x| x.lines().find(|l| l.starts_with("VmHWM")).and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()))).map(|kb| kb / 1024.0).unwrap_or(0.0);
    println!("{{\"step_s\": {s:.4}, \"tok_s\": {:.1}, \"params\": {}, \"trainable\": {}, \"peak_mb\": {peak:.0}}}", (b * t) as f64 / s, m.n_params(), m.n_trainable());
}

fn pull(a: &Args) { let out = pull_repo(a.p(1, "model id, e.g. HuggingFaceTB/SmolLM2-135M"), a.s("dir").unwrap_or("models")); println!("{}", out.display()); }

fn pull_repo(repo: &str, base: &str) -> PathBuf {
    let out = Path::new(base).join(repo.replace('/', "--")); fs::create_dir_all(&out).ok();
    // the large mixtures of experts are used from their 4-bit file, straight to the disk
    if repo.contains("-A3B") && io::light(repo).is_some() {
        let (tell, told) = std::sync::mpsc::channel(); std::thread::scope(|s| { s.spawn(move || for t in told { if let brain::Tell::Download { file, done, total } = t { eprint!("\r  {file}: {} / {}   ", file_size(done as usize), file_size(total as usize)) } }); let r = brain::download(repo, &out, &std::sync::atomic::AtomicBool::new(false), &tell); drop(tell); ok(r) }); eprintln!(); return out;
    }
    let get = |f: &str| -> Option<Vec<u8>> {
        let url = format!("https://huggingface.co/{repo}/resolve/main/{f}");
        let mut req = ureq::get(&url); if let Ok(t) = std::env::var("HF_TOKEN") { req = req.set("Authorization", &format!("Bearer {t}")) }
        match req.call() {
            Ok(r) => {
                let total: usize = r.header("Content-Length").and_then(|x| x.parse().ok()).unwrap_or(0);
                let mut rd = r.into_reader(); let mut buf = vec![]; let mut chunk = vec![0u8; 1 << 20]; let mut last = Instant::now();
                loop {
                    let n = std::io::Read::read(&mut rd, &mut chunk).unwrap_or_else(|e| die(&format!("{f}: {e}")));
                    if n == 0 { break; } buf.extend_from_slice(&chunk[..n]);
                    if last.elapsed().as_millis() > 500 { eprint!("\r  {f}: {} / {}   ", human(buf.len()), human(total)); last = Instant::now(); }
                }
                eprintln!("\r  {f}: {}            ", human(buf.len())); Some(buf)
            }
            Err(ureq::Error::Status(404, _)) => None,
            Err(e) => die(&format!("{url}: {e}")),
        }
    };
    for f in ["config.json", "tokenizer.json"] { fs::write(out.join(f), get(f).unwrap_or_else(|| die(&format!("{repo}: no {f}")))).unwrap(); }
    for f in ["tokenizer_config.json", "generation_config.json", "special_tokens_map.json"] { if let Some(b) = get(f) { fs::write(out.join(f), b).unwrap() } }
    ok(Cfg::from_json(&read_s(&out.join("config.json"))).map(|_| ()));
    if let Some(idx) = get("model.safetensors.index.json") {
        fs::write(out.join("model.safetensors.index.json"), &idx).unwrap();
        for p in ok(io::weight_files(&out)) { let f = p.file_name().unwrap().to_string_lossy().to_string(); if !p.exists() { fs::write(&p, get(&f).unwrap()).unwrap() } }
    } else { fs::write(out.join("model.safetensors"), get("model.safetensors").unwrap_or_else(|| die("no model.safetensors"))).unwrap() }
    out
}
