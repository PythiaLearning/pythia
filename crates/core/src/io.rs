//! Reading a model folder (config.json, tokenizer.json, one or more safetensors files)
//! and a trained LoRA adapter folder from disk.
use crate::{config::Cfg, export, model::Model, safetensors::StFile, tokenizer::Tokenizer, Res};
use std::{fs, path::{Path, PathBuf}};

fn read(p: &Path) -> Res<Vec<u8>> { fs::read(p).map_err(|e| format!("{}: {e}", p.display())) }
fn read_s(p: &Path) -> Res<String> { String::from_utf8(read(p)?).map_err(|_| format!("{}: not UTF-8", p.display())) }

/// Models whose weights are also published in 4 bits, a third of the download: the model, then where its
/// file is, pinned to one version. They answer and learn like the full ones, a little less exact.
pub const LIGHT: [(&str, &str); 10] = [
    ("HuggingFaceTB/SmolLM2-135M-Instruct", "bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_0.gguf"),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "bartowski/SmolLM2-360M-Instruct-GGUF/resolve/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec/SmolLM2-360M-Instruct-Q4_0.gguf"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/41ba88dbac95fed2528c92514c131d73eb5a174b/Qwen2.5-0.5B-Instruct-Q4_0.gguf"),
    ("Qwen/Qwen3-0.6B", "unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_0.gguf"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/9eadc66189c7641e1ddd226b8267a9119b2ce2d4/Qwen2.5-1.5B-Instruct-Q4_0.gguf"),
    ("Qwen/Qwen3-1.7B", "unsloth/Qwen3-1.7B-GGUF/resolve/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_0.gguf"),
    ("Qwen/Qwen3-4B", "unsloth/Qwen3-4B-GGUF/resolve/22c9fc8a8c7700b76a1789366280a6a5a1ad1120/Qwen3-4B-Q4_0.gguf"),
    ("Qwen/Qwen3-8B", "unsloth/Qwen3-8B-GGUF/resolve/a6adef130ffb23ddaf1a62fec9dced968c9bc482/Qwen3-8B-Q4_K_M.gguf"),
    ("Qwen/Qwen3-30B-A3B-Instruct-2507", "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/eea7b2be5805a5f151f8847ede8e5f9a9284bf77/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"),
    ("Qwen/Qwen3.6-35B-A3B", "unsloth/Qwen3.6-35B-A3B-GGUF/resolve/a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf"),
];
/// Models that are more than a small computer can hold, with the memory it takes to run them at all, in GB.
const LARGE: [(&str, f64); 3] = [("Qwen/Qwen3-8B", 7.0), ("Qwen/Qwen3-30B-A3B-Instruct-2507", 11.0), ("Qwen/Qwen3.6-35B-A3B", 13.0)];
/// Is this computer large enough for a model? Asked before the download, not after.
#[cfg(not(target_arch = "wasm32"))]
pub fn room_for(repo: &str) -> Res<()> {
    let Some((_, need)) = LARGE.iter().find(|l| l.0 == repo) else { return Ok(()) };
    match crate::shelf::memory() { Some((all, _)) if (all as f64) < need * 1e9 => Err(format!("{} is too large for this computer: it needs {need:.0} GB of memory, better 16, and there are {:.1}. Pick a smaller model", repo.rsplit('/').next().unwrap_or(repo), all as f64 / 1e9)), _ => Ok(()) }
}
/// Where the light weights of a model are, unless PYTHIA_FULL asks for the full ones.
pub fn light(repo: &str) -> Option<&'static str> { if std::env::var_os("PYTHIA_FULL").is_some() { return None } LIGHT.iter().find(|l| l.0 == repo).map(|l| l.1) }

/// The weight files of a model folder, following `model.safetensors.index.json` when the model is sharded.
pub fn weight_files(dir: &Path) -> Res<Vec<PathBuf>> {
    let idx = dir.join("model.safetensors.index.json");
    if idx.exists() {
        let v: serde_json::Value = serde_json::from_str(&read_s(&idx)?).map_err(|e| format!("index: {e}"))?;
        let mut f: Vec<String> = v["weight_map"].as_object().map(|o| o.values().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
        f.sort(); f.dedup(); return Ok(f.iter().map(|x| dir.join(x)).collect());
    }
    let (full, light) = (dir.join("model.safetensors"), dir.join("model.gguf")); Ok(vec![if !full.exists() && light.exists() { light } else { full }])
}

pub fn load_config(dir: &Path) -> Res<Cfg> { Cfg::from_json(&read_s(&dir.join("config.json"))?) }
pub fn load_tokenizer(dir: &Path) -> Res<Tokenizer> { Tokenizer::from_json(&read_s(&dir.join("tokenizer.json"))?) }

fn open_files(dir: &Path) -> Res<Vec<StFile>> {
    #[cfg(not(target_arch = "wasm32"))] { weight_files(dir)?.iter().map(|p| StFile::open(p)).collect() }
    #[cfg(target_arch = "wasm32")] { weight_files(dir)?.iter().map(|p| StFile::parse(read(p)?)).collect() }
}
/// Do the files open, and is every matrix of the model in them? The weights themselves are not read.
pub fn check(dir: &Path) -> Res<()> { load_dir_lazy(dir).map(|_| ()) }
/// Load a Hugging Face style model folder, every weight in memory as f32 (for the CPU).
pub fn load_dir(dir: &Path) -> Res<(Model, Tokenizer)> {
    let cfg = load_config(dir)?; let mut tok = load_tokenizer(dir)?; tok.limit(cfg.vocab);
    Ok((Model::load(cfg, &open_files(dir)?)?, tok))
}
/// Open a model folder without reading its matrices; they are read one at a time when needed
/// (uploading to a GPU, exporting). A 7B model opens in a few hundred megabytes of RAM.
pub fn load_dir_lazy(dir: &Path) -> Res<(Model, Tokenizer)> {
    let cfg = load_config(dir)?; let mut tok = load_tokenizer(dir)?; tok.limit(cfg.vocab);
    Ok((Model::load_lazy(cfg, open_files(dir)?)?, tok))
}

/// Attach a PEFT LoRA adapter folder (adapter_config.json + adapter_model.safetensors).
pub fn load_adapter_dir(m: &mut Model, dir: &Path) -> Res<()> {
    let c = read_s(&dir.join("adapter_config.json"))?; let st = StFile::parse(read(&dir.join("adapter_model.safetensors"))?)?;
    export::load_adapter(m, &c, &st)
}

/// The files that go with merged weights: copies of the model's own, except that a Gemma that also
/// reads images gets the configuration of its text model, the only part saved.
pub fn copy_model_files(m: &Model, from: &Path, to: &Path) -> Res<()> {
    for f in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "special_tokens_map.json"] { if from.join(f).exists() { fs::copy(from.join(f), to.join(f)).map_err(|e| format!("{f}: {e}"))?; } }
    let c = read_s(&from.join("config.json"))?; let v: serde_json::Value = serde_json::from_str(&c).map_err(|e| format!("config.json: {e}"))?;
    fs::write(to.join("config.json"), if v["text_config"].is_object() { m.cfg.to_json() } else { c }).map_err(|e| e.to_string())
}

/// Write a PEFT LoRA adapter folder that PEFT, llama.cpp and Pythia can all load.
pub fn save_adapter_dir(m: &Model, base: &str, dir: &Path) -> Res<()> {
    fs::create_dir_all(dir).map_err(|e| e.to_string())?; let (st, c) = export::save_adapter(m, base);
    fs::write(dir.join("adapter_model.safetensors"), st).map_err(|e| e.to_string())?; fs::write(dir.join("adapter_config.json"), c).map_err(|e| e.to_string())
}
