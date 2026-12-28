//! Interop with the Hugging Face ecosystem: PEFT LoRA adapters and plain safetensors checkpoints.
use crate::{model::*, safetensors::{self, Dt, StFile}, Res};
use serde_json::{json, Value};

/// PEFT-compatible `adapter_model.safetensors` + `adapter_config.json`.
pub fn save_adapter(m: &Model, base: &str) -> (Vec<u8>, String) {
    let mut ts = vec![];
    for (i, n, l) in m.lins() {
        if let (Some(a), Some(b)) = (l.la, l.lb) {
            let pre = format!("base_model.model.{}", Model::lin_prefix(i, n));
            ts.push((format!("{pre}.lora_A.weight"), m.shapes[a].clone(), &m.p[a][..]));
            ts.push((format!("{pre}.lora_B.weight"), m.shapes[b].clone(), &m.p[b][..]));
        }
    }
    let alpha = m.lora_scale * m.lora_r as f32;
    let cfg = json!({"peft_type":"LORA","task_type":"CAUSAL_LM","base_model_name_or_path":base,"r":m.lora_r,"lora_alpha":alpha,
        "target_modules":m.lora_targets,"lora_dropout":0.0,"bias":"none","fan_in_fan_out":false,"inference_mode":true,"use_rslora":false,"use_dora":false,
        "init_lora_weights":true,"modules_to_save":null,"layers_to_transform":null,"layers_pattern":null,"revision":null});
    (safetensors::write(&ts, Dt::F32, &[("format", "pt")]), serde_json::to_string_pretty(&cfg).unwrap())
}

/// Load a PEFT LoRA adapter (from Pythia or from the PEFT library) onto a base model.
pub fn load_adapter(m: &mut Model, cfg_json: &str, st: &StFile) -> Res<()> {
    let c: Value = serde_json::from_str(cfg_json).map_err(|e| format!("adapter_config.json: {e}"))?;
    if c["peft_type"].as_str().unwrap_or("LORA") != "LORA" { return Err("only LoRA adapters are supported".into()); }
    if c["use_dora"].as_bool().unwrap_or(false) { return Err("DoRA adapters not supported".into()); }
    let r = c["r"].as_u64().ok_or("adapter_config: missing r")? as usize; let alpha = c["lora_alpha"].as_f64().unwrap_or(r as f64) as f32;
    let names = st.names();
    let key = |i: usize, n: &str, ab: &str| -> Option<String> {
        let suffix = format!("{}.lora_{ab}.weight", Model::lin_prefix(i, n));
        names.iter().find(|k| k.ends_with(&suffix) || k.ends_with(&suffix.replace(".weight", ".default.weight"))).cloned()
    };
    let targets: Vec<&str> = TARGETS.iter().cloned().filter(|n| key(0, n, "A").is_some()).collect();
    if targets.is_empty() { return Err("adapter has no LoRA weights for this architecture".into()); }
    m.can_learn()?; m.add_lora(r, alpha, &targets, 0);
    if c["use_rslora"].as_bool().unwrap_or(false) { m.lora_scale = alpha / (r as f32).sqrt(); }
    let ls: Vec<(usize, &str, Lin)> = m.lins().into_iter().map(|(i, n, l)| (i, n, l.clone())).collect();
    for (i, n, l) in ls {
        if let (Some(a), Some(b)) = (l.la, l.lb) {
            for (idx, ab) in [(a, "A"), (b, "B")] {
                let k = key(i, n, ab).ok_or(format!("adapter: missing layer {i} {n} lora_{ab}"))?;
                let (v, _) = st.get(&k).unwrap()?;
                if v.len() != m.p[idx].len() { return Err(format!("adapter: {k} has wrong shape")); }
                m.p[idx] = v;
            }
        }
    }
    Ok(())
}

/// All base weights under their Hugging Face names (LoRA tensors excluded).
pub fn save_model(m: &Model, dt: Dt) -> Vec<u8> {
    let ws: Vec<(usize, std::borrow::Cow<[f32]>)> = (0..m.p.len()).filter(|&i| !m.names[i].contains("lora_")).map(|i| {
        let w = m.weight(i).expect("reading model weights"); let s = m.norm_shift(i); (i, if s != 0.0 { std::borrow::Cow::Owned(w.iter().map(|x| x - s).collect()) } else { w }) }).collect();
    let ts: Vec<_> = ws.iter().map(|(i, w)| (m.names[*i].clone(), m.shapes[*i].clone(), &w[..])).collect();
    safetensors::write(&ts, dt, &[("format", "pt")])
}
