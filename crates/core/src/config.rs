use crate::Res;
use serde_json::{json, Value};

#[derive(Clone, Debug)]
pub struct RopeScaling { pub factor: f32, pub low: f32, pub high: f32, pub orig: f32 }

/// Model hyper-parameters, read from a Hugging Face `config.json`.
#[derive(Clone, Debug)]
pub struct Cfg {
    pub arch: String,
    pub vocab: usize,
    pub dim: usize,
    pub ffn: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub theta: f32,
    pub rope_scaling: Option<RopeScaling>,
    pub tie: bool,
    pub qkv_bias: bool,
    pub o_bias: bool,
    /// RMS norm on each head's queries and keys (Qwen3)
    pub qk_norm: bool,
    pub max_pos: usize,
    pub bos: Option<u32>,
    pub eos: Vec<u32>,
}

/// f32 -> shortest decimal (1e-5 instead of 9.99999974e-6)
fn tidy(x: f32) -> f64 { format!("{x}").parse().unwrap_or(x as f64) }
fn u(v: &Value, k: &str) -> Option<usize> { v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize) }
fn f(v: &Value, k: &str) -> Option<f32> { v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32) }

impl Cfg {
    pub fn from_json(s: &str) -> Res<Cfg> {
        let v: Value = serde_json::from_str(s).map_err(|e| format!("config.json: {e}"))?;
        let arch = v.get("model_type").and_then(|x| x.as_str()).unwrap_or("llama").to_string();
        if !["llama", "mistral", "qwen2", "qwen3", "smollm"].contains(&arch.as_str()) {
            return Err(format!("model_type '{arch}' is not supported yet (supported: llama, mistral, qwen2, qwen3)"));
        }
        if let Some(a) = v.get("hidden_act").and_then(|x| x.as_str()) { if a != "silu" { return Err(format!("hidden_act '{a}' not supported")); } }
        if v.get("mlp_bias").and_then(|x| x.as_bool()).unwrap_or(false) { return Err("mlp_bias not supported".into()); }
        if v.get("use_sliding_window").and_then(|x| x.as_bool()).unwrap_or(false) { return Err("sliding window attention is not supported".into()) }
        let need = |k: &str| u(&v, k).ok_or(format!("config.json: missing {k}"));
        let dim = need("hidden_size")?; let heads = need("num_attention_heads")?;
        // transformers >= 5 stores rope settings in `rope_parameters`; older configs use rope_theta / rope_scaling
        let rp = v.get("rope_parameters").filter(|x| x.is_object());
        let theta = rp.and_then(|r| f(r, "rope_theta")).or(f(&v, "rope_theta")).unwrap_or(10000.0);
        let rope_scaling = match rp.or(v.get("rope_scaling")) {
            None | Some(Value::Null) => None,
            Some(r) => {
                let t = r.get("rope_type").or(r.get("type")).and_then(|x| x.as_str()).unwrap_or("");
                match t {
                    "llama3" => Some(RopeScaling {
                        factor: f(r, "factor").unwrap_or(8.0), low: f(r, "low_freq_factor").unwrap_or(1.0),
                        high: f(r, "high_freq_factor").unwrap_or(4.0), orig: f(r, "original_max_position_embeddings").unwrap_or(8192.0),
                    }),
                    "default" => None,
                    _ => return Err(format!("rope_scaling type '{t}' not supported")),
                }
            }
        };
        let eos = match v.get("eos_token_id") {
            Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect(),
            Some(x) => x.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
            None => vec![],
        };
        let qkv_bias = arch == "qwen2" || v.get("attention_bias").and_then(|x| x.as_bool()).unwrap_or(false);
        Ok(Cfg {
            vocab: need("vocab_size")?, dim, ffn: need("intermediate_size")?, layers: need("num_hidden_layers")?, heads,
            kv_heads: u(&v, "num_key_value_heads").unwrap_or(heads),
            // Transformers' own default for Qwen3 when the field is missing
            head_dim: u(&v, "head_dim").unwrap_or(if arch == "qwen3" { 128 } else { dim / heads }),
            eps: f(&v, "rms_norm_eps").unwrap_or(1e-6), theta, rope_scaling,
            tie: v.get("tie_word_embeddings").and_then(|x| x.as_bool()).unwrap_or(false), qkv_bias, o_bias: arch != "qwen2" && qkv_bias, qk_norm: arch == "qwen3",
            max_pos: u(&v, "max_position_embeddings").unwrap_or(4096),
            bos: v.get("bos_token_id").and_then(|x| x.as_u64()).map(|x| x as u32), eos, arch,
        })
    }

    /// A Hugging Face compatible config.json for this model.
    pub fn to_json(&self) -> String {
        let mut v = json!({
            "architectures": [match self.arch.as_str() { "qwen2" => "Qwen2ForCausalLM", "qwen3" => "Qwen3ForCausalLM", _ => "LlamaForCausalLM" }],
            "model_type": match self.arch.as_str() { "qwen2" => "qwen2", "qwen3" => "qwen3", _ => "llama" },
            "vocab_size": self.vocab, "hidden_size": self.dim, "intermediate_size": self.ffn,
            "num_hidden_layers": self.layers, "num_attention_heads": self.heads, "num_key_value_heads": self.kv_heads,
            "head_dim": self.head_dim, "rms_norm_eps": tidy(self.eps), "rope_theta": tidy(self.theta), "hidden_act": "silu",
            "tie_word_embeddings": self.tie, "max_position_embeddings": self.max_pos, "torch_dtype": "float32",
            "attention_bias": self.qkv_bias && self.arch != "qwen2", "mlp_bias": false,
        });
        if let Some(b) = self.bos { v["bos_token_id"] = json!(b) }
        if self.eos.len() == 1 { v["eos_token_id"] = json!(self.eos[0]) } else if !self.eos.is_empty() { v["eos_token_id"] = json!(self.eos) }
        if let Some(r) = &self.rope_scaling {
            v["rope_scaling"] = json!({"rope_type":"llama3","factor":r.factor,"low_freq_factor":r.low,"high_freq_factor":r.high,"original_max_position_embeddings":r.orig as u64});
        }
        serde_json::to_string_pretty(&v).unwrap()
    }
    pub fn qdim(&self) -> usize { self.heads * self.head_dim }
    pub fn kdim(&self) -> usize { self.kv_heads * self.head_dim }
}
