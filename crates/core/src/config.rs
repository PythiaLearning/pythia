use crate::Res;
use serde_json::{json, Value};

#[derive(Clone, Debug)]
pub struct RopeScaling { pub factor: f32, pub low: f32, pub high: f32, pub orig: f32 }

/// What Gemma 3 does differently from Llama: scaled embeddings, a norm before and after each block,
/// GELU gates, and most layers looking only at the last `window` tokens, with their own rotary base.
#[derive(Clone, Debug)]
pub struct Gemma { pub window: usize, pub full: Vec<bool>, pub local_theta: f32, pub linear: f32, pub q_scalar: f32 }

/// Mixture of experts: each layer holds `experts` small MLPs, and each token goes through the `used` ones its router likes best.
#[derive(Clone, Debug)]
pub struct Moe { pub experts: usize, pub used: usize, pub ffn: usize, /** the shares of the chosen ones are made to add up to 1 */ pub norm: bool, /** layers that keep one plain MLP */ pub dense: Vec<usize> }

/// Qwen 3.5 and 3.6: most layers have linear attention (see `delta.rs`), the others a gate on what attention gives back, positions turn only
/// the first `turned` numbers of each head, and every layer has one more expert that all tokens go through.
#[derive(Clone, Debug)]
pub struct Net { pub full: Vec<bool>, pub key_heads: usize, pub heads: usize, pub key_dim: usize, pub dim: usize, pub conv: usize, pub turned: usize, pub shared: usize }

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
    pub gemma: Option<Gemma>,
    pub moe: Option<Moe>,
    pub net: Option<Net>,
    pub max_pos: usize,
    pub bos: Option<u32>,
    pub eos: Vec<u32>,
}

/// f32 -> shortest decimal (1e-5 instead of 9.99999974e-6)
fn tidy(x: f32) -> f64 { format!("{x}").parse().unwrap_or(x as f64) }
fn u(v: &Value, k: &str) -> Option<usize> { v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize) }
fn eos_of(v: &Value) -> Vec<u32> {
    match v.get("eos_token_id") { Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect(), Some(x) => x.as_u64().map(|x| vec![x as u32]).unwrap_or_default(), None => vec![] }
}
fn f(v: &Value, k: &str) -> Option<f32> { v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32) }

impl Cfg {
    pub fn from_json(s: &str) -> Res<Cfg> {
        let mut v: Value = serde_json::from_str(s).map_err(|e| format!("config.json: {e}"))?;
        // the models that also read images keep their language model in `text_config`; that is the part used here
        if v["model_type"] == "gemma3" { if let Some(mut t) = v.get("text_config").cloned() { for k in ["eos_token_id", "bos_token_id"] { if t.get(k).is_none() && v.get(k).is_some() { t[k] = v[k].clone() } } t["model_type"] = json!("gemma3_text"); v = t } }
        if v["model_type"] == "qwen3_5_moe" { if let Some(mut t) = v.get("text_config").cloned() { for k in ["eos_token_id", "bos_token_id", "tie_word_embeddings"] { if t.get(k).map_or(true, |x| x.is_null()) && v.get(k).is_some() { t[k] = v[k].clone() } } v = t } v["model_type"] = json!("qwen3_5_moe_text") }
        let arch = v.get("model_type").and_then(|x| x.as_str()).unwrap_or("llama").to_string();
        if arch == "gemma3_text" { return Cfg::gemma3(&v) }
        if !["llama", "mistral", "qwen2", "qwen3", "qwen3_moe", "qwen3_5_moe_text", "smollm"].contains(&arch.as_str()) {
            return Err(format!("model_type '{arch}' is not supported yet (supported: llama, mistral, qwen2, qwen3, qwen3_moe, qwen3_5_moe, gemma3)"));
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
        let eos = eos_of(&v); let layers = need("num_hidden_layers")?;
        // the published files say num_experts, the ones Transformers 5 writes num_local_experts
        let hybrid = arch == "qwen3_5_moe_text"; let moe = if hybrid || arch == "qwen3_moe" { let experts = u(&v, "num_experts").or(u(&v, "num_local_experts")).unwrap_or(128); let step = u(&v, "decoder_sparse_step").unwrap_or(1).max(1); let plain: Vec<usize> = v["mlp_only_layers"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect()).unwrap_or_default();
            let m = Moe { experts, used: u(&v, "num_experts_per_tok").unwrap_or(8), ffn: u(&v, "moe_intermediate_size").unwrap_or(768), norm: hybrid || v["norm_topk_prob"].as_bool().unwrap_or(false), dense: (0..layers).filter(|i| experts == 0 || plain.contains(i) || (i + 1) % step != 0).collect() };
            if m.dense.len() < layers && (m.used == 0 || m.used > m.experts) { return Err(format!("config.json: {} experts used out of {}", m.used, m.experts)) } Some(m) } else { None };
        let qkv_bias = arch == "qwen2" || v.get("attention_bias").and_then(|x| x.as_bool()).unwrap_or(false);
        let head_dim = u(&v, "head_dim").unwrap_or(match arch.as_str() { "qwen3" => 128, "qwen3_5_moe_text" => 256, _ => dim / heads }); // Transformers' own defaults when the field is missing
        let net = if hybrid {
            let n = |k: &str, d: usize| u(&v, k).unwrap_or(d); let full: Vec<bool> = match v["layer_types"].as_array() { Some(a) => a.iter().map(|x| x == "full_attention").collect(), None => { let every = n("full_attention_interval", 4).max(1); (0..layers).map(|i| (i + 1) % every == 0).collect() } };
            if full.len() != layers { return Err("config.json: layer_types does not match num_hidden_layers".into()) } let part = rp.and_then(|r| f(r, "partial_rotary_factor")).or(f(&v, "partial_rotary_factor")).unwrap_or(0.25);
            let x = Net { full, key_heads: n("linear_num_key_heads", 16), heads: n("linear_num_value_heads", 32), key_dim: n("linear_key_head_dim", 128), dim: n("linear_value_head_dim", 128), conv: n("linear_conv_kernel_dim", 4).max(1), turned: (head_dim as f32 * part) as usize, shared: n("shared_expert_intermediate_size", 512) };
            if x.key_heads == 0 || x.heads % x.key_heads != 0 { return Err("config.json: the heads of the linear attention do not match".into()) } Some(x) } else { None };
        Ok(Cfg {
            vocab: need("vocab_size")?, dim, ffn: if hybrid { 0 } else { need("intermediate_size")? }, layers, heads,
            kv_heads: u(&v, "num_key_value_heads").unwrap_or(heads),
            head_dim,
            eps: f(&v, "rms_norm_eps").unwrap_or(1e-6), theta, rope_scaling,
            tie: v.get("tie_word_embeddings").and_then(|x| x.as_bool()).unwrap_or(false), qkv_bias, o_bias: arch != "qwen2" && qkv_bias, qk_norm: arch.starts_with("qwen3"), gemma: None, moe, net,
            max_pos: u(&v, "max_position_embeddings").unwrap_or(4096),
            bos: v.get("bos_token_id").and_then(|x| x.as_u64()).map(|x| x as u32), eos, arch,
        })
    }

    /// Fields missing from Google's own files take Transformers' defaults for `Gemma3TextConfig`.
    fn gemma3(v: &Value) -> Res<Cfg> {
        let n = |k: &str, d: usize| u(v, k).unwrap_or(d); let on = |k: &str| v.get(k).and_then(|x| x.as_bool()).unwrap_or(false);
        for k in ["attn_logit_softcapping", "final_logit_softcapping"] { if v.get(k).map_or(false, |x| !x.is_null()) { return Err(format!("{k} is not supported")) } }
        if on("use_bidirectional_attention") { return Err("this Gemma reads in both directions (an embedding model); it cannot write text".into()) }
        if let Some(a) = v.get("hidden_activation").and_then(|x| x.as_str()) { if a != "gelu_pytorch_tanh" { return Err(format!("hidden_activation '{a}' not supported")) } }
        let layers = n("num_hidden_layers", 26); let every = n("sliding_window_pattern", 6).max(1);
        let full: Vec<bool> = match v.get("layer_types").and_then(|x| x.as_array()) { Some(a) => a.iter().map(|x| x == "full_attention").collect(), None => (0..layers).map(|i| (i + 1) % every == 0).collect() };
        if full.len() != layers { return Err("config.json: layer_types does not match num_hidden_layers".into()) }
        // rope: one entry per kind of layer (transformers >= 5), or rope_theta, rope_local_base_freq and rope_scaling
        let (rf, rs) = (&v["rope_parameters"]["full_attention"], &v["rope_parameters"]["sliding_attention"]);
        let r = if rf.is_object() { rf } else { &v["rope_scaling"] };
        let linear = match r.get("rope_type").or(r.get("type")).and_then(|x| x.as_str()).unwrap_or("default") { "default" => 1.0, "linear" => f(r, "factor").unwrap_or(1.0), t => return Err(format!("rope_scaling type '{t}' not supported")) };
        if rs.get("rope_type").map_or(false, |t| t != "default") { return Err("rope scaling on the sliding layers is not supported".into()) }
        let qkv_bias = on("attention_bias");
        let c = Cfg {
            arch: "gemma3_text".into(), vocab: n("vocab_size", 262_208), dim: n("hidden_size", 2304), ffn: n("intermediate_size", 9216), layers, heads: n("num_attention_heads", 8), kv_heads: n("num_key_value_heads", 4), head_dim: n("head_dim", 256),
            eps: f(v, "rms_norm_eps").unwrap_or(1e-6), theta: f(rf, "rope_theta").or(f(v, "rope_theta")).unwrap_or(1e6), rope_scaling: None,
            tie: v.get("tie_word_embeddings").and_then(|x| x.as_bool()).unwrap_or(true), qkv_bias, o_bias: qkv_bias, qk_norm: true,
            gemma: Some(Gemma { window: n("sliding_window", 4096), full, local_theta: f(rs, "rope_theta").or(f(v, "rope_local_base_freq")).unwrap_or(1e4), linear, q_scalar: f(v, "query_pre_attn_scalar").unwrap_or(256.0) }),
            moe: None, net: None, max_pos: n("max_position_embeddings", 131_072), bos: Some(n("bos_token_id", 2) as u32), eos: if v.get("eos_token_id").is_some() { eos_of(v) } else { vec![1] },
        };
        Ok(c)
    }

    /// Attention scores are divided by the square root of this.
    pub fn attn_scale(&self) -> f32 { 1.0 / self.gemma.as_ref().map_or(self.head_dim as f32, |g| g.q_scalar).sqrt() }
    /// How many of the last tokens layer `l` sees; 0 means all of them.
    pub fn window(&self, l: usize) -> usize { self.gemma.as_ref().map_or(0, |g| if g.full[l] { 0 } else { g.window }) }
    /// Gemma multiplies the embeddings by the square root of the width.
    pub fn embed_scale(&self) -> f32 { if self.gemma.is_some() { (self.dim as f32).sqrt() } else { 1.0 } }

    /// A Hugging Face compatible config.json for this model.
    pub fn to_json(&self) -> String {
        let mut v = json!({
            "architectures": [match self.arch.as_str() { "qwen2" => "Qwen2ForCausalLM", "qwen3" => "Qwen3ForCausalLM", "qwen3_moe" => "Qwen3MoeForCausalLM", "qwen3_5_moe_text" => "Qwen3_5MoeForCausalLM", _ => "LlamaForCausalLM" }],
            "model_type": match self.arch.as_str() { "qwen2" => "qwen2", "qwen3" => "qwen3", "qwen3_moe" => "qwen3_moe", "qwen3_5_moe_text" => "qwen3_5_moe_text", _ => "llama" },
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
        if let Some(m) = &self.moe { v["num_experts"] = json!(m.experts); v["num_experts_per_tok"] = json!(m.used); v["moe_intermediate_size"] = json!(m.ffn); v["norm_topk_prob"] = json!(m.norm); v["mlp_only_layers"] = json!(m.dense); v["decoder_sparse_step"] = json!(1) }
        if let Some(n) = &self.net { v["layer_types"] = n.full.iter().map(|f| if *f { "full_attention" } else { "linear_attention" }).collect(); for (k, x) in [("linear_num_key_heads", n.key_heads), ("linear_num_value_heads", n.heads), ("linear_key_head_dim", n.key_dim), ("linear_value_head_dim", n.dim), ("linear_conv_kernel_dim", n.conv), ("shared_expert_intermediate_size", n.shared)] { v[k] = json!(x) }
            v["rope_parameters"] = json!({"rope_type": "default", "rope_theta": tidy(self.theta), "partial_rotary_factor": n.turned as f64 / self.head_dim as f64}); v.as_object_mut().unwrap().remove("rope_theta"); }
        if let Some(g) = &self.gemma {
            v["architectures"] = json!(["Gemma3ForCausalLM"]); v["model_type"] = json!("gemma3_text"); let o = v.as_object_mut().unwrap(); for k in ["hidden_act", "mlp_bias"] { o.remove(k); }
            v["hidden_activation"] = json!("gelu_pytorch_tanh"); v["query_pre_attn_scalar"] = json!(tidy(g.q_scalar)); if g.q_scalar.fract() == 0.0 { v["query_pre_attn_scalar"] = json!(g.q_scalar as u64) }
            v["sliding_window"] = json!(g.window); v["rope_local_base_freq"] = json!(tidy(g.local_theta)); v["attn_logit_softcapping"] = Value::Null; v["final_logit_softcapping"] = Value::Null;
            v["layer_types"] = g.full.iter().map(|f| if *f { "full_attention" } else { "sliding_attention" }).collect();
            if g.linear != 1.0 { v["rope_scaling"] = json!({"rope_type": "linear", "factor": tidy(g.linear)}) }
        }
        serde_json::to_string_pretty(&v).unwrap()
    }
    /// The linear attention of layer `l`, when it has one.
    pub fn delta(&self, l: usize) -> Option<&Net> { self.net.as_ref().filter(|n| !n.full[l]) }
    /// How many numbers of each head turn with the position.
    pub fn turned(&self) -> usize { self.net.as_ref().map_or(self.head_dim, |n| n.turned) }
    /// The experts of layer `l`, or nothing when it has one plain MLP.
    pub fn experts(&self, l: usize) -> Option<&Moe> { self.moe.as_ref().filter(|m| !m.dense.contains(&l)) }
    pub fn qdim(&self) -> usize { self.heads * self.head_dim }
    pub fn kdim(&self) -> usize { self.kv_heads * self.head_dim }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Model;
    /// Google's own configurations: the number of weights must be the one Hugging Face counts in the files.
    #[test]
    fn gemma3_sizes() {
        let size = |j: &str| { let c = Cfg::from_json(j).unwrap(); let n = Model::skeleton(Cfg { vocab: 8, ..c.clone() }).n_params() + (c.vocab - 8) * c.dim; (c, n) };
        let (c, n) = size(r#"{"model_type":"gemma3_text","_sliding_window_pattern":6,"head_dim":256,"hidden_size":640,"intermediate_size":2048,"max_position_embeddings":32768,"num_attention_heads":4,"num_hidden_layers":18,"num_key_value_heads":1,"query_pre_attn_scalar":256,"rope_local_base_freq":10000.0,"rope_scaling":null,"rope_theta":1000000.0,"sliding_window":512,"vocab_size":262144,"eos_token_id":106}"#);
        assert_eq!(n, 268_098_176); assert_eq!((c.window(0), c.window(5), c.window(17), c.theta, c.tie), (512, 0, 0, 1e6, true)); assert_eq!(c.eos, [106]);
        let (_, n) = size(r#"{"model_type":"gemma3_text","head_dim":256,"hidden_size":1152,"intermediate_size":6912,"num_attention_heads":4,"num_hidden_layers":26,"num_key_value_heads":1,"sliding_window":512,"sliding_window_pattern":6,"vocab_size":262144}"#);
        assert_eq!(n, 999_885_952);
        // what is written back reads the same, linear rope scaling included
        let a = Cfg::from_json(r#"{"model_type":"gemma3","eos_token_id":[1,106],"text_config":{"hidden_size":2560,"intermediate_size":10240,"num_hidden_layers":34,"rope_scaling":{"factor":8.0,"rope_type":"linear"},"sliding_window":1024}}"#).unwrap();
        let b = Cfg::from_json(&a.to_json()).unwrap(); assert_eq!(format!("{a:?}"), format!("{b:?}")); assert_eq!((a.eos.as_slice(), a.gemma.unwrap().linear, a.vocab, a.heads), ([1, 106].as_slice(), 8.0, 262_208, 8));
        assert!(Cfg::from_json(r#"{"model_type":"gemma3_text","use_bidirectional_attention":true}"#).is_err());
    }
}
