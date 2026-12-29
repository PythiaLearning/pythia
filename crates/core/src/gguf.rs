//! GGUF writer so a trained model runs in llama.cpp, Ollama and LM Studio.
use crate::{model::*, safetensors::{Bytes, StFile}, tokenizer::Tokenizer, util::{f16_to_f32, f32_to_f16}, Res};

/// How the matrices are stored in the file. Norms and biases are always F32.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Fmt { F32, F16, Q8, Q4 }
impl Fmt {
    pub fn parse(s: &str) -> Option<Fmt> { Some(match s { "f32" => Fmt::F32, "f16" => Fmt::F16, "q8" => Fmt::Q8, "q4" => Fmt::Q4, _ => return None }) }
    /// ggml's tensor type and file type numbers
    fn ggml(self) -> u32 { match self { Fmt::F32 => 0, Fmt::F16 => 1, Fmt::Q4 => 2, Fmt::Q8 => 8 } }
    fn file(self) -> u32 { match self { Fmt::F32 => 0, Fmt::F16 => 1, Fmt::Q4 => 2, Fmt::Q8 => 7 } }
    fn bytes(self, n: usize) -> usize { match self { Fmt::F32 => 4 * n, Fmt::F16 => 2 * n, Fmt::Q4 => n / 32 * 18, Fmt::Q8 => n / 32 * 34 } }
    /// Blocks of 32 weights with one f16 scale, byte for byte what llama.cpp's quantizer writes.
    fn put(self, w: &[f32], o: &mut Vec<u8>) {
        match self {
            Fmt::F32 => for x in w { o.extend_from_slice(&x.to_le_bytes()) },
            Fmt::F16 => for x in w { o.extend_from_slice(&f32_to_f16(*x).to_le_bytes()) },
            Fmt::Q8 => for b in w.chunks_exact(32) {
                let d = b.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0; let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                o.extend_from_slice(&f32_to_f16(d).to_le_bytes()); o.extend(b.iter().map(|x| (x * id).round() as i8 as u8));
            },
            Fmt::Q4 => for b in w.chunks_exact(32) {
                let m = b.iter().fold(0f32, |m, x| if x.abs() > m.abs() { *x } else { m }); let d = m / -8.0; let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                let q = |x: f32| ((x * id + 8.5) as i8).clamp(0, 15) as u8;
                o.extend_from_slice(&f32_to_f16(d).to_le_bytes()); o.extend((0..16).map(|i| q(b[i]) | q(b[i + 16]) << 4));
            },
        }
    }
}

enum V { U32(u32), F32(f32), Bool(bool), Str(String), Strs(Vec<String>), I32s(Vec<i32>), F32s(Vec<f32>), Bools(Vec<bool>) }

fn wstr(o: &mut Vec<u8>, s: &str) { o.extend_from_slice(&(s.len() as u64).to_le_bytes()); o.extend_from_slice(s.as_bytes()) }

/// Serialize the model (with LoRA merged, if any) to GGUF. `f16`: matrices in F16, norms in F32.
pub fn write(m: &Model, tok: &Tokenizer, name: &str, f16: bool) -> Vec<u8> { write_chat(m, tok, name, f16, None) }
pub fn write_chat(m: &Model, tok: &Tokenizer, name: &str, f16: bool, chat_template: Option<&str>) -> Vec<u8> { write_fmt(m, tok, name, if f16 { Fmt::F16 } else { Fmt::F32 }, chat_template) }

/// `write`, plus the model's Jinja chat template, which Ollama and LM Studio read to format conversations.
pub fn write_fmt(m: &Model, tok: &Tokenizer, name: &str, fmt: Fmt, chat_template: Option<&str>) -> Vec<u8> {
    // in a Q4 file the embeddings stay in Q8: they are read for every token and double as the output layer
    let (f16, emb) = (fmt, if fmt == Fmt::Q4 { Fmt::Q8 } else { fmt }); let plain = Fmt::F32;
    let c = &m.cfg; let arch = match c.arch.as_str() { "qwen2" => "qwen2", "qwen3" => "qwen3", "qwen3_moe" => "qwen3moe", "gemma3_text" => "gemma3", _ => "llama" };
    let mut kv: Vec<(String, V)> = vec![];
    let mut k = |a: &str, v: V| kv.push((a.to_string(), v));
    k("general.architecture", V::Str(arch.into())); k("general.name", V::Str(name.into()));
    k("general.file_type", V::U32(fmt.file()));
    k(&format!("{arch}.context_length"), V::U32(c.max_pos as u32)); k(&format!("{arch}.embedding_length"), V::U32(c.dim as u32));
    k(&format!("{arch}.block_count"), V::U32(c.layers as u32)); k(&format!("{arch}.feed_forward_length"), V::U32(c.ffn as u32));
    k(&format!("{arch}.attention.head_count"), V::U32(c.heads as u32)); k(&format!("{arch}.attention.head_count_kv"), V::U32(c.kv_heads as u32));
    k(&format!("{arch}.rope.freq_base"), V::F32(c.theta)); k(&format!("{arch}.attention.layer_norm_rms_epsilon"), V::F32(c.eps));
    k(&format!("{arch}.rope.dimension_count"), V::U32(c.head_dim as u32));
    if c.head_dim != c.dim / c.heads { k(&format!("{arch}.attention.key_length"), V::U32(c.head_dim as u32)); k(&format!("{arch}.attention.value_length"), V::U32(c.head_dim as u32)); }
    if let Some(m) = &c.moe { k("qwen3moe.expert_count", V::U32(m.experts as u32)); k("qwen3moe.expert_used_count", V::U32(m.used as u32)); k("qwen3moe.expert_feed_forward_length", V::U32(m.ffn as u32)) }
    if arch == "llama" { k("llama.vocab_size", V::U32(c.vocab as u32)); }
    if let Some(g) = &c.gemma {
        // llama.cpp takes one layer in six as seeing everything; other layouts are written out layer by layer
        k("gemma3.attention.sliding_window", V::U32(g.window as u32)); k("gemma3.rope.freq_base_swa", V::F32(g.local_theta));
        if g.full.iter().enumerate().any(|(i, f)| *f != ((i + 1) % 6 == 0)) { k("gemma3.attention.sliding_window_pattern", V::Bools(g.full.iter().map(|f| !f).collect())) }
        if g.linear != 1.0 { k("gemma3.rope.scaling.type", V::Str("linear".into())); k("gemma3.rope.scaling.factor", V::F32(g.linear)) }
    }
    let sp = tok.is_sentencepiece();
    k("tokenizer.ggml.model", V::Str(if sp { "llama" } else { "gpt2" }.into())); k("tokenizer.ggml.pre", V::Str(tok.pre_kind.clone()));
    let mut toks = vec![]; let mut types = vec![];
    for i in 0..c.vocab {
        let t = tok.inv.get(i).cloned().unwrap_or_default();
        if t.is_empty() { toks.push(format!("[PAD{i}]")); types.push(5); continue; }
        let ty = match tok.added_at(i as u32) { Some(a) if sp && a.0 == "<unk>" => 2, Some(a) if a.2 => 3, Some(_) => 4, None if sp && Tokenizer::sp_byte(&t).is_some() => 6, None => 1 };
        toks.push(t); types.push(ty);
    }
    k("tokenizer.ggml.tokens", V::Strs(toks)); k("tokenizer.ggml.token_type", V::I32s(types));
    if sp {
        let mut s = tok.sp_scores(); s.resize(c.vocab, 0.0); k("tokenizer.ggml.scores", V::F32s(s)); k("tokenizer.ggml.add_space_prefix", V::Bool(tok.leads_with_space()));
        if let Some(u) = tok.token_id("<unk>") { k("tokenizer.ggml.unknown_token_id", V::U32(u)) }
    } else { k("tokenizer.ggml.merges", V::Strs(tok.merge_list.iter().map(|(a, b)| format!("{a} {b}")).collect())) }
    if let Some(b) = c.bos.or(tok.bos) { k("tokenizer.ggml.bos_token_id", V::U32(b)); }
    if let Some(e) = c.eos.first() { k("tokenizer.ggml.eos_token_id", V::U32(*e)); }
    k("tokenizer.ggml.add_bos_token", V::Bool(tok.bos.is_some()));
    if let Some(t) = chat_template.filter(|t| !t.trim().is_empty()) { k("tokenizer.chat_template", V::Str(t.to_string())); }

    // tensors
    let mut ts: Vec<(String, Vec<usize>, Vec<f32>, Fmt)> = vec![];
    let merged = |l: &Lin| -> Vec<f32> {
        let mut w = m.weight(l.w).expect("reading model weights").into_owned();
        if let (Some(a), Some(b), true) = (l.la, l.lb, m.lora_on) { crate::gemm::gemm(l.out, l.inp, m.lora_r, &m.p[b], m.lora_r, 1, &m.p[a], l.inp, 1, &mut w, l.inp, true, m.lora_scale); }
        w
    };
    let perm = |w: Vec<f32>, nh: usize, inp: usize| -> Vec<f32> {
        if arch != "llama" { return w; }
        let hd = w.len() / inp / nh; let h2 = hd / 2; let mut o = vec![0f32; w.len()];
        for h in 0..nh { for i in 0..h2 { for j in 0..2 { let (dst, src) = (h * hd + i * 2 + j, h * hd + j * h2 + i); o[dst * inp..(dst + 1) * inp].copy_from_slice(&w[src * inp..(src + 1) * inp]) } } }
        o
    };
    let sh = |s: &Vec<usize>| s.iter().rev().cloned().collect::<Vec<usize>>();
    ts.push(("token_embd.weight".into(), sh(&m.shapes[m.embed]), m.weight(m.embed).expect("reading model weights").into_owned(), emb));
    if let Some(rs) = &c.rope_scaling {
        let hd = c.head_dim; let (lw, hw) = (rs.orig / rs.low, rs.orig / rs.high);
        let f: Vec<f32> = (0..hd / 2).map(|i| { let fr = 1.0 / c.theta.powf(2.0 * i as f32 / hd as f32); let wl = 2.0 * std::f32::consts::PI / fr;
            if wl < hw { 1.0 } else if wl > lw { rs.factor } else { let s = (rs.orig / wl - rs.low) / (rs.high - rs.low); 1.0 / ((1.0 - s) / rs.factor + s) } }).collect();
        ts.push(("rope_freqs.weight".into(), vec![hd / 2], f, plain));
    }
    for (i, ly) in m.layers.iter().enumerate() {
        let b = format!("blk.{i}");
        ts.push((format!("{b}.attn_norm.weight"), vec![c.dim], m.p[ly.n1].clone(), plain));
        ts.push((format!("{b}.attn_q.weight"), vec![ly.q.inp, ly.q.out], perm(merged(&ly.q), c.heads, ly.q.inp), f16));
        ts.push((format!("{b}.attn_k.weight"), vec![ly.k.inp, ly.k.out], perm(merged(&ly.k), c.kv_heads, ly.k.inp), f16));
        ts.push((format!("{b}.attn_v.weight"), vec![ly.v.inp, ly.v.out], merged(&ly.v), f16));
        for (nm, l) in [("attn_q", &ly.q), ("attn_k", &ly.k), ("attn_v", &ly.v), ("attn_output", &ly.o)] { if let Some(bi) = l.b { ts.push((format!("{b}.{nm}.bias"), vec![l.out], m.p[bi].clone(), plain)) } }
        ts.push((format!("{b}.attn_output.weight"), vec![ly.o.inp, ly.o.out], merged(&ly.o), f16));
        // llama.cpp works out Gemma's attention scale from the sizes; when the model has another one, the queries' norm carries the difference
        let theirs = if c.layers == 62 { (c.dim / c.heads) as f32 } else { c.head_dim as f32 }; let fix = if c.gemma.is_some() { c.attn_scale() * theirs.sqrt() } else { 1.0 };
        for (nm, w, f) in [("attn_q_norm", ly.qn, fix), ("attn_k_norm", ly.kn, 1.0)] { if let Some(w) = w { ts.push((format!("{b}.{nm}.weight"), vec![c.head_dim], m.p[w].iter().map(|x| x * f).collect(), plain)) } }
        for (nm, w) in [("post_attention_norm", ly.pa), ("post_ffw_norm", ly.pf)] { if let Some(w) = w { ts.push((format!("{b}.{nm}.weight"), vec![c.dim], m.p[w].clone(), plain)) } }
        ts.push((format!("{b}.ffn_norm.weight"), vec![c.dim], m.p[ly.n2].clone(), plain));
        if let Some(w) = ly.moe { ts.push((format!("{b}.ffn_gate_inp.weight"), sh(&m.shapes[w]), m.weight(w).expect("reading model weights").into_owned(), plain)) }
        for (n, l) in [("gate", &ly.g), ("up", &ly.u), ("down", &ly.d)] { ts.push(match c.experts(i) { Some(m) => (format!("{b}.ffn_{n}_exps.weight"), vec![l.inp, l.out, m.experts], merged(l), f16), None => (format!("{b}.ffn_{n}.weight"), vec![l.inp, l.out], merged(l), f16) }) }
    }
    ts.push(("output_norm.weight".into(), vec![c.dim], m.p[m.norm].clone(), plain));
    if let Some(h) = m.head { ts.push(("output.weight".into(), sh(&m.shapes[h]), m.weight(h).expect("reading model weights").into_owned(), emb)); }

    // rows must be whole blocks of 32: the odd matrix that is not goes in F16
    for t in &mut ts { if matches!(t.3, Fmt::Q4 | Fmt::Q8) && t.1[0] % 32 != 0 { t.3 = Fmt::F16 } }
    let mut o = b"GGUF".to_vec(); o.extend_from_slice(&3u32.to_le_bytes());
    o.extend_from_slice(&(ts.len() as u64).to_le_bytes()); o.extend_from_slice(&(kv.len() as u64).to_le_bytes());
    for (key, v) in &kv {
        wstr(&mut o, key);
        match v {
            V::U32(x) => { o.extend_from_slice(&4u32.to_le_bytes()); o.extend_from_slice(&x.to_le_bytes()) }
            V::F32(x) => { o.extend_from_slice(&6u32.to_le_bytes()); o.extend_from_slice(&x.to_le_bytes()) }
            V::Bool(x) => { o.extend_from_slice(&7u32.to_le_bytes()); o.push(*x as u8) }
            V::Str(s) => { o.extend_from_slice(&8u32.to_le_bytes()); wstr(&mut o, s) }
            V::Strs(a) => { o.extend_from_slice(&9u32.to_le_bytes()); o.extend_from_slice(&8u32.to_le_bytes()); o.extend_from_slice(&(a.len() as u64).to_le_bytes()); for s in a { wstr(&mut o, s) } }
            V::I32s(a) => { o.extend_from_slice(&9u32.to_le_bytes()); o.extend_from_slice(&5u32.to_le_bytes()); o.extend_from_slice(&(a.len() as u64).to_le_bytes()); for x in a { o.extend_from_slice(&x.to_le_bytes()) } }
            V::F32s(a) => { o.extend_from_slice(&9u32.to_le_bytes()); o.extend_from_slice(&6u32.to_le_bytes()); o.extend_from_slice(&(a.len() as u64).to_le_bytes()); for x in a { o.extend_from_slice(&x.to_le_bytes()) } }
            V::Bools(a) => { o.extend_from_slice(&9u32.to_le_bytes()); o.extend_from_slice(&7u32.to_le_bytes()); o.extend_from_slice(&(a.len() as u64).to_le_bytes()); for x in a { o.push(*x as u8) } }
        }
    }
    let al = 32usize; let mut off = 0usize; let mut offs = vec![];
    for (_, _, d, h) in &ts { offs.push(off); off += h.bytes(d.len()); off = (off + al - 1) / al * al; }
    for ((name, dims, _, h), of) in ts.iter().zip(&offs) {
        wstr(&mut o, name); o.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims { o.extend_from_slice(&(*d as u64).to_le_bytes()) }
        o.extend_from_slice(&h.ggml().to_le_bytes()); o.extend_from_slice(&(*of as u64).to_le_bytes());
    }
    while o.len() % al != 0 { o.push(0) }
    let base = o.len();
    for ((_, _, d, h), of) in ts.iter().zip(&offs) {
        while o.len() < base + of { o.push(0) }
        h.put(d, &mut o);
    }
    while o.len() % al != 0 { o.push(0) }
    o
}

// ---------- reading ----------
/// The weights of a GGUF file under the names Hugging Face gives them, so the rest of the engine reads them like
/// safetensors: a model in 4 bits is a third of the download. Llama-family files; the config and the tokenizer
/// still come from the model's own JSON files.
pub fn open(data: Bytes) -> Res<StFile> {
    struct R<'a> { b: &'a [u8], p: usize }
    impl R<'_> {
        fn take(&mut self, n: usize) -> Res<&[u8]> { let e = self.p.checked_add(n).filter(|e| *e <= self.b.len()).ok_or("GGUF: the file is cut short")?; let v = &self.b[self.p..e]; self.p = e; Ok(v) }
        fn u32(&mut self) -> Res<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
        fn u64(&mut self) -> Res<usize> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()) as usize) }
        fn str(&mut self) -> Res<String> { let n = self.u64()?; Ok(String::from_utf8_lossy(self.take(n)?).into_owned()) }
        /// A value of the header: numbers and text are kept, lists are passed over.
        fn val(&mut self, t: u32) -> Res<Option<String>> {
            Ok(match t {
                0 | 1 | 7 => Some(self.take(1)?[0].to_string()), 2 | 3 => Some(u16::from_le_bytes(self.take(2)?.try_into().unwrap()).to_string()), 4 | 5 => Some(self.u32()?.to_string()), 6 => Some(f32::from_bits(self.u32()?).to_string()),
                8 => Some(self.str()?), 10 | 11 => Some(self.u64()?.to_string()), 12 => { self.take(8)?; None }
                9 => { let (e, n) = (self.u32()?, self.u64()?); for _ in 0..n { self.val(e)?; } None } _ => return Err(format!("GGUF: unknown value type {t}")),
            })
        }
    }
    let mut r = R { b: &data, p: 4 }; let ver = r.u32()?; if !(2..=3).contains(&ver) { return Err(format!("GGUF version {ver} is not supported")) }
    let (nt, nk) = (r.u64()?, r.u64()?); let mut kv = std::collections::HashMap::new();
    for _ in 0..nk { let k = r.str()?; let t = r.u32()?; if let Some(v) = r.val(t)? { kv.insert(k, v); } }
    let arch = kv.get("general.architecture").cloned().unwrap_or_default(); let num = |k: &str| kv.get(&format!("{arch}.{k}")).and_then(|v| v.parse::<usize>().ok());
    let heads = num("attention.head_count").ok_or("GGUF: no head count")?; let kv_heads = num("attention.head_count_kv").unwrap_or(heads);
    let (mut tensors, mut meta) = (std::collections::HashMap::new(), std::collections::HashMap::new()); let mut list = vec![];
    for _ in 0..nt { let n = r.str()?; let d = r.u32()? as usize; if d > 4 { return Err(format!("{n}: {d} dimensions")) } let mut sh = vec![]; for _ in 0..d { sh.push(r.u64()?) } while sh.len() > 1 && sh.last() == Some(&1) { sh.pop(); } sh.reverse(); let ty = r.u32()?; list.push((n, sh, ty, r.u64()?)) }
    let al = kv.get("general.alignment").and_then(|a| a.parse().ok()).unwrap_or(32usize).max(1); let start = r.p.div_ceil(al) * al;
    for (n, sh, ty, off) in list {
        let count = sh.iter().try_fold(1usize, |a, b| a.checked_mul(*b)).ok_or("GGUF: a tensor is too large")?; let (dt, len) = match ty { 0 => ("F32", count * 4), 1 => ("F16", count * 2), 30 => ("BF16", count * 2), 12 | 13 | 14 if sh.last().map_or(true, |n| n % 256 != 0) => return Err(format!("{n}: rows of a length its format does not allow")), 12 => ("Q4_K", count / 256 * 144), 14 => ("Q6_K", count / 256 * 210), 13 => ("Q5_K", count / 256 * 176), 2 => ("Q4_0", count / 32 * 18), 3 => ("Q4_1", count / 32 * 20), 6 => ("Q5_0", count / 32 * 22), 7 => ("Q5_1", count / 32 * 24), 8 => ("Q8_0", count / 32 * 34), t => return Err(format!("{n}: this GGUF file uses a weight format (type {t}) that is not supported. F16, Q8_0, Q6_K, Q5_K, Q5_0, Q5_1, Q4_K, Q4_0 and Q4_1 are")) };
        let hf = match n.as_str() {
            "token_embd.weight" => "model.embed_tokens.weight".to_string(), "output_norm.weight" => "model.norm.weight".into(), "output.weight" => "lm_head.weight".into(), "rope_freqs.weight" => continue,
            _ => {
                let mut p = n.splitn(3, '.'); let (Some("blk"), Some(i), Some(rest)) = (p.next(), p.next(), p.next()) else { return Err(format!("GGUF: unknown tensor {n}")) }; let (part, end) = rest.rsplit_once('.').unwrap_or((rest, "weight"));
                let part = match part { "attn_norm" => "input_layernorm", "ffn_norm" => "post_attention_layernorm", "attn_q" => "self_attn.q_proj", "attn_k" => "self_attn.k_proj", "attn_v" => "self_attn.v_proj", "attn_output" => "self_attn.o_proj", "attn_q_norm" => "self_attn.q_norm", "attn_k_norm" => "self_attn.k_norm", "ffn_gate" => "mlp.gate_proj", "ffn_up" => "mlp.up_proj", "ffn_down" => "mlp.down_proj", "ffn_gate_inp" => "mlp.gate", "ffn_gate_exps" => "mlp.experts.gate_proj", "ffn_up_exps" => "mlp.experts.up_proj", "ffn_down_exps" => "mlp.experts.down_proj", "post_attention_norm" => "post_attention_layernorm", "attn_qkv" => "linear_attn.in_proj_qkv", "attn_gate" => "linear_attn.in_proj_z", "ssm_beta" => "linear_attn.in_proj_b", "ssm_alpha" => "linear_attn.in_proj_a", "ssm_out" => "linear_attn.out_proj", "ssm_conv1d" => "linear_attn.conv1d", "ssm_norm" => "linear_attn.norm", "ssm_dt" => "linear_attn.dt", "ssm_a" => "linear_attn.A", "attn_qkv_gate" | "ssm_beta_alpha" => part,
                    "ffn_gate_inp_shexp" => "mlp.shared_expert_gate", "ffn_gate_shexp" => "mlp.shared_expert.gate_proj", "ffn_up_shexp" => "mlp.shared_expert.up_proj", "ffn_down_shexp" => "mlp.shared_expert.down_proj", _ if arch == "qwen35moe" => continue, p => return Err(format!("GGUF: unknown tensor {p}")) };
                match part { "linear_attn.dt" => format!("model.layers.{i}.linear_attn.dt_bias"), "linear_attn.A" => format!("model.layers.{i}.linear_attn.A_log"), _ => format!("model.layers.{i}.{part}.{end}") }
            }
        };
        // llama.cpp stores the rows of these two in another order, for the way it turns the positions
        if arch == "llama" && hf.ends_with("q_proj.weight") { meta.insert(format!("heads:{hf}"), heads.to_string()); } if arch == "llama" && hf.ends_with("k_proj.weight") { meta.insert(format!("heads:{hf}"), kv_heads.to_string()); }
        // recent files keep two matrices of the linear attention as one, the rows of the second under those of the first
        if let Some((l, two)) = hf.strip_suffix(".weight").and_then(|h| h.rsplit_once('.')).filter(|x| matches!(x.1, "attn_qkv_gate" | "ssm_beta_alpha")) {
            let rows = sh[0]; let ((a, b), second) = if two == "ssm_beta_alpha" { (("in_proj_b", "in_proj_a"), rows / 2) } else { (("in_proj_qkv", "in_proj_z"), num("ssm.inner_size").ok_or("GGUF: no size for the linear attention")?) }; if second >= rows || len % rows != 0 { return Err(format!("{hf}: rows that do not fit")) } let cut = len / rows * (rows - second);
            tensors.insert(format!("{l}.linear_attn.{a}.weight"), (dt.to_string(), vec![rows - second, sh[1]], off, off + cut)); tensors.insert(format!("{l}.linear_attn.{b}.weight"), (dt.to_string(), vec![second, sh[1]], off + cut, off + len)); continue
        }
        tensors.insert(hf, (dt.to_string(), sh, off, off + len));
    }
    if !matches!(arch.as_str(), "llama" | "qwen2" | "qwen3" | "qwen3moe" | "qwen35moe") { return Err(format!("GGUF files of the {arch} family are not supported yet")) }
    meta.insert("gguf".into(), arch); Ok(StFile { data, start, tensors, meta, path: None })
}
/// Blocks of 32 weights back to f32, on every core. `None` for a format that is not one of these.
pub fn unpack(dt: &str, b: &[u8]) -> Option<Vec<f32>> {
    let (size, each) = match dt { "Q8_0" => (34, 32), "Q4_0" => (18, 32), "Q4_1" => (20, 32), "Q5_0" => (22, 32), "Q5_1" => (24, 32), "Q6_K" => (210, 256), "Q4_K" => (144, 256), "Q5_K" => (176, 256), _ => return None };
    let n = b.len() / size; let step = 1 << 12; let mut o = vec![0f32; n * each]; let p = crate::util::SPtr(o.as_mut_ptr());
    // SAFETY: each part has its own place
    crate::util::pfor(n.div_ceil(step), |k| if let Some(v) = part(dt, &b[k * step * size..((k + 1) * step).min(n) * size]) { unsafe { p.slice(k * step * each, v.len()) }.copy_from_slice(&v) }); Some(o)
}
fn part(dt: &str, b: &[u8]) -> Option<Vec<f32>> {
    let f = |c: &[u8]| f16_to_f32(u16::from_le_bytes([c[0], c[1]])); let mut o = Vec::with_capacity(b.len() * 2);
    let nib = |c: &[u8], i: usize| if i < 16 { c[i] & 15 } else { c[i - 16] >> 4 }; let hi = |c: &[u8], i: usize| (c[i / 8] >> (i % 8) & 1) << 4;
    match dt {
        "Q8_0" => for c in b.chunks_exact(34) { let d = f(c); o.extend(c[2..].iter().map(|x| *x as i8 as f32 * d)) },
        "Q4_0" => for c in b.chunks_exact(18) { let d = f(c); o.extend((0..32).map(|i| (nib(&c[2..], i) as f32 - 8.0) * d)) },
        "Q4_1" => for c in b.chunks_exact(20) { let (d, m) = (f(c), f(&c[2..])); o.extend((0..32).map(|i| nib(&c[4..], i) as f32 * d + m)) },
        "Q5_0" => for c in b.chunks_exact(22) { let d = f(c); o.extend((0..32).map(|i| ((nib(&c[6..], i) | hi(&c[2..6], i)) as f32 - 16.0) * d)) },
        "Q5_1" => for c in b.chunks_exact(24) { let (d, m) = (f(c), f(&c[2..])); o.extend((0..32).map(|i| (nib(&c[8..], i) | hi(&c[4..8], i)) as f32 * d + m)) },
        "Q4_K" | "Q5_K" => for c in b.chunks_exact(if dt == "Q4_K" { 144 } else { 176 }) {
            let (d, m) = (f(c), f(&c[2..])); let (sc, mn) = scales(&c[4..16]); let (h, l) = c[16..].split_at(c.len() - 144);
            for j in 0..4 { let l = &l[j * 32..j * 32 + 32]; let up = |i: usize, k: usize| if h.is_empty() { 0 } else { (h[i] >> (2 * j + k) & 1) << 4 };
                o.extend((0..32).map(|i| d * sc[2 * j] as f32 * (l[i] & 15 | up(i, 0)) as f32 - m * mn[2 * j] as f32)); o.extend((0..32).map(|i| d * sc[2 * j + 1] as f32 * (l[i] >> 4 | up(i, 1)) as f32 - m * mn[2 * j + 1] as f32)) }
        },
        // 256 weights: their low four bits, their high two, sixteen scales, one scale for all
        "Q6_K" => for c in b.chunks_exact(210) { let d = f(&c[208..]); for h in 0..2 { let (l, u, s) = (&c[h * 64..], &c[128 + h * 32..], &c[192 + h * 8..]); for p in 0..4 { for i in 0..32 { let x = l[i + (p % 2) * 32]; let q = (if p < 2 { x & 15 } else { x >> 4 }) | ((u[i] >> (2 * p)) & 3) << 4; o.push(d * s[p * 2 + i / 16] as i8 as f32 * (q as f32 - 32.0)) } } } },
        _ => return None,
    }
    Some(o)
}
/// The eight scales and the eight minimums of 256 weights in Q4_K and Q5_K, six bits each, packed in 12 bytes.
#[inline(always)]
pub(crate) fn scales(b: &[u8]) -> ([u8; 8], [u8; 8]) {
    let b: &[u8; 12] = b.try_into().unwrap(); let (mut s, mut m) = ([0; 8], [0; 8]);
    for j in 0..4 { s[j] = b[j] & 63; m[j] = b[j + 4] & 63; s[j + 4] = b[j + 8] & 15 | b[j] >> 6 << 4; m[j + 4] = b[j + 8] >> 4 | b[j + 4] >> 6 << 4 } (s, m)
}
/// llama.cpp has its own order for the rows of the query and key matrices, `hd` of them to a head: where row `r` is in its files.
pub fn row_in_file(r: usize, hd: usize) -> usize { let i = r % hd; r - i + if i < hd / 2 { 2 * i } else { 2 * (i - hd / 2) + 1 } }
/// The rows of such a matrix, back in their usual order.
pub fn unpermute(w: &[f32], heads: usize, inp: usize) -> Vec<f32> {
    let hd = w.len() / inp / heads; (0..w.len() / inp).flat_map(|r| { let a = row_in_file(r, hd); w[a * inp..(a + 1) * inp].iter().copied() }).collect()
}

#[cfg(test)]
mod tests {
    use super::*; use crate::config::Cfg;
    /// One block of Q6_K, against the values the gguf package of llama.cpp reads in it.
    #[test]
    fn q6_k_reads_like_llama_cpp() {
        let mut b: Vec<u8> = (0..210u32).map(|i| ((i * 37 + 11) % 256) as u8).collect(); b[208] = 0x00; b[209] = 0x38; let y = unpack("Q6_K", &b).unwrap(); assert_eq!(y.len(), 256);
        for (i, v) in [(0usize, -715.5f32), (1usize, 848.0f32), (17usize, 256.0f32), (32usize, 115.5f32), (63usize, -290.0f32), (64usize, -1520.0f32), (95usize, 1488.0f32), (127usize, 750.0f32), (128usize, -175.5f32), (200usize, 544.5f32), (255usize, -30.0f32)] { assert_eq!(y[i], v, "weight {i}") } assert_eq!(y.iter().sum::<f32>(), 2306.0);
    }
    /// What the exporter writes, the reader gives back: the same words, within the rounding of each format.
    #[test]
    fn a_written_file_reads_back() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../learn/base-3m"); let (m, tok) = crate::io::load_dir(&dir).unwrap(); let cfg = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let ids = tok.encode("The market opened lower on Monday as traders waited for news from the central bank, and oil prices fell.", false); let say = |m: &Model| m.likely(&ids, 1, ids.len(), 8, &mut Ws::new()); let want = say(&m);
        for (f, near) in [("f32", 1e-4), ("f16", 0.01), ("q8", 0.12), ("q4", 1.5)] {
            let n = Model::load(Cfg::from_json(&cfg).unwrap(), &[StFile::parse(write_fmt(&m, &tok, "t", Fmt::parse(f).unwrap(), None)).unwrap()]).unwrap(); let got = say(&n);
            let gap = want.iter().zip(&got).map(|(a, b)| (a[0].1.ln() - b.iter().find(|x| x.0 == a[0].0).map_or(-9.0, |x| x.1.ln())).abs()).sum::<f32>() / want.len() as f32; println!("{f}: {gap}"); assert!(gap < near, "{f}: {gap}");
        }
        assert!(open(Bytes::Owned(b"GGUF\x03\0\0\0\x09\0\0\0\0\0\0\0\x09".to_vec())).is_err());
    }
}
