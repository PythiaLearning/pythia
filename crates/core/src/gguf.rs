//! GGUF writer so a trained model runs in llama.cpp, Ollama and LM Studio.
use crate::{model::*, tokenizer::Tokenizer, util::f32_to_f16};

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
    let c = &m.cfg; let arch = match c.arch.as_str() { "qwen2" => "qwen2", "qwen3" => "qwen3", "gemma3_text" => "gemma3", _ => "llama" };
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
        ts.push((format!("{b}.ffn_gate.weight"), vec![ly.g.inp, ly.g.out], merged(&ly.g), f16));
        ts.push((format!("{b}.ffn_up.weight"), vec![ly.u.inp, ly.u.out], merged(&ly.u), f16));
        ts.push((format!("{b}.ffn_down.weight"), vec![ly.d.inp, ly.d.out], merged(&ly.d), f16));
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
