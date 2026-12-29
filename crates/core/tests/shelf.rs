//! A model larger than the memory it is given says the same thing, to the last bit, as with room for all of it. (Alone in its file: it changes the environment.)
use pythia_core::{config::Cfg, generate::*, io, model::*, safetensors::StFile, util::Rng};
/// Random weights in Q4_K, written as llama.cpp lays them out: a stack of 64 experts in each of 3 layers.
fn file(c: &Cfg) -> Vec<u8> {
    let m = Model::random(c.clone(), 3); let mut r = Rng::new(8); let mut o = b"GGUF".to_vec(); let mut data: Vec<u8> = vec![]; let s = |o: &mut Vec<u8>, t: &str| { o.extend((t.len() as u64).to_le_bytes()); o.extend(t.as_bytes()) };
    o.extend(3u32.to_le_bytes()); o.extend((m.p.len() as u64).to_le_bytes()); o.extend(2u64.to_le_bytes()); s(&mut o, "general.architecture"); o.extend(8u32.to_le_bytes()); s(&mut o, "qwen3moe"); s(&mut o, "qwen3moe.attention.head_count"); o.extend(4u32.to_le_bytes()); o.extend((c.heads as u32).to_le_bytes());
    let names = [("model.embed_tokens", "token_embd"), ("model.norm", "output_norm"), ("lm_head", "output"), ("model.layers.", "blk."), ("input_layernorm", "attn_norm"), ("post_attention_layernorm", "ffn_norm"), ("self_attn.o_proj", "attn_output"), ("self_attn.", "attn_"), ("mlp.experts.gate_proj", "ffn_gate_exps"), ("mlp.experts.up_proj", "ffn_up_exps"), ("mlp.experts.down_proj", "ffn_down_exps"), ("mlp.gate", "ffn_gate_inp"), ("_proj", "")];
    for i in 0..m.p.len() { let sh = &m.shapes[i]; s(&mut o, &names.iter().fold(m.names[i].clone(), |n, (a, b)| n.replace(a, b))); o.extend((sh.len() as u32).to_le_bytes()); for d in sh.iter().rev() { o.extend((*d as u64).to_le_bytes()) }
        let full = sh.len() == 1 || m.names[i].ends_with("mlp.gate.weight"); o.extend(if full { 0u32 } else { 12 }.to_le_bytes()); while data.len() % 32 != 0 { data.push(0) } o.extend((data.len() as u64).to_le_bytes());
        if full { for x in &m.p[i] { data.extend((x * if sh.len() == 2 { 20.0 } else { 1.0 }).to_le_bytes()) } } else { for _ in 0..m.numel(i) / 256 { let mut b: Vec<u8> = (0..144).map(|_| r.next() as u8).collect(); b[0..2].copy_from_slice(&pythia_core::util::f32_to_f16(0.0002).to_le_bytes()); b[2..4].copy_from_slice(&pythia_core::util::f32_to_f16(0.0015).to_le_bytes()); data.extend(b) } } }
    while o.len() % 32 != 0 { o.push(0) } o.extend(data); o
}
#[test]
fn the_same_bits_from_the_disk() {
    let j = r#"{"model_type":"qwen3_moe","vocab_size":64,"hidden_size":256,"intermediate_size":512,"moe_intermediate_size":256,"num_hidden_layers":3,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"num_experts":64,"num_experts_per_tok":4,"norm_topk_prob":true,"rope_theta":1000000.0}"#; let c = Cfg::from_json(j).unwrap();
    let path = std::env::temp_dir().join(format!("pythia-shelf-{}.gguf", std::process::id())); let b = file(&c); let size = b.len(); std::fs::write(&path, b).unwrap(); let ids: Vec<u32> = (0..90).map(|i| (i * i + 3) % 64).collect(); let s = Sampler { temperature: 0.0, repeat_penalty: 1.0, ..Default::default() };
    let open = |gb: f64| { std::env::set_var("PYTHIA_MEMORY", format!("{gb}")); let mut m = Model::load_lazy(c.clone(), vec![StFile::open(&path).unwrap()]).unwrap(); m.quicken().map(|_| m) };
    let mut all = open(9.0).unwrap(); assert!(all.is_big() && all.shelf().is_none()); let want = generate(&mut all, &ids, 40, &s, 0, &[], |_| true);
    // each expert takes 110 KB in the file and a little more on the shelf; what comes before them is counted in `big.rs`
    let base = 0.687; for part in [0.3, 0.6] { let mut m = open(base + size as f64 / 1e9 * part * 1.2).unwrap(); let (at, of, _, _) = m.shelf().expect("a shelf"); assert!(at < of && at > 24, "{at} of {of}"); println!("{at} of {of}, {}", m.at_hand().unwrap());
        for _ in 0..2 { assert_eq!(generate(&mut m, &ids, 40, &s, 0, &[], |_| true), want) } let mut ws = Ws::new(); let (mut a, mut b) = (KvCache::new(&m), KvCache::new(&all)); for k in ids.chunks(17) { assert_eq!(m.infer(k, &mut a, &mut ws), all.infer(k, &mut b, &mut ws)) } let (_, _, hits, reads) = m.shelf().unwrap(); assert!(hits > 0 && reads > 0) }
    // and a computer that is too small says so
    let e = open(0.69).err().expect("too small"); assert!(e.contains("not enough free memory"), "{e}"); assert!(io::room_for("Qwen/Qwen3-30B-A3B-Instruct-2507").unwrap_err().contains("too large for this computer")); assert!(io::room_for("Qwen/Qwen3-0.6B").is_ok());
    std::fs::remove_file(&path).ok();
}
