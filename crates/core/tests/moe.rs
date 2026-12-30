//! A small mixture of experts with weights anybody can work out again, and what Transformers 5.27 says of it.
use pythia_core::{config::Cfg, generate::*, model::*, safetensors::StFile};

fn cfg(extra: &str) -> Cfg { Cfg::from_json(&format!(r#"{{"model_type":"qwen3_moe","vocab_size":32,"hidden_size":16,"intermediate_size":24,"moe_intermediate_size":8,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"num_experts":6,"num_experts_per_tok":2,"norm_topk_prob":true,"rope_theta":1000000.0,"rms_norm_eps":1e-6{extra}}}"#)).unwrap() }
#[test]
fn the_same_numbers_as_transformers() {
    let mut m = Model::skeleton(cfg(""));
    for t in 0..m.p.len() { let one = m.shapes[t].len() == 1; for (j, x) in m.p[t].iter_mut().enumerate() { let v = (0.7 * (j * (1 + t % 5)) as f64 + t as f64).sin(); *x = if one { 1.0 + 0.1 * v } else { 0.4 * v } as f32 } }
    let ids = [3u32, 1, 4, 1, 5, 9, 2, 6]; let mut ws = Ws::new(); let want = [-0.874229f32, 1.223735, -1.371516, 1.29321, -1.001727, 0.545115, 0.001356, -0.547603];
    for read in [1, 5, 8] { let mut kv = KvCache::new(&m); let mut lg = vec![]; for c in ids.chunks(read) { lg = m.infer(c, &mut kv, &mut ws) } for (a, b) in lg.iter().zip(&want) { assert!((a - b).abs() < 3e-6, "{a} for {b}, {read} at once") } }
    let tgt = [1i32, 4, 1, 5, 9, 2, 6, 0]; let (l, n) = m.forward_backward(&ids, &tgt, 1, 8, &mut ws, None); assert!((l / n as f64 - 3.952946186).abs() < 1e-5, "{}", l / n as f64);
    // the configuration written back says the same
    let c = Cfg::from_json(&m.cfg.to_json()).unwrap(); assert_eq!(format!("{c:?}"), format!("{:?}", m.cfg)); assert!(m.can_learn().is_ok());
    let c = cfg(r#","decoder_sparse_step":2,"mlp_only_layers":[1]"#); assert!(c.experts(0).is_none() && c.experts(1).is_none()); assert!(Cfg::from_json(&c.to_json().replace("\"num_experts_per_tok\": 2", "\"num_experts_per_tok\": 9")).is_ok());
}

/// A GGUF file in Q4_K and Q6_K, made by hand from random blocks.
fn blocks(m: &Model) -> Vec<u8> {
    let mut r = pythia_core::util::Rng::new(9); let mut o = b"GGUF".to_vec(); let s = |o: &mut Vec<u8>, t: &str| { o.extend((t.len() as u64).to_le_bytes()); o.extend(t.as_bytes()) }; o.extend(3u32.to_le_bytes()); o.extend((m.p.len() as u64).to_le_bytes()); o.extend(2u64.to_le_bytes());
    s(&mut o, "general.architecture"); o.extend(8u32.to_le_bytes()); s(&mut o, if m.cfg.moe.is_some() { "qwen3moe" } else { "qwen3" }); s(&mut o, if m.cfg.moe.is_some() { "qwen3moe.attention.head_count" } else { "qwen3.attention.head_count" }); o.extend(4u32.to_le_bytes()); o.extend((m.cfg.heads as u32).to_le_bytes()); let mut data = vec![];
    for i in 0..m.p.len() {
        let (n, sh) = (&m.names[i], &m.shapes[i]); let part = |a: &str| a.replace("input_layernorm", "attn_norm").replace("post_attention_layernorm", "ffn_norm").replace("self_attn.q_norm", "attn_q_norm").replace("self_attn.k_norm", "attn_k_norm").replace("self_attn.o_proj", "attn_output").replace("self_attn.", "attn_").replace("mlp.experts.gate_proj", "ffn_gate_exps").replace("mlp.experts.up_proj", "ffn_up_exps").replace("mlp.experts.down_proj", "ffn_down_exps").replace("mlp.gate_proj", "ffn_gate").replace("mlp.up_proj", "ffn_up").replace("mlp.down_proj", "ffn_down").replace("mlp.gate", "ffn_gate_inp").replace("_proj", "");
        s(&mut o, &match n.strip_prefix("model.layers.") { Some(x) => format!("blk.{}", part(x)), None => n.replace("model.embed_tokens", "token_embd").replace("model.norm", "output_norm").replace("lm_head", "output") });
        o.extend((sh.len() as u32).to_le_bytes()); for d in sh.iter().rev() { o.extend((*d as u64).to_le_bytes()) } let small = sh.len() == 1 || n.ends_with("mlp.gate.weight"); let ty: u32 = if small { 0 } else if i % 3 == 0 { 14 } else { 12 }; o.extend(ty.to_le_bytes()); while data.len() % 32 != 0 { data.push(0) } o.extend((data.len() as u64).to_le_bytes());
        if small { for x in &m.p[i] { data.extend(x.to_le_bytes()) } } else { for _ in 0..m.numel(i) / 256 { let (size, at) = if ty == 14 { (210, 208) } else { (144, 0) }; let mut b: Vec<u8> = (0..size).map(|_| r.next() as u8).collect(); let half = |x: f32| pythia_core::util::f32_to_f16(x).to_le_bytes(); if ty == 14 { for s in &mut b[192..208] { *s &= 63 } b[at..].copy_from_slice(&half(0.00005)) } else { b[0..2].copy_from_slice(&half(0.0002)); b[2..4].copy_from_slice(&half(0.0015)) } data.extend(b) } }
    }
    while o.len() % 32 != 0 { o.push(0) } o.extend(data); o
}
/// Used where it lies in the file, the model says what its weights say in full, and the same thing to the last bit however the text is cut.
#[test]
fn in_place_like_in_full() {
    let c = cfg(r#","hidden_size":256,"moe_intermediate_size":256,"num_attention_heads":4,"head_dim":64,"vocab_size":64"#); let mut m = Model::random(c.clone(), 4); for t in 0..m.p.len() { if m.names[t].ends_with("mlp.gate.weight") { for x in &mut m.p[t] { *x *= 20.0 } } } let file = blocks(&m);
    let mut full = Model::load(c.clone(), &[StFile::parse(file.clone()).unwrap()]).unwrap(); let mut m = Model::load_lazy(c, vec![StFile::parse(file).unwrap()]).unwrap(); m.quicken().unwrap(); assert!(m.is_big());
    let ids: Vec<u32> = (0..40).map(|i| (i * i + 3) % 64).collect(); let mut ws = Ws::new(); let say = |m: &mut Model, read: usize, ws: &mut Ws| { let mut kv = KvCache::new(m); let mut lg = vec![]; for c in ids.chunks(read) { lg = m.infer(c, &mut kv, ws) } lg };
    let want = say(&mut full, 40, &mut ws); let got = say(&mut m, 40, &mut ws); let (e, s) = want.iter().zip(&got).fold((0f32, 0f32), |(e, s), (a, b)| (e + (a - b) * (a - b), s + a * a)); assert!((e / s).sqrt() < 0.1, "{}", (e / s).sqrt());
    for read in [1, 2, 7, 13] { assert_eq!(say(&mut m, read, &mut ws), got, "{read} at once") }
    // and it learns there as it does in full
    { let (mut a, mut b) = (full.clone(), m.clone()); let tgt: Vec<i32> = ids[1..].iter().map(|x| *x as i32).chain([-1]).collect(); let mut g = vec![]; for m in [&mut a, &mut b] { m.settle().unwrap(); m.add_lora(4, 8.0, &TARGETS, 3); for i in 0..m.p.len() { if m.names[i].contains("lora_B") { let mut r = pythia_core::util::Rng::new(i as u64); for x in &mut m.p[i] { *x = r.normal() as f32 * 0.02 } } }
        let mut o = Grads::new(m); let l = m.forward_backward(&ids, &tgt, 1, 40, &mut ws, Some(&mut o)); g.push((l.0, o)) } assert!(b.is_lazy() && !a.is_lazy()); assert!((g[0].0 / g[1].0 - 1.0).abs() < 0.02, "{} {}", g[0].0, g[1].0);
        let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64); for (x, y) in g[0].1.g.iter().zip(&g[1].1.g) { for (x, y) in x.iter().zip(y) { ab += (x * y) as f64; aa += (x * x) as f64; bb += (y * y) as f64 } } assert!(ab / (aa * bb).sqrt() > 0.98, "{}", ab / (aa * bb).sqrt()) }
    // guessing ahead from what was already said changes nothing, at any temperature
    let again: Vec<u32> = (0..60).map(|i| [5u32, 9, 14, 3, 7, 7, 30][i % 7]).collect(); for t in [0.0, 0.3, 1.0] { let s = Sampler { temperature: t, top_k: 5, ..Default::default() }; let mut kv = KvCache::new(&m); let mut lg = m.infer(&again, &mut kv, &mut ws); let mut rng = pythia_core::util::Rng::new(3); let mut hist = again.clone();
        for _ in 0..80 { let x = s.pick(&mut lg, &penalized(&hist, again.len(), &[]), &mut rng); hist.push(x); lg = m.infer(&[x], &mut kv, &mut ws) } let mut se = Session::new(&m); let (a, _) = generate_in(&mut m, &mut se, &again, 80, &s, 3, &[], |_| true); assert_eq!(a, hist[60..], "at {t}");
        // and what is kept in mind afterwards is right
        let mut on = hist.clone(); on.push(4); let (a, kept) = generate_in(&mut m, &mut se, &on, 9, &s, 5, &[], |_| true); assert!(kept >= 139); assert_eq!(a, generate(&mut m, &on, 9, &s, 5, &[], |_| true)) }
    // a plain model in the same formats, with an adapter on top
    let c = Cfg::from_json(r#"{"model_type":"qwen3","vocab_size":64,"hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"rope_theta":1000000.0}"#).unwrap(); let file = blocks(&Model::random(c.clone(), 5)); let mut full = Model::load(c.clone(), &[StFile::parse(file.clone()).unwrap()]).unwrap(); let mut p = Model::load_lazy(c, vec![StFile::parse(file).unwrap()]).unwrap(); p.quicken().unwrap(); assert!(p.is_big());
    for r in [0, 8, 5] { if r > 0 { for m in [&mut full, &mut p] { m.remove_lora(); m.add_lora(r, 16.0, &TARGETS, 3); for i in 0..m.p.len() { if m.names[i].contains("lora_B") { let mut r = pythia_core::util::Rng::new(i as u64); for x in &mut m.p[i] { *x = r.normal() as f32 * 0.02 } } } } }
        let want = say(&mut full, 40, &mut ws); let got = say(&mut p, 40, &mut ws); let (e, s) = want.iter().zip(&got).fold((0f32, 0f32), |(e, s), (a, b)| (e + (a - b) * (a - b), s + a * a)); assert!((e / s).sqrt() < 0.05, "adapter {r}: {}", (e / s).sqrt()); for read in [1, 7] { assert_eq!(say(&mut p, read, &mut ws), got, "adapter {r}, {read} at once") } }
    // a conversation that goes back in time and on again
    let s = Sampler { temperature: 0.0, repeat_penalty: 1.0, ..Default::default() }; let mut se = Session::new(&m); let (a, _) = generate_in(&mut m, &mut se, &ids, 12, &s, 0, &[], |_| true); let (b, kept) = generate_in(&mut m, &mut se, &ids[..30], 12, &s, 0, &[], |_| true); assert_eq!(kept, 29); assert_eq!(generate(&mut m, &ids[..30], 12, &s, 0, &[], |_| true), b); assert_eq!(generate(&mut m, &ids, 12, &s, 0, &[], |_| true), a);
}
