//! Learning on matrices kept in a few bits, and through experts: the same way down as with the weights in full.
use pythia_core::{config::Cfg, gguf, model::*, safetensors::StFile, tokenizer::Tokenizer, util::Rng};

fn moe(extra: &str) -> Cfg { Cfg::from_json(&format!(r#"{{"model_type":"qwen3_moe","vocab_size":64,"hidden_size":32,"intermediate_size":48,"moe_intermediate_size":24,"num_hidden_layers":3,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"num_experts":6,"num_experts_per_tok":2,"norm_topk_prob":true,"rope_theta":1000000.0,"rms_norm_eps":1e-6{extra}}}"#)).unwrap() }
fn stir(m: &mut Model, by: f32) { for i in 0..m.p.len() { if m.names[i].contains("lora_B") { let mut r = Rng::new(i as u64); for x in &mut m.p[i] { *x = r.normal() as f32 * by } } } }
fn text(n: usize, v: u32) -> (Vec<u32>, Vec<i32>) { let x: Vec<u32> = (0..n as u32).map(|i| (i * i * 7 + 3 * i + 1) % v).collect(); let y = (0..n).map(|i| if i % 3 == 0 { -1 } else { ((i * 5 + 2) as u32 % v) as i32 }).collect(); (x, y) }

/// The gradient through the experts and their shares says how the loss moves: a small step along it changes the loss by what it foretells.
#[test]
fn the_way_back_through_experts() {
    for seed in 1..4 { let mut m = Model::random(moe(""), seed); for i in 0..m.p.len() { let k = if m.names[i].ends_with("mlp.gate.weight") { 30.0 } else if m.shapes[i].len() == 2 { 12.0 } else { 1.0 }; for x in &mut m.p[i] { *x *= k } }
        m.add_lora(4, 8.0, &TARGETS, 2); assert_eq!(m.lora_targets, ["q_proj", "k_proj", "v_proj", "o_proj"]); stir(&mut m, 0.05); let (x, y) = text(24, 64); let mut ws = Ws::new(); let mut g = Grads::new(&m); m.forward_backward(&x, &y, 2, 12, &mut ws, Some(&mut g));
        let mut r = Rng::new(seed + 9); let dir: Vec<Vec<f32>> = g.g.iter().map(|g| g.iter().map(|_| r.normal() as f32).collect()).collect(); let want: f64 = g.g.iter().zip(&dir).flat_map(|(a, b)| a.iter().zip(b)).map(|(a, b)| (a * b) as f64).sum();
        let mut at = |h: f32| { let mut n = m.clone(); for (p, d) in n.p.iter_mut().zip(&dir) { if !d.is_empty() { for (p, d) in p.iter_mut().zip(d) { *p += h * d } } } let (s, c) = n.forward_backward(&x, &y, 2, 12, &mut ws, None); s / c as f64 };
        let h = 3e-4; let got = (at(h) - at(-h)) / (2.0 * h as f64); assert!((got - want).abs() < 0.02 * want.abs().max(0.02), "{got} for {want}") }
}
fn alike(a: &Grads, b: &Grads) -> f64 { let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64); for (a, b) in a.g.iter().zip(&b.g) { for (a, b) in a.iter().zip(b) { ab += (a * b) as f64; aa += (a * a) as f64; bb += (b * b) as f64 } } assert!(aa > 0.0); ab / (aa * bb).sqrt() }

/// The gradient from weights in 4 or 6 bits, where they are, is the one from the same weights in full; and learning only the last layers, from what the first ones gave once, is the same as well.
#[test]
fn a_few_bits_teach_like_the_full_weights() {
    std::env::set_var("PYTHIA_LEAN", "1"); let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../learn/base-3m"); let tok = Tokenizer::from_json(&std::fs::read_to_string(dir.join("tokenizer.json")).unwrap()).unwrap();
    let c = Cfg::from_json(r#"{"model_type":"llama","vocab_size":56000,"hidden_size":352,"intermediate_size":1024,"num_hidden_layers":3,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":64,"rope_theta":10000.0,"tie_word_embeddings":true}"#).unwrap(); let (x, y) = text(60, 56000);
    let m = Model::random(c.clone(), 6); let file = gguf::write_fmt(&m, &tok, "t", gguf::Fmt::parse("q4").unwrap(), None); let mut full = Model::load(c.clone(), &[StFile::parse(file.clone()).unwrap()]).unwrap(); let mut p = Model::load_lazy(c, vec![StFile::parse(file).unwrap()]).unwrap(); p.quicken().unwrap(); p.settle().unwrap(); assert!(p.is_big() && p.is_lazy());
    for m in [&mut full, &mut p] { m.add_lora(8, 16.0, &TARGETS, 3); stir(m, 0.02) } let mut ws = Ws::new(); let (mut a, mut b) = (Grads::new(&full), Grads::new(&p)); let l1 = full.forward_backward(&x, &y, 2, 30, &mut ws, Some(&mut a)); let l2 = p.forward_backward(&x, &y, 2, 30, &mut ws, Some(&mut b));
    assert!((l1.0 / l2.0 - 1.0).abs() < 0.002, "{l1:?} {l2:?}"); assert!(alike(&a, &b) > 0.999, "{}", alike(&a, &b));
    // nothing kept from one pass to the next, for a computer with little memory
    ws.cache_budget = 0; let mut c = Grads::new(&p); p.forward_backward(&x, &y, 2, 30, &mut ws, Some(&mut c)); assert!(alike(&b, &c) > 0.999999);
    for m in [&mut full, &mut p] { m.learn_from(1); let (mut whole, mut part) = (Grads::new(m), Grads::new(m)); m.forward_backward(&x, &y, 2, 30, &mut ws, Some(&mut whole)); let h = m.lower(&x, 2, 30, 1, &mut ws); m.upper(&h, 1, &y, 2, 30, &mut ws, Some(&mut part)); assert!(alike(&whole, &part) > 0.999999); assert!(part.g.iter().filter(|g| !g.is_empty()).count() == 28);
        let all = m.likely(&x, 2, 30, 5, &mut ws); assert_eq!(all, m.likely_from(&h, 1, 2, 30, 5, &mut ws)); m.learn_from(0); assert_eq!(Grads::new(m).g.iter().filter(|g| !g.is_empty()).count(), 42) }
}
