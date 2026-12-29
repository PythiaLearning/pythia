//! A plain model on the way of the large ones: what the app opens from a file in Q4_0, or from weights in full, taught or not.
use pythia_core::{config::Cfg, generate::*, gguf, model::*, safetensors::StFile, tokenizer::Tokenizer};

#[test]
fn small_models_answer_the_same_way() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../learn/base-3m"); let tok = Tokenizer::from_json(&std::fs::read_to_string(dir.join("tokenizer.json")).unwrap()).unwrap();
    // heads that llama.cpp writes in its own order, rows that end inside a block, more than twenty million weights: below that a model stays in full
    let c = Cfg::from_json(r#"{"model_type":"llama","vocab_size":56000,"hidden_size":352,"intermediate_size":1024,"num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":64,"rope_theta":10000.0,"tie_word_embeddings":true}"#).unwrap(); let m = Model::random(c.clone(), 6);
    let ids: Vec<u32> = (0..40).map(|i| (i * i * 37 + 3) % 56000).collect(); let mut ws = Ws::new(); let say = |m: &mut Model, read: usize, ws: &mut Ws| { let mut kv = KvCache::new(m); let mut lg = vec![]; for c in ids.chunks(read) { lg = m.infer(c, &mut kv, ws) } lg };
    // from a file in 4 bits the weights are the same on both sides, those in full are rounded to 6 bits: random weights then show 5%
    for (f, most) in [("q4", 0.03), ("f16", 0.07)] {
        let file = gguf::write_fmt(&m, &tok, "t", gguf::Fmt::parse(f).unwrap(), None); let mut full = Model::load(c.clone(), &[StFile::parse(file.clone()).unwrap()]).unwrap(); let mut p = Model::load_lazy(c.clone(), vec![StFile::parse(file).unwrap()]).unwrap(); p.quicken().unwrap(); assert!(p.is_big() && p.is_lazy());
        let near = |a: &[f32], b: &[f32]| { let (e, s) = a.iter().zip(b).fold((0f32, 0f32), |(e, s), (a, b)| (e + (a - b) * (a - b), s + a * a)); (e / s).sqrt() };
        let bare = say(&mut p, 40, &mut ws); assert!(near(&say(&mut full, 40, &mut ws), &bare) < most, "{f}: {}", near(&say(&mut full, 40, &mut ws), &bare)); for read in [1, 7] { assert_eq!(say(&mut p, read, &mut ws), bare, "{f}, {read} at once") }
        for m in [&mut full, &mut p] { m.add_lora(8, 16.0, &TARGETS, 3); for i in 0..m.p.len() { if m.names[i].contains("lora_B") { let mut r = pythia_core::util::Rng::new(i as u64); for x in &mut m.p[i] { *x = r.normal() as f32 * 0.02 } } } }
        // taught, then the same model as it was before, then taught again
        let taught = say(&mut p, 40, &mut ws); assert!(near(&say(&mut full, 40, &mut ws), &taught) < most, "{f}: {}", near(&say(&mut full, 40, &mut ws), &taught)); assert!(near(&bare, &taught) > 0.1); assert_eq!(say(&mut p, 9, &mut ws), taught); p.lora_on = false; assert_eq!(say(&mut p, 40, &mut ws), bare); p.lora_on = true; p.materialize().unwrap(); p.quicken().unwrap(); assert_eq!(say(&mut p, 40, &mut ws), taught);
        let s = Sampler { temperature: 0.0, repeat_penalty: 1.0, ..Default::default() }; let long: Vec<u32> = ids.iter().cycle().take(90).copied().collect(); let mut kv = KvCache::new(&p); let mut lg = p.infer(&long, &mut kv, &mut ws); let mut want = vec![]; for _ in 0..30 { let x = argmax(&lg) as u32; want.push(x); lg = p.infer(&[x], &mut kv, &mut ws) } assert_eq!(generate(&mut p, &long, 30, &s, 0, &[], |_| true), want);
        // an adapter that becomes part of the weights: the files no longer say what they are
        p.merge_lora(); p.unquicken(); p.quicken().unwrap(); assert!(near(&say(&mut full, 40, &mut ws), &say(&mut p, 40, &mut ws)) < most);
    }
}
