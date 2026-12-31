//! A model on the graphics card, read whole or word by word, says what the processor says. Without a card there is nothing to test.
use pythia_core::{config::Cfg, model::*, util::Rng};
use pythia_gpu::{dequant, GpuModel, WFmt};

fn far(a: &[f32], b: &[f32]) -> f32 { let d: f32 = a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum(); let n: f32 = b.iter().map(|b| b * b).sum(); (d / n).sqrt() }
#[test]
fn whole_or_word_by_word() {
    // the software driver of Windows stops on the older kernels, those that read many tokens at once: seen on GitHub's machines, never on a card
    match pythia_gpu::probe() { Ok(i) if !(cfg!(windows) && i.kind == "software") => {} _ => { eprintln!("no graphics card here"); return } }
    // sizes that are no multiple of 32 as well: the small models of the course have some
    for (name, c) in [("llama", r#"{"model_type":"llama","vocab_size":130,"hidden_size":96,"intermediate_size":200,"num_hidden_layers":2,"num_attention_heads":6,"num_key_value_heads":2,"tie_word_embeddings":true}"#),
        ("qwen2", r#"{"model_type":"qwen2","vocab_size":130,"hidden_size":84,"intermediate_size":130,"num_hidden_layers":2,"num_attention_heads":6,"num_key_value_heads":1}"#),
        ("qwen3", r#"{"model_type":"qwen3","vocab_size":130,"hidden_size":128,"intermediate_size":160,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":48}"#),
        ("gemma3", r#"{"model_type":"gemma3_text","vocab_size":130,"hidden_size":64,"intermediate_size":96,"num_hidden_layers":3,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"sliding_window":8,"_sliding_window_pattern":2}"#)] {
        eprintln!("{name}"); for fmt in [WFmt::F32, WFmt::F16, WFmt::Q8, WFmt::Q4] { for r in [0, 4] {
            let mut m = Model::random(Cfg::from_json(c).unwrap(), 3); if r > 0 { m.add_lora(r, 8.0, &TARGETS, 1); for i in 0..m.p.len() { if m.names[i].contains("lora_B") { let mut r = Rng::new(i as u64); for x in &mut m.p[i] { *x = r.normal() as f32 * 0.05 } } } }
            for i in 0..m.p.len() { if m.shapes[i].len() == 2 && !m.train[i] { m.p[i] = dequant(&m.p[i], fmt) } }
            let ids: Vec<u32> = (0..30).map(|i| (i * i * 3 + 7) % 130).collect(); let want = m.infer(&ids, &mut KvCache::new(&m), &mut Ws::new()); eprintln!("  {fmt:?} {r}"); let mut g = GpuModel::new(&mut m, fmt).unwrap(); eprintln!("   made");
            let mut kv = g.new_kv(64); let whole = g.infer(&ids, &mut kv); eprintln!("   whole"); let mut kv = g.new_kv(64); let mut one = vec![]; for t in &ids { one = g.infer(&[*t], &mut kv) }
            let (a, b) = (far(&whole, &want), far(&one, &want)); assert!(a < 2e-3 && b < 2e-3, "{name} {fmt:?} adapter {r}: {a} {b}");
        } }
    }
}
