//! The last layers on a graphics card say what the processor says. Without a card there is nothing to test.
use pythia_core::{config::Cfg, model::*, safetensors::StFile};
use pythia_gpu::tail::{can, Card, Shelf};
use std::sync::Arc;

/// A GGUF file in Q4_K (12), Q5_K (13) and Q6_K (14), made by hand from random blocks.
fn blocks(m: &Model, kinds: &[u32]) -> Vec<u8> {
    let mut r = pythia_core::util::Rng::new(9); let mut o = b"GGUF".to_vec(); let s = |o: &mut Vec<u8>, t: &str| { o.extend((t.len() as u64).to_le_bytes()); o.extend(t.as_bytes()) }; o.extend(3u32.to_le_bytes()); o.extend((m.p.len() as u64).to_le_bytes()); o.extend(2u64.to_le_bytes());
    s(&mut o, "general.architecture"); o.extend(8u32.to_le_bytes()); s(&mut o, if m.cfg.moe.is_some() { "qwen3moe" } else { "qwen3" }); s(&mut o, if m.cfg.moe.is_some() { "qwen3moe.attention.head_count" } else { "qwen3.attention.head_count" }); o.extend(4u32.to_le_bytes()); o.extend((m.cfg.heads as u32).to_le_bytes()); let mut data = vec![];
    for i in 0..m.p.len() {
        let (n, sh) = (&m.names[i], &m.shapes[i]); let part = |a: &str| a.replace("input_layernorm", "attn_norm").replace("post_attention_layernorm", "ffn_norm").replace("self_attn.q_norm", "attn_q_norm").replace("self_attn.k_norm", "attn_k_norm").replace("self_attn.o_proj", "attn_output").replace("self_attn.", "attn_").replace("mlp.experts.gate_proj", "ffn_gate_exps").replace("mlp.experts.up_proj", "ffn_up_exps").replace("mlp.experts.down_proj", "ffn_down_exps").replace("mlp.gate_proj", "ffn_gate").replace("mlp.up_proj", "ffn_up").replace("mlp.down_proj", "ffn_down").replace("mlp.gate", "ffn_gate_inp").replace("_proj", "");
        s(&mut o, &match n.strip_prefix("model.layers.") { Some(x) => format!("blk.{}", part(x)), None => n.replace("model.embed_tokens", "token_embd").replace("model.norm", "output_norm").replace("lm_head", "output") });
        o.extend((sh.len() as u32).to_le_bytes()); for d in sh.iter().rev() { o.extend((*d as u64).to_le_bytes()) } let small = sh.len() == 1 || n.ends_with("mlp.gate.weight"); let ty: u32 = if small { 0 } else { kinds[i % kinds.len()] }; o.extend(ty.to_le_bytes()); while data.len() % 32 != 0 { data.push(0) } o.extend((data.len() as u64).to_le_bytes());
        if small { for x in &m.p[i] { data.extend(x.to_le_bytes()) } } else { for _ in 0..m.numel(i) / 256 { let (size, at) = match ty { 14 => (210, 208), 13 => (176, 0), _ => (144, 0) }; let mut b: Vec<u8> = (0..size).map(|_| r.next() as u8).collect(); let half = |x: f32| pythia_core::util::f32_to_f16(x).to_le_bytes(); if ty == 14 { for s in &mut b[192..208] { *s &= 63 } b[at..].copy_from_slice(&half(0.00005)) } else { b[0..2].copy_from_slice(&half(if ty == 13 { 0.0001 } else { 0.0002 })); b[2..4].copy_from_slice(&half(0.0015)) } data.extend(b) } }
    }
    while o.len() % 32 != 0 { o.push(0) } o.extend(data); o
}
fn text(n: usize, v: u32) -> Vec<u32> { (0..n as u32).map(|i| (i * i * 7 + 3 * i + 1) % v).collect() }
/// A model nobody trained. The choice of the experts is made sharper than chance would have it.
fn open(c: &Cfg, kinds: &[u32], seed: u64) -> (Vec<u8>, Model) {
    let mut m = Model::random(c.clone(), seed); for i in 0..m.p.len() { if m.names[i].ends_with("mlp.gate.weight") { for x in &mut m.p[i] { *x *= 20.0 } } }
    let file = blocks(&m, kinds); let mut m = Model::load_lazy(c.clone(), vec![StFile::parse(file.clone()).unwrap()]).unwrap(); m.quicken().unwrap(); assert!(m.is_big()); (file, m)
}
fn far(a: &[f32], b: &[f32]) -> f32 { let d: f32 = a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum(); let n: f32 = b.iter().map(|b| b * b).sum(); (d / n).sqrt() }

const DENSE: &str = r#"{"model_type":"qwen3","vocab_size":4096,"hidden_size":256,"intermediate_size":512,"num_hidden_layers":4,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":32,"rope_theta":10000.0,"tie_word_embeddings":true,"max_position_embeddings":8192}"#;
const EXPERTS: &str = r#"{"model_type":"qwen3_moe","vocab_size":4096,"hidden_size":256,"intermediate_size":512,"moe_intermediate_size":256,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"num_experts":12,"num_experts_per_tok":3,"norm_topk_prob":true,"rope_theta":1000000.0,"rms_norm_eps":1e-6,"tie_word_embeddings":false,"max_position_embeddings":8192}"#;

#[test]
fn a_shared_model_answers_the_same() {
    if pythia_gpu::probe().is_err() { eprintln!("no graphics card here"); return }
    for (name, c) in [("dense", DENSE), ("experts", EXPERTS)] { for kinds in [&[12u32][..], &[14, 12, 14, 14, 14], &[13], &[12, 14, 13, 12]] { let fmt = format!("{kinds:?}");
        let c = Cfg::from_json(c).unwrap(); let (file, mut here) = open(&c, kinds, 5); assert!(can(&here)); let ids = text(300, 4096);
        // the same weights in full: how far the bytes of the processor are from them is how far the card may be
        let mut full = Model::load(c.clone(), &[StFile::parse(file.clone()).unwrap()]).unwrap(); let truth = full.infer(&ids, &mut KvCache::new(&full), &mut Ws::new());
        let want = here.infer(&ids, &mut KvCache::new(&here), &mut Ws::new()); eprintln!("{name} {fmt}: processor {:.5} from the full weights", far(&want, &truth));
        for from in [0, 1, 3] {
            let mut m = Model::load_lazy(c.clone(), vec![StFile::parse(file.clone()).unwrap()]).unwrap(); let card = Card::from_layer(&mut m, from).unwrap(); assert_eq!(card.layers(), 4 - from); m.lend(Arc::new(Shelf(Arc::new(card)))).unwrap(); assert!(m.is_lent());
            let mut kv = KvCache::new(&m); let got = m.infer(&ids, &mut kv, &mut Ws::new()); let e = far(&got, &truth); eprintln!("  from layer {from}: {e:.5}"); assert!(e < if from == 0 { 0.002 } else { 1.5 * far(&want, &truth) + 0.002 }, "{name} {fmt} from {from}: {e}");
            // word by word, and several answers at once, and after going back
            let mut kv = KvCache::new(&m); let mut one = vec![]; for t in &ids[..40] { one = m.infer(&[*t], &mut kv, &mut Ws::new()) } let mut kv = KvCache::new(&m); let all = m.infer_last(&ids[..40], &mut kv, 40); assert!(far(&all[39 * 4096..], &one) < 0.02, "{}", far(&all[39 * 4096..], &one));
            kv.back(&m, 20); let again = m.infer_last(&ids[20..40], &mut kv, 3); assert!(far(&again, &all[37 * 4096..]) < 0.02);
        }
    } }
}

/// Through the same door as the app: conversations that grow, two at once, one that is edited, guesses read ahead, and back to the processor.
#[test]
fn conversations_on_a_shared_model() {
    if pythia_gpu::probe().is_err() { return } use pythia_core::generate::*; std::env::set_var("PYTHIA_CARD", "0.45");
    let c = Cfg::from_json(EXPERTS).unwrap(); let (file, mut here) = open(&c, &[12, 14, 13, 12], 5); let mut m = Model::load_lazy(c.clone(), vec![StFile::parse(file).unwrap()]).unwrap(); pythia_gpu::tail::ready(&mut m, true).unwrap(); assert!(m.is_lent(), "{:?}", m.at_hand()); eprintln!("{}", m.at_hand().unwrap());
    let s = Sampler { temperature: 0.0, repeat_penalty: 1.0, ..Default::default() }; let ids = text(2030, 97); // grows past its first room while it answers
    let mut a = Session::new(&m); let mut b = Session::new(&m); let (x, _) = generate_in(&mut m, &mut a, &ids, 40, &s, 0, &[], |_| true); let (y, _) = generate_in(&mut m, &mut b, &ids[..50], 12, &s, 0, &[], |_| true);
    let mut on = ids.clone(); on.extend(&x); on.extend([3, 4, 5]); let (z, kept) = generate_in(&mut m, &mut a, &on, 12, &s, 0, &[], |_| true); assert!(kept >= 2069, "{kept}"); assert_eq!(z, generate(&mut m, &on, 12, &s, 0, &[], |_| true)); assert_eq!(y, generate(&mut m, &ids[..50], 12, &s, 0, &[], |_| true));
    let (w, kept) = generate_in(&mut m, &mut a, &ids[..1000], 12, &s, 0, &[], |_| true); assert_eq!(kept, 999); assert_eq!(w, generate(&mut m, &ids[..1000], 12, &s, 0, &[], |_| true));
    pythia_gpu::tail::ready(&mut m, false).unwrap(); assert!(!m.is_lent() && m.is_big()); assert_eq!(generate(&mut m, &ids[..50], 9, &s, 0, &[], |_| true), generate(&mut here, &ids[..50], 9, &s, 0, &[], |_| true));
    // what is taught to it brings all the layers back
    let mut m2 = m; m2.unquicken(); pythia_gpu::tail::ready(&mut m2, true).unwrap(); assert!(m2.is_lent()); m2.settle().unwrap(); assert!(!m2.is_lent()); m2.add_lora(4, 8.0, &TARGETS, 0); assert!(m2.lend(Arc::new(Shelf(Arc::new(Card::from_layer(&mut here, 2).unwrap())))).is_err());
}
