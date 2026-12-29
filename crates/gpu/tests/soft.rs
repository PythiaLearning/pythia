//! The graphics card and the processor learn a course the same way. Without a card, or a driver that plays one, there is nothing to compare.
//! The driver that plays one on Windows (Microsoft Basic Render Driver) is left out: it crashes on any model, and Pythia never picks it.
use pythia_core::{config::Cfg, model::{Grads, Model, Ws, TARGETS}, train::{shares, AdamW}};
use pythia_gpu::{GpuModel, WFmt};

#[test]
fn whole_answers_give_the_same_gradients_on_the_card() {
    if !pythia_gpu::probe().is_ok_and(|i| !cfg!(windows) || i.kind != "software") { return println!("no card here") }
    let cfg = Cfg::from_json(r#"{"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":300,"max_position_embeddings":128}"#).unwrap(); let mut m = Model::random(cfg, 3); m.add_lora(4, 8.0, &TARGETS, 1);
    let mut ws = Ws::new(); let ids: Vec<u32> = (0..70).map(|i| i * 7 % 300).collect(); let y: Vec<i32> = (0..70).map(|i| if i % 3 == 0 { -1 } else { (i * 5 % 300) as i32 }).collect(); let was = m.after(&ids, 1, 70, &mut ws, |r| shares(r, 64));
    for i in 0..m.p.len() { if m.train[i] && m.names[i].contains("lora_B") { for (k, x) in m.p[i].iter_mut().enumerate() { *x = ((k * 37 % 11) as f32 - 5.0) * 0.02 } } } let mut card = GpuModel::new(&mut m, WFmt::F32).unwrap();
    // two texts of different lengths, one hard and one soft, added up as in a step
    let mut g = Grads::new(&m); m.forward_backward(&ids[..40], &y[..40], 1, 40, &mut ws, Some(&mut g)); ws.soft = Some((was.clone(), 3.0)); m.forward_backward(&ids, &y, 1, 70, &mut ws, Some(&mut g));
    card.zero(); card.forward_backward(&ids[..40], &y[..40], 1, 40, true); card.backward_soft(&ids, &y, &was, 3.0);
    let close = |a: &[f32], b: &[f32], what: &str| { let d = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt(); let n = a.iter().map(|x| x * x).sum::<f32>().sqrt(); assert!(d <= 2e-3 * n + 1e-6, "{what}: {d} of {n}") };
    for (n, _, v) in card.read_grads() { let i = m.names.iter().position(|x| *x == n).unwrap(); close(&g.g[i], &v, &n) }
    // and the step after it
    let mut opt = AdamW::new(&m, 0.0); opt.of = 2.0; opt.step(&mut m, &g, 1e-2); card.adam(1e-2, 2.0); let mut c = m.clone(); card.download_trainable(&mut c); for i in 0..m.p.len() { if m.train[i] { close(&m.p[i], &c.p[i], &m.names[i]) } }
}
