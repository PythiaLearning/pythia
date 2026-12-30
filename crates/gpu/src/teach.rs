//! Teaching a handful of corrected answers, on the CPU or the GPU: the loop the desktop app and the
//! terminal share. What is learned and what is kept is decided by `pythia_core::lesson`.
use crate::GpuModel;
use pythia_core::{lesson::Lessons, model::{Grads, Model, Ws}, train::{AdamW, Rehearsal}};
use std::time::Instant;

pub enum Now { /** share of the everyday conversations read */ Read(f32), /** loss on the answer it knows least */ Worst { step: usize, loss: f32 }, Step { step: usize, loss: f32, lr: f32 } }
pub struct Taught { pub steps: usize, pub first: f32, pub last: f32, pub stopped: bool, pub secs: f64 }

/// `m` must already carry a LoRA adapter, and `gm`, when given, must hold the same weights. `on` hears about
/// every step and returns false to stop there. The result is in `m` at the end, and in `gm`.
pub fn teach(m: &mut Model, gm: &mut Option<GpuModel>, ls: &mut Lessons, lr: f32, watch: bool, mut on: impl FnMut(Now, &Model) -> bool) -> Taught {
    if gm.is_none() && m.is_big() { return lean(m, ls, lr, on) }
    let t0 = Instant::now(); let mut ws = Ws::new(); let (day, t) = (ls.everyday.ids().to_vec(), ls.everyday.t); let mut was = vec![]; let mut go = on(Now::Read(0.0), m);
    for ids in day.chunks(4 * t) {
        if !go { break }
        let b = ids.len() / t; was.extend(match gm.as_mut() { Some(g) => g.likely(ids, b, t, Rehearsal::CHOICES), None => m.likely(ids, b, t, Rehearsal::CHOICES, &mut ws) });
        go = on(Now::Read(was.len() as f32 / day.len() as f32), m);
    }
    if was.len() < day.len() { return Taught { steps: 0, first: 0.0, last: 0.0, stopped: true, secs: t0.elapsed().as_secs_f64() } }
    ls.everyday.remember(was);
    let measure = |ls: &mut Lessons, m: &Model, gm: &mut Option<GpuModel>, ws: &mut Ws| ls.measure(|x, y, w| match gm.as_mut() { Some(g) => g.forward_backward(x, y, 1, w, false), None => m.forward_backward(x, y, 1, w, ws, None) });
    let first = measure(ls, m, gm, &mut ws); let (mut step, max) = (0, ls.steps()); go = on(Now::Worst { step: 0, loss: first }, m) && go;
    let mut g = if gm.is_none() { Some((Grads::new(m), AdamW::new(m, 0.0))) } else { None };
    while go && step < max && !ls.known() {
        let (x, y) = ls.batch(); let (r, w, b) = (ls.lr(step, lr), ls.w, ls.keep + 1);
        let loss = match (gm.as_mut(), g.as_mut()) {
            (Some(gg), _) => gg.step(&x, &y, b, w, r).0,
            (None, Some((g, opt))) => { g.zero(); let (s, c) = m.forward_backward(&x, &y, b, w, &mut ws, Some(g)); opt.step(m, g, r); (s / c.max(1) as f64) as f32 }
            _ => unreachable!(),
        };
        step += 1; if let (true, Some(gg)) = (watch, gm.as_ref()) { gg.download_trainable(m) }
        go = on(Now::Step { step, loss, lr: r }, m);
        if step >= 6 && step % 2 == 0 || step == max || !go { let v = measure(ls, m, gm, &mut ws); go = on(Now::Worst { step, loss: v }, m) && go; }
    }
    if let Some(gg) = gm.as_ref() { gg.download_trainable(m) }
    Taught { steps: step, first, last: ls.worst(), stopped: !go && !ls.known(), secs: t0.elapsed().as_secs_f64() }
}

/// How many of the last layers learn when the weights stay in a few bits. What the layers under them say of each text is worked out once, and every step starts from there.
/// The more of them learn, the better the model answers a question put in other words. A small one has no time to lose; under the last half of a mixture of experts,
/// every step would wait for the disk.
pub fn learning(m: &Model) -> usize { let n = m.cfg.layers; let some = if m.cfg.moe.is_some() { n / 2 } else if m.n_params() < 3_000_000_000 { n } else { n * 3 / 4 }; std::env::var("PYTHIA_LAST").ok().and_then(|v| v.parse().ok()).unwrap_or(some).clamp(1, n) }
/// The same as `teach` on the matrices the model answers with, for one larger than the memory its weights in full would take.
fn lean(m: &mut Model, ls: &mut Lessons, lr: f32, mut on: impl FnMut(Now, &Model) -> bool) -> Taught {
    let t0 = Instant::now(); let from = m.cfg.layers - learning(m); let d = m.cfg.dim; m.learn_from(from); let mut ws = Ws::new(); if let Some((_, free)) = pythia_core::shelf::memory() { ws.cache_budget = ws.cache_budget.min(free / 4) }
    let (day, t) = (ls.everyday.ids().to_vec(), ls.everyday.t); let (n, w) = (ls.n, ls.w); let words = (day.len() + n * w) as f32; let (mut was, mut hd, mut hl) = (vec![], vec![], vec![]); let mut go = on(Now::Read(0.0), m); let gave = m.make_room(3 << 30); let end = |m: &mut Model, r: Taught| { m.learn_from(0); if gave { m.unquicken(); m.quicken().ok(); } r };
    for ids in day.chunks(4 * t) { if !go { break } let b = ids.len() / t; let h = m.lower(ids, b, t, from, &mut ws); was.extend(m.likely_from(&h, from, b, t, Rehearsal::CHOICES, &mut ws)); hd.extend(h); go = on(Now::Read(was.len() as f32 / words), m) }
    for k in 0..n { if !go { break } hl.extend(m.lower(&ls.texts()[k * w..(k + 1) * w], 1, w, from, &mut ws)); go = on(Now::Read((day.len() + (k + 1) * w) as f32 / words), m) }
    if was.len() < day.len() || hl.len() < n * w * d { return end(m, Taught { steps: 0, first: 0.0, last: 0.0, stopped: true, secs: t0.elapsed().as_secs_f64() }) }
    ls.everyday.remember(was); let measure = |ls: &mut Lessons, m: &Model, ws: &mut Ws| { let mut k = 0; ls.measure(|_, y, w| { let h = &hl[k * w * d..(k + 1) * w * d]; k += 1; m.upper(h, from, y, 1, w, ws, None) }) };
    let first = measure(ls, m, &mut ws); let (mut step, max) = (0, ls.steps()); go = on(Now::Worst { step: 0, loss: first }, m) && go; let (mut g, mut opt) = (Grads::new(m), AdamW::new(m, 0.0)); let mut h = vec![0f32; (ls.keep + 1) * w * d];
    while go && step < max && !ls.known() {
        let (_, y) = ls.batch(); let r = ls.lr(step, lr); let (k, days) = ls.picked.clone(); let b = ls.keep + 1;
        // an everyday conversation is shorter than the text it stands in: nobody asks about what comes after it
        h.fill(0.0); h[..w * d].copy_from_slice(&hl[k * w * d..(k + 1) * w * d]); for (i, r) in days.iter().enumerate() { h[(i + 1) * w * d..][..t * d].copy_from_slice(&hd[r * t * d..(r + 1) * t * d]) }
        g.zero(); let (s, c) = m.upper(&h, from, &y, b, w, &mut ws, Some(&mut g)); opt.step(m, &g, r); step += 1; go = on(Now::Step { step, loss: (s / c.max(1) as f64) as f32, lr: r }, m);
        if step >= 6 && step % 2 == 0 || step == max || !go { let v = measure(ls, m, &mut ws); go = on(Now::Worst { step, loss: v }, m) && go }
    }
    let r = Taught { steps: step, first, last: ls.worst(), stopped: !go && !ls.known(), secs: t0.elapsed().as_secs_f64() }; drop((ws, g, opt, h, hd, hl)); end(m, r)
}

/// How far the adapter moved each matrix (one value per layer and matrix, layer by layer), for a picture of the training.
pub fn moved(m: &Model) -> Vec<f32> {
    m.lins().iter().map(|(_, _, l)| match (l.la, l.lb) { (Some(a), Some(b)) => { let n = |v: &[f32]| (v.iter().map(|x| (x * x) as f64).sum::<f64>() / v.len().max(1) as f64).sqrt(); (n(&m.p[a]) * n(&m.p[b])) as f32 } _ => 0.0 }).collect()
}
