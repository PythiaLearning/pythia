//! Teaching a handful of corrected answers, on the CPU or the GPU: the loop the desktop app and the
//! terminal share. What is learned and what is kept is decided by `pythia_core::lesson`.
use crate::GpuModel;
use pythia_core::{lesson::{Course, Lessons, Row}, model::{Grads, Model, Text, Ws}, train::{shares, AdamW, Rehearsal}};
use std::time::Instant;

pub enum Now { /** share of the everyday conversations read */ Read(f32), /** loss on the answer it knows least */ Worst { step: usize, loss: f32 }, Step { step: usize, loss: f32, lr: f32 } }
pub struct Taught { pub steps: usize, pub first: f32, pub last: f32, pub stopped: bool, pub secs: f64 }

/// `m` must already carry a LoRA adapter, and `gm`, when given, must hold the same weights. `on` hears about
/// every step and returns false to stop there. The result is in `m` at the end, and in `gm`.
pub fn teach(m: &mut Model, gm: &mut Option<GpuModel>, ls: &mut Lessons, lr: f32, watch: bool, mut on: impl FnMut(Now, &Model) -> bool) -> Taught {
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

/// How fast a course is learned: slowly, or the rest of what a model knows goes with it. A tiny one needs more.
pub fn rate(params: usize) -> f32 { if params < 300_000_000 { 4e-4 } else { 2e-4 } }
pub struct Studied { pub steps: usize, pub rounds: usize, /** tokens read */ pub tokens: usize, pub stopped: bool, pub secs: f64 }
/// Learns a `Course`. On the card each text goes on its own; on the processor those of about the same length go together. `on` hears the
/// steps, how far it is and the seconds since the first one, and returns false to stop there. The result is in `m`, and in `gm`.
pub fn study(m: &mut Model, gm: &mut Option<GpuModel>, c: &mut Course, lr: f32, mut on: impl FnMut(usize, f32, f64) -> bool) -> Studied {
    let t0 = Instant::now(); let mut ws = Ws::new(); let mut go = on(0, 0.0, 0.0);
    let day: Vec<Vec<u32>> = c.everyday().map(|t| t.to_vec()).collect(); let mut was = vec![vec![]; day.len()]; let mut order: Vec<usize> = (0..day.len()).collect(); order.sort_by_key(|&i| std::cmp::Reverse(day[i].len()));
    for part in order.chunks(if gm.is_some() { 1 } else { 6 }) {
        if !go { break } let t = day[part[0]].len(); let mut x = vec![0; part.len() * t]; for (r, &i) in part.iter().enumerate() { x[r * t..r * t + day[i].len()].copy_from_slice(&day[i]) }
        let mut a = match gm.as_mut() { Some(g) => g.after(&x, part.len(), t, |r| shares(r, Rehearsal::CHOICES)), None => m.after(&x, part.len(), t, &mut ws, |r| shares(r, Rehearsal::CHOICES)) }; for (r, &i) in part.iter().enumerate().rev() { let mut w = a.split_off(r * t); w.truncate(day[i].len()); was[i] = w } go = on(0, 0.0, 0.0);
    }
    if !go { return Studied { steps: 0, rounds: 0, tokens: 0, stopped: true, secs: t0.elapsed().as_secs_f64() } } c.remember(was);
    // the mean loss of each text, and their gradients added to those in `g` or on the card
    let pass = |m: &Model, gm: &mut Option<GpuModel>, ws: &mut Ws, mut g: Option<&mut Grads>, c: &Course, rows: &[Row]| -> Vec<f32> {
        if let Some(card) = gm.as_mut() { return rows.iter().map(|r| match r.day { Some(d) => { card.backward_soft(&r.x, &r.y, &c.was[d], c.pull); 0.0 } None => { let (s, n) = card.forward_backward(&r.x, &r.y, 1, r.x.len(), g.is_some()); (s / n.max(1) as f64) as f32 } }).collect() }
        let mut order: Vec<usize> = (0..rows.len()).collect(); order.sort_by_key(|&i| std::cmp::Reverse(rows[i].x.len())); let len: Vec<usize> = order.iter().map(|&i| rows[i].x.len()).collect(); let mut out = vec![0.0; rows.len()];
        for b in Model::batches(&len) { let v: Vec<Text> = order[b.clone()].iter().map(|&i| { let r = &rows[i]; Text { x: &r.x, y: &r.y, soft: r.day.map(|d| &c.was[d][..]), counts: if r.day.is_some() { c.pull } else { 1.0 } } }).collect(); for (&i, l) in order[b].iter().zip(m.texts(&v, ws, g.as_deref_mut())) { out[i] = l } } out
    };
    let (mut g, mut opt) = (Grads::new(m), AdamW::new(m, 0.0)); let (mut steps, mut tokens) = (0, 0); let t1 = Instant::now();
    while go {
        let Some(rows) = c.next() else { for rows in c.old().chunks(8) { let l = pass(m, gm, &mut ws, None, c, rows); for (r, l) in rows.iter().zip(l) { c.heard(r, l) } } if c.again() { continue } break };
        if let Some(g) = gm.as_ref() { g.zero() } g.zero(); let l = pass(m, gm, &mut ws, Some(&mut g), c, &rows); for (r, l) in rows.iter().zip(l) { tokens += r.x.len(); c.heard(r, l) }
        let (lr, k) = (lr * ((steps + 1) as f32 / 10.0).min(1.0), rows.len() as f32); match gm.as_mut() { Some(g) => { g.adam(lr, k); } None => { opt.of = k; opt.step(m, &g, lr); } } // the mean of the texts, clipped to norm 1
        steps += 1; go = on(steps, c.done(), t1.elapsed().as_secs_f64());
    }
    if let Some(g) = gm.as_ref() { g.download_trainable(m) } Studied { steps, rounds: c.round, tokens, stopped: !go, secs: t0.elapsed().as_secs_f64() }
}

/// How many tokens a second this computer learns from a model, as it was last time (`path` keeps it, by model and device), or a guess.
/// Counted in billions of weights times tokens: what a processor does in a second hardly depends on the model.
pub fn pace(path: &std::path::Path, key: &str, params: usize, gpu: bool) -> (f64, bool) {
    let v: serde_json::Value = std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default(); if let Some(x) = v[key].as_f64().filter(|x| x.is_finite() && *x > 0.0) { return (x, true) }
    let work = if gpu { 1500.0 } else { 12.0 * std::thread::available_parallelism().map_or(4, |n| n.get()).min(12) as f64 }; (work / (params as f64 / 1e9).max(0.05), false)
}
pub fn paced(path: &std::path::Path, key: &str, tok_s: f64) {
    let mut v: serde_json::Value = std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok()).filter(|v: &serde_json::Value| v.is_object()).unwrap_or_else(|| serde_json::json!({})); if tok_s.is_finite() && tok_s > 0.0 { v[key] = serde_json::json!((tok_s * 10.0).round() / 10.0); std::fs::write(path, v.to_string()).ok(); }
}

/// How far the adapter moved each matrix (one value per layer and matrix, layer by layer), for a picture of the training.
pub fn moved(m: &Model) -> Vec<f32> {
    m.lins().iter().map(|(_, _, l)| match (l.la, l.lb) { (Some(a), Some(b)) => { let n = |v: &[f32]| (v.iter().map(|x| (x * x) as f64).sum::<f64>() / v.len().max(1) as f64).sqrt(); (n(&m.p[a]) * n(&m.p[b])) as f32 } _ => 0.0 }).collect()
}
