//! Browser build of the Pythia engine: a tiny C ABI around pythia-core, driven from a Web Worker.
use pythia_core::{chat::{self, ChatTemplate}, config::Cfg, export, generate::{penalized, shared, Sampler, READ}, gguf, lesson::{self, Lessons}, model::*, safetensors::StFile, tokenizer::Tokenizer, train::*, util::Rng};

struct Gen { kv: KvCache, ids: Vec<u32>, prompt_len: usize, shown: usize, logits: Vec<f32>, rng: Rng, lora: bool, talk: bool }
struct St { m: Model, tok: Tokenizer, ws: Ws, data: Option<Data>, g: Option<Grads>, opt: Option<AdamW>, rng: Rng, gen: [Option<Gen>; 2], out: Vec<u8>, cells: Vec<f32>, eos: Option<u32>, snap: Vec<(usize, Vec<f32>)>,
    tpl: Option<ChatTemplate>, stops: Vec<u32>, lessons: Option<Lessons>, was: Vec<Vec<(u32, f32)>>, trick: Option<pythia_core::trick::Trick>, taught: String }
static mut S: Option<St> = None;
static mut ERR: Vec<u8> = Vec::new();
#[allow(static_mut_refs)]
fn st() -> &'static mut St { unsafe { S.as_mut().expect("model not loaded") } }
fn bytes(p: *const u8, n: usize) -> &'static [u8] { unsafe { std::slice::from_raw_parts(p, n) } }
fn text(p: *const u8, n: usize) -> String { String::from_utf8_lossy(bytes(p, n)).into_owned() }
#[allow(static_mut_refs)]
fn fail(e: String) -> i32 { unsafe { ERR = e.into_bytes(); } -1 }

#[no_mangle] pub extern "C" fn alloc(n: usize) -> *mut u8 { let mut v = Vec::<u8>::with_capacity(n.max(1)); let p = v.as_mut_ptr(); std::mem::forget(v); p }
#[no_mangle] pub extern "C" fn dealloc(p: *mut u8, n: usize) { unsafe { drop(Vec::from_raw_parts(p, 0, n.max(1))) } }
#[allow(static_mut_refs)]
#[no_mangle] pub extern "C" fn err_ptr() -> *const u8 { unsafe { ERR.as_ptr() } }
#[allow(static_mut_refs)]
#[no_mangle] pub extern "C" fn err_len() -> usize { unsafe { ERR.len() } }
#[no_mangle] pub extern "C" fn out_ptr() -> *const u8 { st().out.as_ptr() }
#[no_mangle] pub extern "C" fn out_len() -> usize { st().out.len() }

/// config.json, tokenizer.json, model.safetensors. The weights buffer (from `alloc`) is taken over and
/// freed here, so a large model is never held twice; do not `dealloc` it afterwards.
#[no_mangle] pub extern "C" fn load(cp: *const u8, cn: usize, tp: *const u8, tn: usize, wp: *mut u8, wn: usize) -> i32 { open(cp, cn, tp, tn, wp, wn, false) }
/// The same, only to answer: the matrices are kept in 8 bits, a quarter of the memory and several times the speed.
#[no_mangle] pub extern "C" fn load_quick(cp: *const u8, cn: usize, tp: *const u8, tn: usize, wp: *mut u8, wn: usize) -> i32 { open(cp, cn, tp, tn, wp, wn, true) }
fn open(cp: *const u8, cn: usize, tp: *const u8, tn: usize, wp: *mut u8, wn: usize, quick: bool) -> i32 {
    #[allow(static_mut_refs)] unsafe { S = None; }
    let w = unsafe { Vec::from_raw_parts(wp, wn, wn.max(1)) };
    let r = (|| -> Result<St, String> {
        let cfg = Cfg::from_json(&text(cp, cn))?; let mut tok = Tokenizer::from_json(&text(tp, tn))?; if quick { tok.limit(cfg.vocab) }
        let f = StFile::parse(w)?; let m = if quick { let mut m = Model::load_lazy(cfg, vec![f])?; m.quicken()?; m.src = None; m } else { Model::load(cfg, &[f])? };
        let eos = m.cfg.eos.first().cloned().or(tok.token_id("<|endoftext|>"));
        let stops = m.cfg.eos.clone();
        Ok(St { m, tok, ws: Ws::new(), data: None, g: None, opt: None, rng: Rng::new(1), gen: [None, None], out: vec![], cells: vec![], eos, snap: vec![], tpl: None, stops, lessons: None, was: vec![], taught: String::new(), trick: None })
    })();
    match r { Ok(s) => { unsafe { S = Some(s); } 0 } Err(e) => fail(e) }
}
#[no_mangle] pub extern "C" fn n_params() -> f64 { st().m.n_params() as f64 }
/// Threads: each helper Web Worker calls this once and never returns. Without threads it returns at once.
#[no_mangle] pub extern "C" fn worker_loop() {
    #[cfg(target_feature = "atomics")] pythia_core::util::pool::worker_loop();
}
/// Stop accepting helpers; call once they have all joined (or the wait timed out).
#[no_mangle] pub extern "C" fn seal_pool() {
    #[cfg(target_feature = "atomics")] pythia_core::util::pool::seal();
}
/// How many helpers are parked and ready (0 in the build without threads).
#[no_mangle] pub extern "C" fn helpers() -> i32 {
    #[cfg(target_feature = "atomics")] { return pythia_core::util::pool::helpers() as i32; }
    #[allow(unreachable_code)] 0
}

/// The model's chat template (tokenizer_config.json's chat_template, bos_token, eos_token). 0 on success.
#[no_mangle] pub extern "C" fn set_template(sp: *const u8, sn: usize, bp: *const u8, bn: usize, ep: *const u8, en: usize) -> i32 {
    let s = st();
    match ChatTemplate::new(&text(sp, sn), &text(bp, bn), &text(ep, en)) {
        Ok(t) => { s.stops = t.stop_tokens(&s.tok, &s.m.cfg.eos); s.tpl = Some(t); 0 }
        Err(e) => fail(e),
    }
}
/// Render a JSON list of messages with the chat template, opening the assistant's turn. Text in out_ptr/out_len.
#[no_mangle] pub extern "C" fn chat_prompt(p: *const u8, n: usize) -> i32 {
    let s = st(); let Some(t) = &s.tpl else { return fail("this model has no chat template".into()) };
    let msgs: serde_json::Value = match serde_json::from_str(&text(p, n)) { Ok(v) => v, Err(e) => return fail(e.to_string()) };
    match t.render(&msgs, None, true) { Ok(r) => { s.out = r.into_bytes(); 0 } Err(e) => fail(e) }
}
/// Conversations, one JSON {"messages": [...]} per line; the loss counts the assistant's turns only.
/// Returns the number of training tokens, or -1 (message at err_ptr).
#[no_mangle] pub extern "C" fn set_chat(p: *const u8, n: usize, val: f32) -> i32 {
    let s = st(); let Some(t) = &s.tpl else { return fail("this model has no chat template".into()) };
    match Data::from_chat_jsonl(&s.tok, t, &text(p, n), val) {
        Ok(d) => { let r = d.train.len() as i32; s.out = format!("{{\"train\":{},\"val\":{}}}", d.train.len(), d.val.len()).into_bytes(); s.data = Some(d); r }
        Err(e) => fail(e),
    }
}
/// True (1) if the text is conversations in the chat format.
#[no_mangle] pub extern "C" fn is_chat(p: *const u8, n: usize) -> i32 { chat::is_chat_jsonl(&text(p, n)) as i32 }
/// The model as one GGUF file (adapter merged; f16 = 1 for 16-bit matrices) in out_ptr/out_len, for Ollama and LM Studio.
#[no_mangle] pub extern "C" fn export_gguf(np: *const u8, nn: usize, f16: i32, lora: i32) -> i32 {
    let s = st(); let prev = s.m.lora_on; s.m.lora_on = lora != 0 && s.m.lora_r > 0;
    let b = gguf::write_chat(&s.m, &s.tok, &text(np, nn), f16 != 0, s.tpl.as_ref().map(|t| t.source.as_str()));
    s.m.lora_on = prev; s.out = b; s.out.len() as i32
}

/// Tokenize the user's text and hold out the last part. Returns the number of training tokens.
#[no_mangle] pub extern "C" fn set_text(p: *const u8, n: usize, per_line: i32, val: f32) -> i32 {
    let s = st(); let t = text(p, n);
    let d = Data::from_text(&s.tok, &t, s.eos, per_line != 0, val);
    let r = d.train.len() as i32; s.out = format!("{{\"train\":{},\"val\":{}}}", d.train.len(), d.val.len()).into_bytes(); s.data = Some(d); r
}
/// Attach a fresh LoRA adapter (or train everything with r = 0).
#[no_mangle] pub extern "C" fn init_training(r: i32, alpha: f32, seed: u32) {
    let s = st(); s.m.lora_on = true;
    s.taught.clear(); if r > 0 { remove_lora(&mut s.m); s.m.add_lora(r as usize, alpha, &TARGETS, seed as u64) } else { s.m.unquicken(); s.m.set_full_training() }
    s.g = Some(Grads::new(&s.m)); s.opt = Some(AdamW::new(&s.m, 0.0)); s.rng = Rng::new(seed as u64 + 7);
}
fn remove_lora(m: &mut Model) {
    if m.lora_r == 0 { return; }
    let keep = m.p.iter().enumerate().filter(|(i, _)| !m.names[*i].contains("lora_")).count();
    m.p.truncate(keep); m.names.truncate(keep); m.shapes.truncate(keep); m.train.truncate(keep);
    for l in m.layers.iter_mut() { for x in [&mut l.q, &mut l.k, &mut l.v, &mut l.o, &mut l.g, &mut l.u, &mut l.d] { x.la = None; x.lb = None } }
    m.lora_r = 0;
}
/// Held-out loss: base = 1 evaluates with the adapter switched off.
#[no_mangle] pub extern "C" fn eval(base: i32, t: i32) -> f32 {
    let s = st(); let d = match &s.data { Some(d) => d, None => return f32::NAN };
    let prev = s.m.lora_on; if base != 0 { s.m.lora_on = false }
    let v = evaluate(&s.m, &d.val, &d.val_mask, t as usize, 4, &mut s.ws); s.m.lora_on = prev; v
}
#[no_mangle] pub extern "C" fn train_step(lr: f32, b: i32, t: i32) -> f32 {
    let s = st(); let (d, g, opt) = (s.data.as_ref().unwrap(), s.g.as_mut().unwrap(), s.opt.as_mut().unwrap());
    let (mut x, mut y) = (vec![], vec![]); sample(&d.train, &d.train_mask, b as usize, t as usize, &mut s.rng, &mut x, &mut y);
    g.zero(); let (l, c) = s.m.forward_backward(&x, &y, b as usize, t as usize, &mut s.ws, Some(g)); opt.step(&mut s.m, g, lr);
    (l / c.max(1) as f64) as f32
}
/// Corrected answers: one {"chat": id, "messages": [...]} per line, "weight": 0 on the answers that are only
/// context. What was taught before stays on the list, and the adapter goes on from where it is.
/// Returns the number of answers to learn, or -1.
#[no_mangle] pub extern "C" fn teach(p: *const u8, n: usize, seq: i32, r: i32) -> i32 {
    let s = st(); let Some(t) = &s.tpl else { return fail("this model has no chat template".into()) };
    let rows = lesson::rows(&s.taught, std::iter::once(text(p, n).as_str()));
    match Lessons::new(&s.tok, t, &rows, seq as usize, true) {
        Ok(l) => {
            s.taught = rows.iter().map(|r| r.to_string()).collect::<Vec<_>>().join("\n"); let k = l.n as i32; s.lessons = Some(l); s.was = vec![];
            if s.m.lora_r == 0 { s.m.add_lora(r as usize, 2.0 * r as f32, &TARGETS, 0) } s.m.lora_on = true;
            s.g = Some(Grads::new(&s.m)); s.opt = Some(AdamW::new(&s.m, 0.0)); k
        }
        Err(e) => fail(e),
    }
}
/// Before the first step the model goes over everyday conversations, a few per call. Returns how many are left.
#[no_mangle] pub extern "C" fn teach_read() -> i32 {
    let s = st(); let l = s.lessons.as_mut().unwrap(); let t = l.everyday.t; let at = s.was.len(); let ids = l.everyday.ids(); let end = (at + 2 * t).min(ids.len());
    if at < end { let v = s.m.likely(&ids[at..end], (end - at) / t, t, Rehearsal::CHOICES, &mut s.ws); s.was.extend(v); }
    let left = (ids.len() - s.was.len()) / t; if left == 0 && !s.was.is_empty() { l.everyday.remember(std::mem::take(&mut s.was)) } left as i32
}
/// Loss on the answer it knows least.
#[no_mangle] pub extern "C" fn teach_worst() -> f32 { let s = st(); let (l, m, ws) = (s.lessons.as_mut().unwrap(), &s.m, &mut s.ws); l.measure(|x, y, w| m.forward_backward(x, y, 1, w, ws, None)) }
/// 1 once every answer is known.
#[no_mangle] pub extern "C" fn teach_known() -> i32 { st().lessons.as_ref().unwrap().known() as i32 }
#[no_mangle] pub extern "C" fn teach_steps() -> i32 { st().lessons.as_ref().unwrap().steps() as i32 }
#[no_mangle] pub extern "C" fn teach_step(i: i32, lr: f32) -> f32 {
    let s = st(); let (l, g, opt) = (s.lessons.as_mut().unwrap(), s.g.as_mut().unwrap(), s.opt.as_mut().unwrap());
    let (x, y) = l.batch(); let lr = l.lr(i as usize, lr); g.zero(); let (a, c) = s.m.forward_backward(&x, &y, l.keep + 1, l.w, &mut s.ws, Some(g)); opt.step(&mut s.m, g, lr);
    (a / c.max(1) as f64) as f32
}
/// Teach Me: a JSON list of [text, true or false], learned by the last `last` layers. Returns how many steps it takes, or -1.
/// What the model learned before in the game is forgotten.
#[no_mangle] pub extern "C" fn trick_begin(p: *const u8, n: usize, last: i32) -> i32 {
    let s = st(); let rows: Vec<(String, bool)> = match serde_json::from_str(&text(p, n)) { Ok(v) => v, Err(e) => return fail(e.to_string()) };
    if s.trick.is_none() { match pythia_core::trick::Trick::new(&mut s.m, &s.tok, last as usize) { Ok(t) => s.trick = Some(t), Err(e) => return fail(e) } }
    let t = s.trick.as_mut().unwrap(); t.begin(&mut s.m, &s.tok, &rows, &mut s.ws); if rows.is_empty() { 0 } else { t.steps as i32 }
}
/// One step over all the answers; returns how far the model was from them.
#[no_mangle] pub extern "C" fn trick_step() -> f32 { let s = st(); s.trick.as_mut().unwrap().step(&mut s.m, &mut s.ws) }
/// How sure the model is that the answer is yes, from 0 to 1.
#[no_mangle] pub extern "C" fn trick_answer(p: *const u8, n: usize) -> f32 { let s = st(); let q = text(p, n); s.trick.as_ref().unwrap().answer(&mut s.m, &s.tok, &q, &mut s.ws) }
/// How far each of n equal blocks of the weights that learn has moved.
#[no_mangle] pub extern "C" fn trick_moved(n: i32) -> *const f32 { let s = st(); s.cells = s.trick.as_ref().unwrap().moved(&s.m, n as usize); s.cells.as_ptr() }
/// How far each of n equal blocks of the weight matrices moved (RMS of the LoRA update).
#[no_mangle] pub extern "C" fn moved(n: i32) -> *const f32 {
    let s = st(); let m = &s.m; let n = n as usize; let mut acc = vec![0f64; n]; let mut cnt = vec![0usize; n];
    let lins: Vec<Lin> = m.lins().into_iter().map(|x| x.2.clone()).collect();
    let total: usize = lins.iter().map(|l| l.out * l.inp).sum(); let per = (total + n - 1) / n; let mut off = 0usize;
    for l in &lins {
        if let (Some(a), Some(b), true) = (l.la, l.lb, m.lora_r > 0) {
            let (pa, pb, r) = (&m.p[a], &m.p[b], m.lora_r); let mut row = vec![0f32; l.inp];
            for o in 0..l.out {
                row.fill(0.0); for k in 0..r { let bv = pb[o * r + k] * m.lora_scale; if bv != 0.0 { for (x, av) in row.iter_mut().zip(&pa[k * l.inp..(k + 1) * l.inp]) { *x += bv * av } } }
                for (j, x) in row.iter().enumerate() { let c = ((off + o * l.inp + j) / per).min(n - 1); acc[c] += (*x as f64) * (*x as f64); cnt[c] += 1 }
            }
        }
        off += l.out * l.inp;
    }
    s.cells = acc.iter().zip(&cnt).map(|(a, c)| (a / (*c).max(1) as f64).sqrt() as f32).collect(); s.cells.as_ptr()
}

/// Keep a copy of the trainable weights (best checkpoint so far).
#[no_mangle] pub extern "C" fn snapshot() { let s = st(); s.snap = (0..s.m.p.len()).filter(|&i| s.m.train[i]).map(|i| (i, s.m.p[i].clone())).collect(); }
#[no_mangle] pub extern "C" fn restore() { let s = st(); for (i, v) in std::mem::take(&mut s.snap) { s.m.p[i] = v } }

#[no_mangle] pub extern "C" fn gen_start(slot: i32, p: *const u8, n: usize, lora: i32, seed: u32) -> i32 {
    let s = st(); let prompt = text(p, n); let mut ids = s.tok.encode(&prompt, true);
    if ids.is_empty() { if let Some(e) = s.eos { ids.push(e) } }
    if s.tpl.is_some() && !s.m.is_quick() { if let Err(e) = s.m.quicken() { return fail(e) } } // a chat answers from 8 bits, and learns in full
    let prev = s.m.lora_on; s.m.lora_on = lora != 0 && s.m.lora_r > 0;
    let mut kv = KvCache::new(&s.m); let logits = s.m.infer(&ids, &mut kv, &mut s.ws); s.m.lora_on = prev;
    let pl = ids.len(); let shown = s.tok.decode(&ids, true).len();
    s.gen[slot as usize & 1] = Some(Gen { kv, ids, prompt_len: pl, shown, logits, rng: Rng::new(seed as u64), lora: lora != 0, talk: false }); pl as i32
}
/// A question in a conversation that goes on: only what is new since the last answer is read.
#[no_mangle] pub extern "C" fn talk_start(p: *const u8, n: usize, seed: u32) -> i32 {
    let s = st(); let ids = s.tok.encode(&text(p, n), false); let (mut kv, have) = match s.gen[1].take() { Some(g) => (g.kv, g.ids), None => (KvCache::new(&s.m), vec![]) };
    let kept = shared(&have, &ids); kv.len = kept; let mut logits = vec![]; for c in ids[kept..].chunks(READ) { logits = s.m.infer(c, &mut kv, &mut s.ws); }
    if logits.is_empty() { return fail("the prompt is empty".into()) } let (pl, shown) = (ids.len(), s.tok.decode(&ids, true).len());
    s.gen[1] = Some(Gen { kv, ids, prompt_len: pl, shown, logits, rng: Rng::new(seed as u64), lora: false, talk: true }); (pl - kept) as i32
}
/// Sample one token; the newly decoded text is in out_ptr/out_len. Returns -1 at end of text.
#[no_mangle] pub extern "C" fn gen_next(slot: i32, temp: f32, top_p: f32, cont: i32) -> i32 {
    let s = st(); let g = s.gen[slot as usize & 1].as_mut().unwrap();
    // in a conversation the words of the question, and of what it was taught, are not held against the answer
    let sm = Sampler { temperature: temp, top_k: 40, top_p, repeat_penalty: if g.talk { 1.1 } else { 1.15 } };
    let recent = penalized(if g.talk { &g.ids[g.prompt_len..] } else { &g.ids }, &s.stops);
    let t = sm.pick(&mut g.logits, &recent, &mut g.rng);
    let end = Some(t) == s.eos || s.stops.contains(&t);
    if end && (cont == 0 || s.tpl.is_some()) { s.out.clear(); return -1; }
    g.ids.push(t);
    if end { s.out = b"\n".to_vec(); g.shown = s.tok.decode(&g.ids, true).len(); }
    else {
        let txt = s.tok.decode(&g.ids, true);
        if txt.ends_with('\u{FFFD}') { s.out.clear() } else { s.out = txt.as_bytes()[g.shown.min(txt.len())..].to_vec(); g.shown = txt.len(); }
    }
    let prev = s.m.lora_on; s.m.lora_on = g.lora && s.m.lora_r > 0;
    g.logits = s.m.infer(&[t], &mut g.kv, &mut s.ws); s.m.lora_on = prev;
    t as i32
}
/// PEFT adapter files as one JSON blob {config, safetensors_base64} for download/export.
#[no_mangle] pub extern "C" fn adapter_json() -> i32 {
    let s = st(); let (b, c) = export::save_adapter(&s.m, "pythia-demo-base");
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut e = String::with_capacity(b.len() * 4 / 3 + 4);
    for ch in b.chunks(3) { let v = (ch[0] as u32) << 16 | (*ch.get(1).unwrap_or(&0) as u32) << 8 | *ch.get(2).unwrap_or(&0) as u32;
        e.push(T[(v >> 18) as usize & 63] as char); e.push(T[(v >> 12) as usize & 63] as char);
        e.push(if ch.len() > 1 { T[(v >> 6) as usize & 63] as char } else { '=' }); e.push(if ch.len() > 2 { T[v as usize & 63] as char } else { '=' }); }
    s.out = serde_json_lite(&c, &e).into_bytes(); s.out.len() as i32
}
fn serde_json_lite(cfg: &str, b64: &str) -> String { format!("{{\"adapter_config\":{cfg},\"adapter_model_safetensors_base64\":\"{b64}\"}}") }

fn jstr(s: &str) -> String { let mut o = String::from("\""); for c in s.chars() { match c { '"' => o.push_str("\\\""), '\\' => o.push_str("\\\\"), '\n' => o.push_str("\\n"), '\r' => o.push_str("\\r"), '\t' => o.push_str("\\t"), c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)), c => o.push(c) } } o.push('"'); o }

/// Tokens of a text as JSON [{"id":.., "t":".."}] (for teaching).
#[no_mangle] pub extern "C" fn tokenize(p: *const u8, n: usize) -> i32 {
    let s = st(); let ids = s.tok.encode(&text(p, n), false);
    let items: Vec<String> = ids.iter().map(|&i| format!("{{\"id\":{i},\"t\":{}}}", jstr(&s.tok.token_label(i)))).collect();
    s.out = format!("[{}]", items.join(",")).into_bytes(); ids.len() as i32
}
/// The k most likely next tokens after a prompt, as JSON [{"t":"..","p":0.12}].
#[no_mangle] pub extern "C" fn next_top(p: *const u8, n: usize, lora: i32, k: i32) -> i32 {
    let s = st(); let mut ids = s.tok.encode(&text(p, n), true); if ids.is_empty() { if let Some(e) = s.eos { ids.push(e) } }
    if s.tpl.is_some() && !s.m.is_quick() { if let Err(e) = s.m.quicken() { return fail(e) } } // a chat answers from 8 bits, and learns in full
    let prev = s.m.lora_on; s.m.lora_on = lora != 0 && s.m.lora_r > 0;
    let mut kv = KvCache::new(&s.m); let lg = s.m.infer(&ids, &mut kv, &mut s.ws); s.m.lora_on = prev;
    let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max); let z: f64 = lg.iter().map(|x| ((x - mx) as f64).exp()).sum();
    let mut idx: Vec<usize> = (0..lg.len()).collect(); idx.sort_by(|a, b| lg[*b].partial_cmp(&lg[*a]).unwrap());
    let items: Vec<String> = idx.iter().take(k as usize).map(|&i| { let t = if Some(i as u32) == s.eos { "⏎ end".to_string() } else { s.tok.token_label(i as u32) }; format!("{{\"t\":{},\"p\":{:.5}}}", jstr(&t), ((lg[i] - mx) as f64).exp() / z) }).collect();
    s.out = format!("[{}]", items.join(",")).into_bytes(); ids.len() as i32
}
#[no_mangle] pub extern "C" fn n_trainable() -> f64 { st().m.n_trainable() as f64 }
