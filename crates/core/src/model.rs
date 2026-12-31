//! Llama-family transformer with hand-written forward and backward passes.
//! Supports frozen-base LoRA, full fine-tuning, GQA, RoPE (incl. Llama 3 scaling),
//! QKV bias (Qwen2), QK norm (Qwen3), Gemma 3 (sliding windows, sandwich norms, GELU gates),
//! tied or untied embeddings. Backward recomputes each layer
//! from a saved input (activation checkpointing), so memory stays small.
use crate::{big::{Big, Said}, block::Fmt, delta, config::{Cfg, Moe}, eight::{Q8, X8}, gemm::*, safetensors::StFile, util::*, Res};
use std::{borrow::Cow, sync::Arc};

#[derive(Clone, Debug)]
pub struct Lin { pub w: usize, pub b: Option<usize>, pub out: usize, pub inp: usize, pub la: Option<usize>, pub lb: Option<usize> }
#[derive(Clone, Debug)]
pub struct Layer { pub n1: usize, pub q: Lin, pub k: Lin, pub v: Lin, pub o: Lin, pub qn: Option<usize>, pub kn: Option<usize>, pub n2: usize, pub g: Lin, pub u: Lin, pub d: Lin,
    /// Gemma 3: norms on what attention and the MLP give back, before it joins the residual
    pub pa: Option<usize>, pub pf: Option<usize>,
    /// Mixture of experts: the router. `g`, `u` and `d` are then the matrices of all the experts, one under the other.
    pub moe: Option<usize>,
    /// Qwen 3.5: linear attention in the place of `q`, `k`, `v` and `o`, and the expert that every token goes through
    pub net: Option<Net>, pub shared: Option<Shared> }
/// The matrices of a layer with linear attention, then its small weights (see `delta.rs`).
#[derive(Clone, Debug)]
pub struct Net { pub qkv: Lin, pub z: Lin, pub b: Lin, pub a: Lin, pub out: Lin, pub conv: usize, pub dt: usize, pub fade: usize, pub norm: usize }
#[derive(Clone, Debug)]
pub struct Shared { pub g: Lin, pub u: Lin, pub d: Lin, pub on: usize }

const BLK: usize = 64;
pub const TARGETS: [&str; 7] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];

#[derive(Clone)]
pub struct Model {
    pub cfg: Cfg,
    pub p: Vec<Vec<f32>>,
    pub names: Vec<String>,
    pub shapes: Vec<Vec<usize>>,
    pub train: Vec<bool>,
    pub embed: usize,
    pub layers: Vec<Layer>,
    pub norm: usize,
    pub head: Option<usize>,
    pub lora_r: usize,
    pub lora_scale: f32,
    pub lora_on: bool,
    pub lora_targets: Vec<String>,
    /// Where the base weights live when they are not in memory (lazy loading): matrices are read
    /// from these memory-mapped files one at a time, so a large model never needs a full copy in RAM.
    pub src: Option<Arc<Vec<StFile>>>,
    lazy_build: bool,
    /// The weights come from a GGUF file, where a few of them are kept another way.
    gguf: bool,
    /// The base matrices in 8 bits, to answer in a browser, or for a Gemma (see `quicken`).
    fast: Option<Arc<Vec<Option<Q8>>>>,
    /// The matrices used where they are in the file, for a model that may not fit in memory (see `big.rs`).
    big: Option<Arc<Big>>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    /// the same tables for Gemma's sliding-window layers
    lcos: Vec<f32>,
    lsin: Vec<f32>,
    rope_len: usize,
}

pub struct Grads { pub g: Vec<Vec<f32>> }
impl Grads {
    pub fn new(m: &Model) -> Grads { Grads { g: m.p.iter().zip(&m.train).map(|(p, &t)| if t { vec![0.0; p.len()] } else { vec![] }).collect() } }
    pub fn zero(&mut self) { for g in &mut self.g { g.fill(0.0) } }
}

/// Per-layer cache filled by the forward pass.
#[derive(Default)]
pub struct Lc { ao: Vec<f32>, axh: Vec<f32>, ars: Vec<f32>, fo: Vec<f32>, fxh: Vec<f32>, frs: Vec<f32>, py: Vec<f32>, qr: Vec<f32>, qxh: Vec<f32>, qrs: Vec<f32>, kr: Vec<f32>, kxh: Vec<f32>, krs: Vec<f32>,
    xh1: Vec<f32>, rs1: Vec<f32>, y1: Vec<f32>, q: Vec<f32>, k: Vec<f32>, v: Vec<f32>, o: Vec<f32>, lse: Vec<f32>,
    xh2: Vec<f32>, rs2: Vec<f32>, y2: Vec<f32>, gt: Vec<f32>, up: Vec<f32>, s: Vec<f32>, sg: Vec<f32>,
    uq: Vec<f32>, uk: Vec<f32>, uv: Vec<f32>, uo: Vec<f32>, ug: Vec<f32>, uu: Vec<f32>, ud: Vec<f32> }
#[derive(Default)]
pub struct Bw { ds: Vec<f32>, dgt: Vec<f32>, dup: Vec<f32>, dyn_: Vec<f32>, do_: Vec<f32>, dq: Vec<f32>, dk: Vec<f32>, dv: Vec<f32>, du: Vec<f32>, dn: Vec<f32>, dp: Vec<f32> }
/// Reusable workspace.
#[derive(Default)]
pub struct Ws { pub xs: Vec<f32>, pub x: Vec<f32>, pub xr: Vec<f32>, pub dx: Vec<f32>, lc: Lc, lcs: Vec<Lc>, bw: Bw,
    /// Keep every layer's activations when they fit in this many bytes (else recompute per layer).
    pub cache_budget: usize,
    hxh: Vec<f32>, hrs: Vec<f32>, hy: Vec<f32>, hdy: Vec<f32>, logits: Vec<f32> }
impl Ws {
    pub fn new() -> Ws {
        let def = if cfg!(target_arch = "wasm32") { 192usize << 20 } else { 3usize << 30 };
        let env = if cfg!(target_arch = "wasm32") { None } else { std::env::var("PYTHIA_CACHE_MB").ok().and_then(|v| v.parse::<usize>().ok()).map(|v| v << 20) };
        Ws { cache_budget: env.unwrap_or(def), ..Ws::default() }
    }
}

pub struct KvCache { pub k: Vec<Vec<f32>>, pub v: Vec<Vec<f32>>, pub len: usize, said: Said, net: Tables, kept: Option<(usize, Tables)> }
/// What the layers with linear attention remember, after how many tokens.
#[derive(Clone, Default)]
pub struct Tables { pub len: usize, pub t: Vec<delta::Table> }
impl KvCache { pub fn new(m: &Model) -> KvCache { KvCache { k: vec![vec![]; m.cfg.layers], v: vec![vec![]; m.cfg.layers], len: 0, said: Said::default(), net: Tables::default(), kept: None } }
    /// Go back to the first `len` tokens, or to fewer: linear attention cannot forget one word, only start again from where it was kept. Says how many are left.
    pub fn back(&mut self, m: &Model, len: usize) -> usize {
        if m.cfg.net.is_some() && len != self.net.len { self.net = self.kept.clone().filter(|k| k.0 <= len).map_or(Tables::default(), |k| k.1); self.len = self.net.len } else { self.len = len } self.len
    }
    /// Remember this point, to come back to it.
    pub fn keep(&mut self, m: &Model) { if m.cfg.net.is_some() { self.kept = Some((self.len, self.net.clone())) } }
 }


// tanh GELU written as g * sigmoid(gz(g)), so it shares the SiLU code: 0.5 (1 + tanh a) = sigmoid(2 a)
const GC: f32 = 1.595_769_1; // 2 sqrt(2 / pi)
const GK: f32 = 0.044_715;
#[inline(always)] fn gz(g: f32) -> f32 { let g = g.max(-10.0).min(10.0); GC * (g + GK * g * g * g) }
#[inline(always)] fn dgz(g: f32) -> f32 { let g = g.max(-10.0).min(10.0); GC * (1.0 + 3.0 * GK * g * g) }

fn swiglu_fwd(g: &[f32], u: &[f32], n: usize, gelu: bool, s: &mut Vec<f32>, sg: &mut Vec<f32>) {
    let _p = prof::g(4);
    ensure(s, n); ensure(sg, n); let (ps, pg) = (SPtr(s.as_mut_ptr()), SPtr(sg.as_mut_ptr()));
    prows(n, 8192, |a, b| { let (s, sg) = unsafe { (ps.slice(a, b - a), pg.slice(a, b - a)) };
        if gelu { for i in a..b { let v = fsigmoid(gz(g[i])); sg[i - a] = v; s[i - a] = g[i] * v * u[i]; } }
        else { for i in a..b { let v = fsigmoid(g[i]); sg[i - a] = v; s[i - a] = g[i] * v * u[i]; } } });
}

fn rms_fwd(x: &[f32], w: &[f32], n: usize, d: usize, eps: f32, xh: &mut Vec<f32>, rs: &mut Vec<f32>, y: &mut Vec<f32>) {
    let _p = prof::g(3);
    ensure(xh, n * d); ensure(rs, n); ensure(y, n * d);
    let (pxh, prs, py) = (SPtr(xh.as_mut_ptr()), SPtr(rs.as_mut_ptr()), SPtr(y.as_mut_ptr()));
    prows(n, 32, |a, b| for i in a..b {
        let xr = &x[i * d..i * d + d];
        let ss: f32 = xr.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let r = 1.0 / (ss + eps).sqrt();
        unsafe {
            *prs.p().add(i) = r;
            let xh = pxh.slice(i * d, d); let y = py.slice(i * d, d);
            for j in 0..d { xh[j] = xr[j] * r; y[j] = xh[j] * w[j]; }
        }
    });
}
/// dx += d(rms)/dx * dy ; dw += sum dy*xh (if dw non-empty)
fn rms_bwd(xh: &[f32], rs: &[f32], w: &[f32], dy: &[f32], n: usize, d: usize, dx: &mut [f32], dw: &mut [f32]) {
    let _p = prof::g(3);
    let pdx = SPtr(dx.as_mut_ptr());
    prows(n, 32, |a, b| for i in a..b {
        let (xh, dy) = (&xh[i * d..i * d + d], &dy[i * d..i * d + d]);
        let mut s = 0.0f32; for j in 0..d { s += dy[j] * w[j] * xh[j]; } s /= d as f32;
        let dx = unsafe { pdx.slice(i * d, d) };
        for j in 0..d { dx[j] += rs[i] * (dy[j] * w[j] - s * xh[j]); }
    });
    if !dw.is_empty() { for i in 0..n { for j in 0..d { dw[j] += dy[i * d + j] * xh[i * d + j]; } } }
}

/// First position token `i` looks at, with a window of `win` tokens (0: no window).
#[inline(always)] fn first_seen(i: usize, win: usize) -> usize { if win == 0 { 0 } else { (i + 1).saturating_sub(win) } }
/// x += y
fn add_into(x: &mut [f32], y: &[f32], n: usize) { let px = SPtr(x.as_mut_ptr()); prows(n, 8192, |a, b| { let x = unsafe { px.slice(a, b - a) }; for (v, w) in x.iter_mut().zip(&y[a..b]) { *v += w } }); }

/// A tensor of the model files. The Gemma 3 sizes that also read images keep the text model under a prefix.
fn find<'a>(files: &'a [StFile], name: &str) -> Option<(&'a StFile, String)> {
    let alt = [name.to_string(), format!("language_model.{name}"), name.replacen("model.", "model.language_model.", 1), format!("model.{name}")];
    alt.into_iter().find_map(|n| files.iter().find(|f| f.tensors.contains_key(&n)).map(|f| (f, n)))
}

/// The names of a stack of experts in files that keep each one apart, in order.
fn apart(name: &str, n: usize) -> Option<Vec<String>> { let (a, b) = name.split_once(".mlp.experts.")?; Some((0..n).map(|e| format!("{a}.mlp.experts.{e}.{b}")).collect()) }

impl Model {
    /// Matrix or vector `i` from the files.
    fn fetch(&self, files: &[StFile], i: usize) -> Res<Vec<f32>> {
        let name = &self.names[i]; let one = |name: &str| find(files, name).and_then(|(f, n)| f.get(&n)).unwrap_or_else(|| Err(format!("weights: missing tensor {name}")));
        let v = match apart(name, self.cfg.moe.as_ref().map_or(0, |m| m.experts)) { Some(each) if find(files, name).is_none() => { let mut v = Vec::with_capacity(self.numel(i)); for n in &each { v.extend(one(n)?.0) } v } _ => one(name)?.0 };
        if v.len() != self.numel(i) { return Err(format!("{name}: expected shape {:?}, found {} values", self.shapes[i], v.len())) } Ok(v)
    }
    /// The routers are small and every token meets them: they stay in memory, in full.
    pub(crate) fn is_router(&self, i: usize) -> bool { self.names[i].ends_with(".mlp.gate.weight") }
    /// Everything learns, but a model with linear attention, or experts whose shares are not made to add up to 1.
    pub fn can_learn(&self) -> Res<()> { if self.cfg.net.is_some() || self.cfg.moe.as_ref().is_some_and(|m| !m.norm) { Err("Pythia can run this kind of model, not teach it yet".into()) } else { Ok(()) } }
    /// Where matrix `i` is when it is not in memory in full.
    fn afar(&self, i: usize) -> Option<&Big> { if self.p[i].is_empty() { self.big.as_deref() } else { None } }
    /// Get the weights ready to learn on a processor. A small model is read in full; a larger one learns on top of the matrices it answers with, a few bits to
    /// each weight, so that whoever has the memory to talk to a model can also teach it.
    pub fn settle(&mut self) -> Res<()> {
        self.take_back()?;
        if self.src.is_none() || self.n_params() < 400_000_000 && !self.in_blocks() && std::env::var_os("PYTHIA_LEAN").is_none() { return self.materialize() }
        self.quicken()?; if self.big.is_none() { self.fast = None; self.materialize()? } Ok(())
    }
    /// Learning needs some memory of its own: the experts at hand leave it that much, until `quicken` finds the room again. Says whether they had to.
    #[cfg(not(target_arch = "wasm32"))] pub fn make_room(&self, bytes: usize) -> bool { let Some(s) = self.big.as_ref().and_then(|b| b.shelf.as_ref()) else { return false }; s.lock().unwrap().give(bytes); true }
    /// Only the adapters of the layers from `from` on learn. 0: all of them.
    pub fn learn_from(&mut self, from: usize) { for (i, l) in self.lins().iter().filter_map(|(i, _, l)| Some((*i, [l.la?, l.lb?]))).collect::<Vec<_>>() { for k in l { self.train[k] = i >= from } } }
    /// Gemma stores each norm weight as its distance from 1. Here every norm weight is the factor itself.
    pub fn norm_shift(&self, i: usize) -> f32 { let n = &self.names[i]; if (self.cfg.gemma.is_some() || self.cfg.net.is_some() && !n.ends_with("linear_attn.norm.weight")) && n.ends_with("norm.weight") { 1.0 } else { 0.0 } }
    /// The same for weights that come from these files: llama.cpp has already done it in its own.
    fn shift_in(&self, files: &[StFile], i: usize) -> f32 { if files.iter().any(|f| f.meta.contains_key("gguf")) { 0.0 } else { self.norm_shift(i) } }
    fn add(&mut self, name: String, shape: Vec<usize>, fill: f32) -> usize {
        let n = shape.iter().product();
        self.p.push(if self.lazy_build && shape.len() == 2 { vec![] } else { vec![fill; n] }); self.names.push(name); self.shapes.push(shape); self.train.push(false); self.p.len() - 1
    }
    fn lin(&mut self, name: String, out: usize, inp: usize, bias: bool) -> Lin {
        let w = self.add(format!("{name}.weight"), vec![out, inp], 0.0);
        let b = if bias { Some(self.add(format!("{name}.bias"), vec![out], 0.0)) } else { None };
        Lin { w, b, out, inp, la: None, lb: None }
    }
    /// All parameters allocated, norms set to 1, everything else 0.
    pub fn skeleton(cfg: Cfg) -> Model { Model::skeleton_with(cfg, false) }
    fn skeleton_with(cfg: Cfg, lazy: bool) -> Model {
        let mut m = Model { cfg: cfg.clone(), p: vec![], names: vec![], shapes: vec![], train: vec![], embed: 0, layers: vec![], norm: 0, head: None,
            lora_r: 0, lora_scale: 0.0, lora_on: true, lora_targets: vec![], src: None, lazy_build: lazy, gguf: false, fast: None, big: None, cos: vec![], sin: vec![], lcos: vec![], lsin: vec![], rope_len: 0 };
        let (d, f, qd, kd) = (cfg.dim, cfg.ffn, cfg.qdim(), cfg.kdim());
        m.embed = m.add("model.embed_tokens.weight".into(), vec![cfg.vocab, d], 0.0);
        for i in 0..cfg.layers {
            let pre = format!("model.layers.{i}");
            let n1 = m.add(format!("{pre}.input_layernorm.weight"), vec![d], 1.0);
            let net = cfg.delta(i).map(|c| { let pre = format!("{pre}.linear_attn"); let inner = c.heads * c.dim; let ch = 2 * c.key_heads * c.key_dim + inner;
                Net { qkv: m.lin(format!("{pre}.in_proj_qkv"), ch, d, false), z: m.lin(format!("{pre}.in_proj_z"), inner, d, false), b: m.lin(format!("{pre}.in_proj_b"), c.heads, d, false), a: m.lin(format!("{pre}.in_proj_a"), c.heads, d, false), out: m.lin(format!("{pre}.out_proj"), d, inner, false),
                    conv: m.add(format!("{pre}.conv1d.weight"), vec![ch * c.conv], 0.0), dt: m.add(format!("{pre}.dt_bias"), vec![c.heads], 0.0), fade: m.add(format!("{pre}.A_log"), vec![c.heads], 0.0), norm: m.add(format!("{pre}.norm.weight"), vec![c.dim], 1.0) } });
            let mut attn = |n: &str, out: usize, inp: usize, bias: bool| if net.is_some() { Lin { w: usize::MAX, b: None, out, inp, la: None, lb: None } } else { m.lin(format!("{pre}.self_attn.{n}"), out, inp, bias) };
            let q = attn("q_proj", if cfg.net.is_some() { 2 * qd } else { qd }, d, cfg.qkv_bias); let (k, v) = (attn("k_proj", kd, d, cfg.qkv_bias), attn("v_proj", kd, d, cfg.qkv_bias)); let o = attn("o_proj", d, qd, cfg.o_bias);
            let (qn, kn) = if cfg.qk_norm && net.is_none() { (Some(m.add(format!("{pre}.self_attn.q_norm.weight"), vec![cfg.head_dim], 1.0)), Some(m.add(format!("{pre}.self_attn.k_norm.weight"), vec![cfg.head_dim], 1.0))) } else { (None, None) };
            let gm = cfg.gemma.is_some(); let pa = gm.then(|| m.add(format!("{pre}.post_attention_layernorm.weight"), vec![d], 1.0));
            let n2 = m.add(format!("{pre}.{}.weight", if gm { "pre_feedforward_layernorm" } else { "post_attention_layernorm" }), vec![d], 1.0);
            let pf = gm.then(|| m.add(format!("{pre}.post_feedforward_layernorm.weight"), vec![d], 1.0));
            let (moe, mlp, f, many) = match cfg.experts(i) { Some(x) => (Some(m.add(format!("{pre}.mlp.gate.weight"), vec![x.experts, d], 0.0)), "mlp.experts", x.ffn, x.experts), None => (None, "mlp", f, 1) };
            let mut stack = |n: &str, out: usize, inp: usize| Lin { out, ..m.lin(format!("{pre}.{mlp}.{n}"), many * out, inp, false) };
            let (g, u, dn) = (stack("gate_proj", f, d), stack("up_proj", f, d), stack("down_proj", d, f));
            let shared = cfg.net.as_ref().map(|c| { let pre = format!("{pre}.mlp.shared_expert"); Shared { g: m.lin(format!("{pre}.gate_proj"), c.shared, d, false), u: m.lin(format!("{pre}.up_proj"), c.shared, d, false), d: m.lin(format!("{pre}.down_proj"), d, c.shared, false), on: m.add(format!("{pre}_gate.weight"), vec![d], 0.0) } });
            m.layers.push(Layer { n1, q, k, v, o, qn, kn, n2, g, u, d: dn, pa, pf, moe, net, shared });
        }
        m.norm = m.add("model.norm.weight".into(), vec![d], 1.0);
        if !cfg.tie { m.head = Some(m.add("lm_head.weight".into(), vec![cfg.vocab, d], 0.0)); }
        m.ensure_rope(cfg.max_pos.min(4096));
        m.lazy_build = false; // only the base matrices are lazy, never adapters added later
        m
    }
    /// Random init (for training from scratch).
    pub fn random(cfg: Cfg, seed: u64) -> Model {
        let mut m = Model::skeleton(cfg); let mut r = Rng::new(seed);
        let sc = 0.02f32; let res = sc / (2.0 * m.cfg.layers as f32).sqrt();
        for i in 0..m.p.len() {
            if m.shapes[i].len() == 2 {
                let s = if m.names[i].contains("o_proj") || m.names[i].contains("down_proj") { res } else { sc };
                for x in m.p[i].iter_mut() { *x = r.normal() as f32 * s }
            }
        }
        m
    }
    /// Load Hugging Face weights from one or more safetensors files.
    pub fn load(cfg: Cfg, files: &[StFile]) -> Res<Model> {
        let mut m = Model::skeleton(cfg); m.gguf = files.iter().any(|f| f.meta.contains_key("gguf"));
        for i in 0..m.p.len() { m.p[i] = m.fetch(files, i)?; let s = m.shift_in(files, i); if s != 0.0 { for x in &mut m.p[i] { *x += s } } }
        Ok(m)
    }
    /// Open a model without reading its matrices: norms and biases are loaded, every matrix is
    /// checked against the files and read later, one at a time (see `weight`). Used for the GPU,
    /// where each matrix goes straight to video memory in its storage format.
    pub fn load_lazy(cfg: Cfg, files: Vec<StFile>) -> Res<Model> {
        let mut m = Model::skeleton_with(cfg, true);
        for i in 0..m.p.len() {
            let name = m.names[i].clone(); let size = |n: &str| find(&files, n).map(|(f, n)| f.shape(&n).unwrap().iter().product::<usize>());
            let n = match size(&name) { Some(n) => n, None => apart(&name, m.cfg.moe.as_ref().map_or(0, |x| x.experts)).unwrap_or_else(|| vec![name.clone()]).iter().map(|n| size(n).ok_or_else(|| format!("weights: missing tensor {n}"))).sum::<Res<usize>>()? };
            if n != m.numel(i) { return Err(format!("{name}: expected shape {:?}, found {n} values", m.shapes[i])) }
            if m.shapes[i].len() != 2 || m.is_router(i) { m.p[i] = m.fetch(&files, i)?; let s = m.shift_in(&files, i); if s != 0.0 { for x in &mut m.p[i] { *x += s } } }
        }
        m.gguf = files.iter().any(|f| f.meta.contains_key("gguf")); m.src = Some(Arc::new(files)); Ok(m)
    }
    /// Number of values in parameter `i`, whether or not it is in memory.
    pub fn numel(&self, i: usize) -> usize { self.shapes[i].iter().product() }
    pub fn is_lazy(&self) -> bool { (0..self.p.len()).any(|i| self.p[i].is_empty() && self.numel(i) > 0) }
    /// Parameter `i` as f32: borrowed when in memory, read from the model files otherwise.
    pub fn weight(&self, i: usize) -> Res<Cow<'_, [f32]>> {
        if !self.p[i].is_empty() || self.numel(i) == 0 { return Ok(Cow::Borrowed(&self.p[i])) }
        let src = self.src.as_ref().ok_or_else(|| format!("{}: not loaded", self.names[i]))?;
        Ok(Cow::Owned(self.fetch(src, i)?))
    }
    /// Read every lazy matrix into memory (needed to train or run on the CPU).
    pub fn materialize(&mut self) -> Res<()> {
        for i in 0..self.p.len() { if self.p[i].is_empty() && self.numel(i) > 0 { let w = self.weight(i)?.into_owned(); self.p[i] = w } }
        Ok(())
    }
    /// Make the base matrices ready to answer on a processor, read from the files one at a time: those of a file in 4 bits as they are, the others
    /// in 6. A model of 1.7 billion weights then takes 1 or 1.5 GB, and not 7. Small models stay in full.
    pub fn quicken(&mut self) -> Res<()> {
        if self.fast.is_some() || self.big.is_some() { self.release(); return Ok(()) } if self.cfg.moe.is_some() || self.in_blocks() { if let Some(b) = Big::new(self)? { self.big = Some(Arc::new(b)); self.release(); return Ok(()) } }
        #[cfg(not(target_arch = "wasm32"))] if self.cfg.moe.is_some() && crate::shelf::memory().is_some_and(|f| self.n_params() / 8 * 9 > f.1) { return Err(format!("this model takes {:.0} GB of memory from these files. Its 4-bit GGUF file (Q4_K_M), named model.gguf in the same folder, runs in much less", self.n_params() as f64 * 1.125e-9)) }
        if self.n_params() < 20_000_000 || std::env::var_os("PYTHIA_FULL").is_some() { return self.materialize() }
        // the way of the large models, in memory: a Gemma, and the browser, keep the older one
        if std::env::var_os("PYTHIA_OLD").is_none() { if let Some(b) = Big::new(self)? { self.big = Some(Arc::new(b)); self.release(); return Ok(()) } }
        let mut v = Vec::with_capacity(self.p.len());
        for i in 0..self.p.len() { v.push(if self.shapes[i].len() == 2 && !self.names[i].contains("lora_") && !self.is_router(i) { Some(Q8::new(&self.weight(i)?, self.shapes[i][0], self.shapes[i][1])) } else { None }) }
        self.fast = Some(Arc::new(v)); self.release(); Ok(())
    }
    /// Is this one of the GGUF files whose matrices can be used where they are (Q4_K_M and its kind)? Those in Q4_0 are laid out anew in memory, see `block::four`.
    fn in_blocks(&self) -> bool { self.src.as_ref().is_some_and(|f| f.iter().any(|f| f.tensors.values().any(|t| matches!(t.0.as_str(), "Q4_K" | "Q5_K")))) }
    /// How matrix `i` is kept to answer, when it is not already in one of these formats in its file: in 6 bits, where a text is foreseen as well as in 8 (to about half a
    /// percent on Qwen3-1.7B and Qwen2.5-0.5B; 5 bits cost 2% on the second). PYTHIA_BITS=4, 5, 6 or 8 asks for another. What a file already rounds is not rounded that much again.
    pub(crate) fn bits(&self, i: usize) -> Fmt {
        let n = &self.names[i]; if self.src.as_ref().is_some_and(|f| f.iter().any(|f| f.tensors.get(n).is_some_and(|t| !matches!(t.0.as_str(), "F32" | "F16" | "BF16")))) { return Fmt::Q7 }
        let most = i == self.embed || Some(i) == self.head || n.contains("v_proj") || n.contains("down_proj") && n.split('.').nth(2).and_then(|l| l.parse::<usize>().ok()).is_some_and(|l| { let k = self.cfg.layers; l < k / 8 || l >= 7 * k / 8 || (l - k / 8) % 3 == 2 });
        match std::env::var("PYTHIA_BITS").as_deref() { Ok("8") => Fmt::Q7, Ok("5") if !most => Fmt::Q5K, Ok("4") if !most => Fmt::Q4K, _ => Fmt::Q6K }
    }
    /// In how many bits most of the model will be kept to answer on a processor, and the bytes that takes.
    pub fn kept(&self) -> (u32, usize) {
        let mut by = std::collections::BTreeMap::new(); let mut all = 0; let small = self.n_params() < 20_000_000;
        for i in 0..self.p.len() { if self.shapes[i].len() != 2 || self.names[i].contains("lora_") { continue } let n = self.numel(i); let file = self.src.as_ref().and_then(|f| f.iter().find_map(|f| f.tensors.get(&self.names[i]))).map_or("", |t| t.0.as_str());
            let (b, size) = if small { (32, 4 * n) } else if self.cfg.gemma.is_some() { (8, n / 64 * 72) } else { let f = Fmt::of(file).unwrap_or(if file == "Q4_0" { Fmt::Q4 } else { self.bits(i) }); (match f { Fmt::Q4 | Fmt::Q4K => 4, Fmt::Q5K => 5, Fmt::Q6K => 6, Fmt::Q7 => 8 }, self.shapes[i][0] * self.shapes[i][1].div_ceil(256) * f.bytes()) }; *by.entry(b).or_insert(0) += n; all += size }
        (by.into_iter().max_by_key(|x| x.1).map_or(32, |x| x.0), all)
    }
    /// Give back the memory of the matrices that are also in the files. Learning reads them again.
    pub fn release(&mut self) { if self.src.is_some() { for i in 0..self.p.len() { if self.shapes[i].len() == 2 && !self.names[i].contains("lora_") && !self.train[i] && !self.is_router(i) { self.p[i] = vec![] } } } }
    /// Forget the 8-bit copy, when the weights under it change.
    pub fn unquicken(&mut self) { self.fast = None; self.big = None }
    pub fn is_quick(&self) -> bool { self.fast.is_some() || self.big.is_some() }
    pub fn is_big(&self) -> bool { self.big.is_some() }
    /// Someone else does the last layers from now on (see `big::Tail`): what they were made of is let go of here.
    pub fn lend(&mut self, t: Arc<dyn crate::big::Tail>) -> Res<()> {
        if self.lora_r > 0 { return Err("a model that was taught something is not shared with the graphics card yet".into()) } let mut b = Big::some_of(self, 0, t.from(), true)?.ok_or("this model is not used in place")?;
        b.tail = Some(t); self.fast = None; self.big = Some(Arc::new(b)); self.release(); Ok(())
    }
    pub fn is_lent(&self) -> bool { self.big.as_ref().is_some_and(|b| b.tail.is_some()) }
    /// All the layers are here again.
    pub fn take_back(&mut self) -> Res<()> { if self.is_lent() { self.big = None; self.quicken()? } Ok(()) }
    /// For a model larger than the free memory: how much of it is kept there.
    #[cfg(not(target_arch = "wasm32"))] pub fn at_hand(&self) -> Option<String> { let with = self.big.as_ref().and_then(|b| b.tail.as_ref()).map(|t| format!("{} does {} of its {} layers", t.name(), self.cfg.layers - t.from(), self.cfg.layers)); let kept = self.kept_at_hand(); if with.is_some() && kept.is_some() { return Some(format!("{} · {}", with.unwrap(), kept.unwrap())) } with.or(kept) }
    /// How many tokens a conversation can have where this model is now.
    pub fn holds(&self) -> usize { self.big.as_ref().and_then(|b| b.tail.as_ref()).map_or(self.cfg.max_pos, |t| t.most().min(self.cfg.max_pos)) }
    #[cfg(not(target_arch = "wasm32"))] fn kept_at_hand(&self) -> Option<String> { self.shelf().map(|(a, b, _, _)| format!("{}% of its experts in memory, the others on the disk", a * 100 / b)) }
    #[cfg(not(target_arch = "wasm32"))] pub fn shelf(&self) -> Option<(usize, usize, u64, u64)> { self.big.as_ref()?.shelf() }
    pub(crate) fn rope_now(&self) -> (&[f32], &[f32]) { (&self.cos, &self.sin) }
    /// Weights of the base model (LoRA adapters not counted).
    pub fn n_params(&self) -> usize { (0..self.p.len()).filter(|&i| !self.names[i].contains("lora_")).map(|i| self.numel(i)).sum() }
    pub fn n_trainable(&self) -> usize { self.p.iter().zip(&self.train).filter(|x| *x.1).map(|x| x.0.len()).sum() }
    pub fn set_full_training(&mut self) { for t in &mut self.train { *t = true } }

    pub fn lins(&self) -> Vec<(usize, &'static str, &Lin)> {
        let mut v = vec![];
        for (i, l) in self.layers.iter().enumerate() {
            for (n, x) in [("q_proj", &l.q), ("k_proj", &l.k), ("v_proj", &l.v), ("o_proj", &l.o), ("gate_proj", &l.g), ("up_proj", &l.u), ("down_proj", &l.d)] { v.push((i, n, x)) }
        }
        v
    }
    fn lin_mut(&mut self, i: usize, n: &str) -> &mut Lin {
        let l = &mut self.layers[i];
        match n { "q_proj" => &mut l.q, "k_proj" => &mut l.k, "v_proj" => &mut l.v, "o_proj" => &mut l.o, "gate_proj" => &mut l.g, "up_proj" => &mut l.u, _ => &mut l.d }
    }
    pub fn lin_prefix(i: usize, n: &str) -> String {
        format!("model.layers.{i}.{}.{n}", if ["gate_proj", "up_proj", "down_proj"].contains(&n) { "mlp" } else { "self_attn" })
    }

    /// Attach LoRA adapters (A ~ U(-1/sqrt(in), 1/sqrt(in)), B = 0, as in PEFT). Freezes the base.
    /// Of a mixture of experts only the attention gets one: a lesson meets few of the experts, and would leave the others behind.
    pub fn add_lora(&mut self, r: usize, alpha: f32, targets: &[&str], seed: u64) {
        self.take_back().ok();
        let targets: Vec<&str> = targets.iter().copied().filter(|t| self.cfg.moe.is_none() || TARGETS[..4].contains(t)).collect(); let targets = &targets[..];
        let mut rng = Rng::new(seed);
        for t in &mut self.train { *t = false }
        self.lora_r = r; self.lora_scale = alpha / r as f32; self.lora_targets = targets.iter().map(|s| s.to_string()).collect();
        for i in 0..self.cfg.layers {
            for n in targets {
                let (out, inp) = { let l = self.lin_mut(i, n); (l.out, l.inp) };
                let pre = Model::lin_prefix(i, n);
                let a = self.add(format!("{pre}.lora_A.weight"), vec![r, inp], 0.0);
                let bd = 1.0 / (inp as f64).sqrt();
                for x in self.p[a].iter_mut() { *x = ((rng.uniform() * 2.0 - 1.0) * bd) as f32 }
                let b = self.add(format!("{pre}.lora_B.weight"), vec![out, r], 0.0);
                self.train[a] = true; self.train[b] = true;
                let l = self.lin_mut(i, n); l.la = Some(a); l.lb = Some(b);
            }
        }
    }
    /// Merge LoRA into the base weights: W += scale * B A.
    /// Drop the LoRA adapter (if any) and go back to the plain base model.
    pub fn remove_lora(&mut self) {
        if self.lora_r == 0 { return; }
        let keep = self.names.iter().filter(|n| !n.contains("lora_")).count();
        self.p.truncate(keep); self.names.truncate(keep); self.shapes.truncate(keep); self.train.truncate(keep);
        for l in self.layers.iter_mut() { for x in [&mut l.q, &mut l.k, &mut l.v, &mut l.o, &mut l.g, &mut l.u, &mut l.d] { x.la = None; x.lb = None } }
        self.lora_r = 0; self.lora_targets.clear();
    }
    pub fn merge_lora(&mut self) {
        if self.is_lazy() { self.materialize().expect("reading the model files to merge the adapter") }
        let s = self.lora_scale; let r = self.lora_r;
        let ls: Vec<Lin> = self.lins().into_iter().map(|x| x.2.clone()).collect();
        for l in ls {
            if let (Some(a), Some(b)) = (l.la, l.lb) {
                let (pa, pb) = (self.p[a].clone(), self.p[b].clone());
                gemm(l.out, l.inp, r, &pb, r, 1, &pa, l.inp, 1, &mut self.p[l.w], l.inp, true, s);
            }
        }
        self.lora_on = false; self.src = None; // the files no longer say what the weights are
    }

    /// RoPE cos/sin tables ([pos][head_dim/2]) for at least `len` positions (shared with the GPU backend).
    pub fn rope_tables(&mut self, len: usize) -> (Vec<f32>, Vec<f32>) { self.ensure_rope(len); (self.cos.clone(), self.sin.clone()) }
    /// The tables of Gemma's sliding-window layers; empty for the other models.
    pub fn local_rope_tables(&mut self, len: usize) -> (Vec<f32>, Vec<f32>) { self.ensure_rope(len); (self.lcos.clone(), self.lsin.clone()) }
    pub fn ensure_rope(&mut self, len: usize) {
        if len <= self.rope_len { return; }
        let hd = self.cfg.turned(); let h = hd / 2;
        let mut inv: Vec<f64> = (0..h).map(|i| 1.0 / (self.cfg.theta as f64).powf(2.0 * i as f64 / hd as f64)).collect();
        if let Some(rs) = &self.cfg.rope_scaling {
            let (lw, hw) = (rs.orig as f64 / rs.low as f64, rs.orig as f64 / rs.high as f64);
            for f in inv.iter_mut() {
                let wl = 2.0 * std::f64::consts::PI / *f;
                if wl < hw { } else if wl > lw { *f /= rs.factor as f64 } else {
                    let sm = (rs.orig as f64 / wl - rs.low as f64) / (rs.high as f64 - rs.low as f64);
                    *f = (1.0 - sm) * *f / rs.factor as f64 + sm * *f;
                }
            }
        }
        let fill = |inv: &[f64]| {
            let inv32: Vec<f32> = inv.iter().map(|x| *x as f32).collect(); let (mut cos, mut sin) = (vec![0.0; len * h], vec![0.0; len * h]);
            for p in 0..len { for i in 0..h { let a = p as f32 * inv32[i]; cos[p * h + i] = a.cos(); sin[p * h + i] = a.sin(); } }
            (cos, sin)
        };
        if let Some(g) = &self.cfg.gemma {
            for f in inv.iter_mut() { *f /= g.linear as f64 }
            (self.lcos, self.lsin) = fill(&(0..h).map(|i| 1.0 / (g.local_theta as f64).powf(2.0 * i as f64 / hd as f64)).collect::<Vec<_>>());
        }
        (self.cos, self.sin) = fill(&inv);
        self.rope_len = len;
    }

    /// Apply (or undo, for gradients) rotary embeddings in place. Row r is at position pos0 + r % t.
    fn rope(&self, local: bool, x: &mut [f32], n: usize, t: usize, nh: usize, pos0: usize, back: bool) {
        let _p = prof::g(5);
        let hd = self.cfg.head_dim; let h = self.cfg.turned() / 2; let w = nh * hd; let px = SPtr(x.as_mut_ptr());
        assert!(pos0 + t.min(n) <= self.rope_len, "sequence longer than rope table");
        let (cos, sin) = if local { (&self.lcos, &self.lsin) } else { (&self.cos, &self.sin) };
        prows(n, 32, |a, b| for r in a..b {
            let pos = pos0 + r % t; let (c, s) = (&cos[pos * h..pos * h + h], &sin[pos * h..pos * h + h]);
            let row = unsafe { px.slice(r * w, w) };
            for hh in 0..nh {
                let v = &mut row[hh * hd..hh * hd + hd];
                for i in 0..h {
                    let (x1, x2) = (v[i], v[i + h]);
                    if back { v[i] = x1 * c[i] + x2 * s[i]; v[i + h] = x2 * c[i] - x1 * s[i]; }
                    else { v[i] = x1 * c[i] - x2 * s[i]; v[i + h] = x2 * c[i] + x1 * s[i]; }
                }
            }
        });
    }

    /// y (+)= x W^T + b + scale (x A^T) B^T
    fn lin_fwd(&self, l: &Lin, x: &[f32], n: usize, y: &mut Vec<f32>, acc: bool, u: &mut Vec<f32>) {
        let _p = prof::g(0);
        ensure(y, n * l.out);
        match self.afar(l.w) { Some(b) => b.times(l.w, x, n, l.inp, l.out, y, acc), None => gemm(n, l.out, l.inp, x, l.inp, 1, &self.p[l.w], 1, l.inp, y, l.out, acc, 1.0) }
        if let Some(b) = l.b { let b = &self.p[b]; for i in 0..n { for j in 0..l.out { y[i * l.out + j] += b[j] } } }
        if let (Some(a), Some(bm), true) = (l.la, l.lb, self.lora_on) {
            let r = self.lora_r; ensure(u, n * r);
            gemm(n, r, l.inp, x, l.inp, 1, &self.p[a], 1, l.inp, u, r, false, 1.0);
            gemm(n, l.out, r, u, r, 1, &self.p[bm], 1, r, y, l.out, true, self.lora_scale);
        }
    }
    /// The same from the 8-bit weights when they are there: only to answer, never to learn.
    fn lin8(&self, fast: Option<&Vec<Option<Q8>>>, l: &Lin, x: &[f32], n: usize, y: &mut Vec<f32>, u: &mut Vec<f32>, x8: &mut X8) {
        let Some(q) = fast.and_then(|f| f[l.w].as_ref()) else { return self.lin_fwd(l, x, n, y, false, u) }; ensure(y, n * l.out); q.mul(x, n, y, x8);
        if let Some(b) = l.b { let b = &self.p[b]; for i in 0..n { for j in 0..l.out { y[i * l.out + j] += b[j] } } }
        if let (Some(a), Some(bm), true) = (l.la, l.lb, self.lora_on) {
            let r = self.lora_r; ensure(u, n * r); gemm(n, r, l.inp, x, l.inp, 1, &self.p[a], 1, l.inp, u, r, false, 1.0); gemm(n, l.out, r, u, r, 1, &self.p[bm], 1, r, y, l.out, true, self.lora_scale);
        }
    }
    /// dx (+)= dy W (+ LoRA path); accumulates weight / bias / LoRA grads when trainable.
    fn lin_bwd(&self, l: &Lin, x: &[f32], dy: &[f32], n: usize, dx: &mut Vec<f32>, acc: bool, u: &[f32], g: &mut Grads, du: &mut Vec<f32>) {
        let _p = prof::g(10);
        ensure(dx, n * l.inp);
        match self.afar(l.w) { Some(b) => b.back(l.w, dy, n, l.inp, l.out, dx, acc), None => gemm(n, l.inp, l.out, dy, l.out, 1, &self.p[l.w], l.inp, 1, dx, l.inp, acc, 1.0) }
        if self.train[l.w] { gemm(l.out, l.inp, n, dy, 1, l.out, x, l.inp, 1, &mut g.g[l.w], l.inp, true, 1.0); }
        if let Some(b) = l.b { if self.train[b] { let gb = &mut g.g[b]; for i in 0..n { for j in 0..l.out { gb[j] += dy[i * l.out + j] } } } }
        if let (Some(a), Some(bm), true) = (l.la, l.lb, self.lora_on) {
            let (r, s) = (self.lora_r, self.lora_scale); ensure(du, n * r);
            if self.train[bm] { gemm(l.out, r, n, dy, 1, l.out, u, r, 1, &mut g.g[bm], r, true, s); }
            gemm(n, r, l.out, dy, l.out, 1, &self.p[bm], r, 1, du, r, false, s);
            if self.train[a] { gemm(r, l.inp, n, du, 1, r, x, l.inp, 1, &mut g.g[a], l.inp, true, 1.0); }
            gemm(n, l.inp, r, du, r, 1, &self.p[a], l.inp, 1, dx, l.inp, true, 1.0);
        }
    }

    /// `win`: how many of the last tokens each one sees, itself included (0: all of them).
    fn attn_fwd(&self, win: usize, c: &mut Lc, b: usize, t: usize) {
        let _p = prof::g(1);
        let cfg = &self.cfg; let (hd, nh, rep) = (cfg.head_dim, cfg.heads, cfg.heads / cfg.kv_heads);
        let (qd, kd) = (cfg.qdim(), cfg.kdim()); let n = b * t; let sc = cfg.attn_scale();
        ensure(&mut c.o, n * qd); ensure(&mut c.lse, b * nh * t);
        let (q, k, v) = (&c.q, &c.k, &c.v); let (po, pl) = (SPtr(c.o.as_mut_ptr()), SPtr(c.lse.as_mut_ptr()));
        pfor(b * nh, |task| {
            let (bi, h) = (task / nh, task % nh); let g = h / rep;
            with_scratch(t * t, |s, _| {
            for i0 in (0..t).step_by(BLK) { let i1 = (i0 + BLK).min(t);
                gemm_st(i1 - i0, i1, hd, &q[(bi * t + i0) * qd + h * hd..], qd, 1, &k[bi * t * kd + g * hd..], 1, kd, &mut s[i0 * t..], t, false, sc); }
            let lse = unsafe { pl.slice(task * t, t) };
            for i in 0..t {
                let row = &mut s[i * t..i * t + t]; let lo = first_seen(i, win); let mx = vmax(&row[lo..=i]);
                let z = exp_sub_sum(&mut row[lo..=i], mx);
                let iz = 1.0 / z; for x in row[lo..=i].iter_mut() { *x *= iz } row[..lo].fill(0.0); row[i + 1..].fill(0.0);
                lse[i] = mx + z.ln();
            }
            for i0 in (0..t).step_by(BLK) { let i1 = (i0 + BLK).min(t);
                let o = unsafe { po.slice((bi * t + i0) * qd + h * hd, (i1 - i0 - 1) * qd + hd) };
                gemm_st(i1 - i0, hd, i1, &s[i0 * t..], t, 1, &v[bi * t * kd + g * hd..], kd, 1, o, qd, false, 1.0); }
            });
        });
    }
    fn attn_bwd(&self, win: usize, c: &Lc, dout: &[f32], bw_dq: &mut Vec<f32>, bw_dk: &mut Vec<f32>, bw_dv: &mut Vec<f32>, b: usize, t: usize) {
        let _p = prof::g(2);
        let cfg = &self.cfg; let (hd, nh, nkv, rep) = (cfg.head_dim, cfg.heads, cfg.kv_heads, cfg.heads / cfg.kv_heads);
        let (qd, kd) = (cfg.qdim(), cfg.kdim()); let n = b * t; let sc = cfg.attn_scale();
        ensure(bw_dq, n * qd); ensure(bw_dk, n * kd); ensure(bw_dv, n * kd);
        bw_dk[..n * kd].fill(0.0); bw_dv[..n * kd].fill(0.0);
        let (q, k, v, o, lse) = (&c.q, &c.k, &c.v, &c.o, &c.lse);
        let (pq, pk, pv) = (SPtr(bw_dq.as_mut_ptr()), SPtr(bw_dk.as_mut_ptr()), SPtr(bw_dv.as_mut_ptr()));
        pfor(b * nkv, |task| {
            let (bi, g) = (task / nkv, task % nkv);
            with_scratch(t * t, |p, dp| {
            let kk = &k[bi * t * kd + g * hd..]; let vv = &v[bi * t * kd + g * hd..];
            let dk = unsafe { pk.slice(bi * t * kd + g * hd, (t - 1) * kd + hd) };
            let dv = unsafe { pv.slice(bi * t * kd + g * hd, (t - 1) * kd + hd) };
            for h in g * rep..(g + 1) * rep {
                let qq = &q[bi * t * qd + h * hd..]; let oo = &o[bi * t * qd + h * hd..]; let dd = &dout[bi * t * qd + h * hd..];
                let ls = &lse[(bi * nh + h) * t..(bi * nh + h) * t + t];
                for i0 in (0..t).step_by(BLK) { let i1 = (i0 + BLK).min(t);
                    gemm_st(i1 - i0, i1, hd, &qq[i0 * qd..], qd, 1, kk, 1, kd, &mut p[i0 * t..], t, false, sc);
                    gemm_st(i1 - i0, i1, hd, &dd[i0 * qd..], qd, 1, vv, 1, kd, &mut dp[i0 * t..], t, false, 1.0); }
                for i in 0..t {
                    let di = vdot(&dd[i * qd..i * qd + hd], &oo[i * qd..i * qd + hd]); let l = ls[i];
                    let (pr, dr) = (&mut p[i * t..i * t + t], &mut dp[i * t..i * t + t]);
                    let lo = first_seen(i, win); for j in lo..=i { let pij = fexp(pr[j] - l); pr[j] = pij; dr[j] = pij * (dr[j] - di); }
                    pr[..lo].fill(0.0); dr[..lo].fill(0.0); pr[i + 1..].fill(0.0); dr[i + 1..].fill(0.0);
                }
                let dq = unsafe { pq.slice(bi * t * qd + h * hd, (t - 1) * qd + hd) };
                for i0 in (0..t).step_by(BLK) { let i1 = (i0 + BLK).min(t);
                    // dQ rows i0..i1 use keys 0..i1
                    gemm_st(i1 - i0, hd, i1, &dp[i0 * t..], t, 1, kk, kd, 1, &mut dq[i0 * qd..], qd, false, sc);
                    // dK, dV rows j0..j1 get contributions from queries j0..t
                    let (j0, j1) = (i0, i1);
                    gemm_st(j1 - j0, hd, t - j0, &dp[j0 * t + j0..], 1, t, &qq[j0 * qd..], qd, 1, &mut dk[j0 * kd..], kd, true, sc);
                    gemm_st(j1 - j0, hd, t - j0, &p[j0 * t + j0..], 1, t, &dd[j0 * qd..], qd, 1, &mut dv[j0 * kd..], kd, true, 1.0); }
            }
            });
        });
    }

    /// Qwen3 normalizes every head's queries and keys before the rotary embedding.
    fn qk_fwd(&self, ly: &Layer, c: &mut Lc, n: usize) {
        let (hd, eps) = (self.cfg.head_dim, self.cfg.eps);
        if let Some(w) = ly.qn { std::mem::swap(&mut c.q, &mut c.qr); rms_fwd(&c.qr, &self.p[w], n * self.cfg.heads, hd, eps, &mut c.qxh, &mut c.qrs, &mut c.q) }
        if let Some(w) = ly.kn { std::mem::swap(&mut c.k, &mut c.kr); rms_fwd(&c.kr, &self.p[w], n * self.cfg.kv_heads, hd, eps, &mut c.kxh, &mut c.krs, &mut c.k) }
    }
    /// x += what attention gives back (normalized first in Gemma 3).
    fn attn_out(&self, ly: &Layer, c: &mut Lc, n: usize, x: &mut Vec<f32>) {
        let Some(w) = ly.pa else { return self.lin_fwd(&ly.o, &c.o, n, x, true, &mut c.uo) }; let d = self.cfg.dim;
        self.lin_fwd(&ly.o, &c.o, n, &mut c.ao, false, &mut c.uo); rms_fwd(&c.ao, &self.p[w], n, d, self.cfg.eps, &mut c.axh, &mut c.ars, &mut c.py); add_into(x, &c.py, n * d);
    }
    fn mlp_out(&self, ly: &Layer, c: &mut Lc, n: usize, x: &mut Vec<f32>) {
        let Some(w) = ly.pf else { return self.lin_fwd(&ly.d, &c.s, n, x, true, &mut c.ud) }; let d = self.cfg.dim;
        self.lin_fwd(&ly.d, &c.s, n, &mut c.fo, false, &mut c.ud); rms_fwd(&c.fo, &self.p[w], n, d, self.cfg.eps, &mut c.fxh, &mut c.frs, &mut c.py); add_into(x, &c.py, n * d);
    }
    /// How hard a text that starts to repeat itself is held back, unless somebody says it: small models go round in circles, a large one does not, and would only
    /// find an odd word for the one that is refused to it.
    pub fn held_back(&self) -> f32 { if self.cfg.moe.is_some() { 1.0 } else { 1.1 } }
    /// The small weights of a layer with linear attention, ready to use.
    pub(crate) fn small<'a>(&'a self, w: &Net, fade: &'a mut Vec<f32>) -> delta::Small<'a> {
        fade.clear(); fade.extend(self.p[w.fade].iter().map(|x| if self.gguf { *x } else { -x.exp() })); delta::Small { conv: &self.p[w.conv], dt: &self.p[w.dt], fade, norm: &self.p[w.norm], tiled: self.gguf, eps: self.cfg.eps }
    }
    /// Which experts each token goes to, and the share of each: `used` of them for each of the `n` rows of `y`, in the order of their numbers.
    pub(crate) fn route(&self, m: &Moe, w: &[f32], y: &[f32], n: usize) -> Vec<(u32, f32)> {
        let (d, e) = (self.cfg.dim, m.experts); let mut lg = vec![0f32; n * e]; let mut out = vec![(0u32, 0f32); n * m.used]; let pl = SPtr(lg.as_mut_ptr()); let po = out.as_mut_ptr() as usize;
        let one = |i: usize| {
            // SAFETY: each token has its own place
            let (l, o) = unsafe { (pl.slice(i * e, e), std::slice::from_raw_parts_mut((po as *mut (u32, f32)).add(i * m.used), m.used)) }; let y = &y[i * d..i * d + d];
            for (k, l) in l.iter_mut().enumerate() { *l = vdot(y, &w[k * d..k * d + d]) } let mx = vmax(l); let z = exp_sub_sum(l, mx); let mut best: Vec<u32> = (0..e as u32).collect();
            if m.used < e { best.select_nth_unstable_by(m.used - 1, |a, b| l[*b as usize].total_cmp(&l[*a as usize]).then(a.cmp(b))); } best.truncate(m.used); best.sort_unstable();
            let z = if m.norm { best.iter().map(|&k| l[k as usize]).sum() } else { z }; for (o, k) in o.iter_mut().zip(best) { *o = (k, l[k as usize] / z) }
        };
        if n * e * d < 1 << 19 { for i in 0..n { one(i) } } else { prows(n, 4, |a, b| for i in a..b { one(i) }) } out
    }
    /// x += what the experts say of each of the `n` rows of `y`.
    fn moe_fwd(&self, m: &Moe, fast: Option<&Vec<Option<Q8>>>, ly: &Layer, y: &[f32], n: usize, x: &mut [f32], x8: &mut X8) {
        let (d, f) = (self.cfg.dim, m.ffn); let to = self.route(m, &self.p[ly.moe.unwrap()], y, n);
        let (mut a, mut gt, mut up, mut s, mut sg, mut o) = (vec![], vec![], vec![], vec![], vec![], vec![]);
        let mut mul = |l: &Lin, e: usize, a: &[f32], n: usize, y: &mut Vec<f32>| { ensure(y, n * l.out); match fast.and_then(|q| q[l.w].as_ref()) { Some(q) => q.mul_at(e * l.out, l.out, a, n, y, x8), None => gemm(n, l.out, l.inp, a, l.inp, 1, &self.p[l.w][e * l.out * l.inp..], 1, l.inp, y, l.out, false, 1.0) } };
        for e in 0..m.experts {
            let who: Vec<(usize, f32)> = to.iter().enumerate().filter(|(_, t)| t.0 as usize == e).map(|(k, t)| (k / m.used, t.1)).collect(); let k = who.len(); if k == 0 { continue }
            a.clear(); for (i, _) in &who { a.extend_from_slice(&y[i * d..i * d + d]) } mul(&ly.g, e, &a, k, &mut gt); mul(&ly.u, e, &a, k, &mut up); swiglu_fwd(&gt, &up, k * f, false, &mut s, &mut sg); mul(&ly.d, e, &s, k, &mut o);
            for (r, (i, p)) in who.iter().enumerate() { for (x, o) in x[i * d..i * d + d].iter_mut().zip(&o[r * d..r * d + d]) { *x += p * o } }
        }
        if let Some(e) = &ly.shared { let f = e.g.out; mul(&e.g, 0, y, n, &mut gt); mul(&e.u, 0, y, n, &mut up); swiglu_fwd(&gt, &up, n * f, false, &mut s, &mut sg); mul(&e.d, 0, &s, n, &mut o); for i in 0..n { let p = fsigmoid(vdot(&y[i * d..i * d + d], &self.p[e.on])); for (x, o) in x[i * d..i * d + d].iter_mut().zip(&o[i * d..i * d + d]) { *x += p * o } } }
    }
    /// The gradient that goes back through the experts of layer `li`, and through how much each token listens to each of them. The experts themselves stay as they are.
    fn moe_bwd(&self, m: &Moe, li: usize, y: &[f32], dx: &[f32], n: usize, dy: &mut [f32]) {
        let ly = &self.layers[li]; let (d, f, used) = (self.cfg.dim, m.ffn, m.used); let w = &self.p[ly.moe.unwrap()]; let to = self.route(m, w, y, n); let mut of = vec![vec![]; m.experts]; for (k, t) in to.iter().enumerate() { of[t.0 as usize].push(k as u32) }
        let (mut da, mut c) = (vec![0f32; to.len() * d], vec![0f32; to.len()]); let (pa, pc) = (SPtr(da.as_mut_ptr()), SPtr(c.as_mut_ptr()));
        // `go(k, x, n)`: matrix `k` of the expert for `n` rows; `back(k, dy, n)`: the way back
        let one = |e: usize, go: &dyn Fn(usize, &[f32], usize) -> Vec<f32>, back: &dyn Fn(usize, &[f32], usize) -> Vec<f32>| {
            let who = &of[e]; let k = who.len(); let (mut a, mut out) = (Vec::with_capacity(k * d), Vec::with_capacity(k * d)); for &s in who { let i = s as usize / used; a.extend_from_slice(&y[i * d..i * d + d]); out.extend(dx[i * d..i * d + d].iter().map(|x| x * to[s as usize].1)) }
            let (gt, up) = (go(0, &a, k), go(1, &a, k)); let sg: Vec<f32> = gt.iter().map(|g| fsigmoid(*g)).collect(); let s: Vec<f32> = (0..k * f).map(|i| gt[i] * sg[i] * up[i]).collect(); let o = go(2, &s, k); let ds = back(2, &out, k);
            let dg: Vec<f32> = (0..k * f).map(|i| ds[i] * up[i] * sg[i] * (1.0 + gt[i] * (1.0 - sg[i]))).collect(); let du: Vec<f32> = (0..k * f).map(|i| ds[i] * gt[i] * sg[i]).collect(); let (g, u) = (back(0, &dg, k), back(1, &du, k));
            // SAFETY: each place of each token belongs to one expert
            for (r, &s) in who.iter().enumerate() { let (s, i) = (s as usize, s as usize / used); let o_ = &o[r * d..r * d + d]; unsafe { *pc.p().add(s) = vdot(&dx[i * d..i * d + d], o_); for ((t, a), b) in pa.slice(s * d, d).iter_mut().zip(&g[r * d..]).zip(&u[r * d..]) { *t = a + b } } }
        };
        let some: Vec<usize> = (0..m.experts).filter(|e| !of[*e].is_empty()).collect(); let size = |k: usize| if k == 2 { (d, f) } else { (f, d) };
        match self.afar(ly.g.w) {
            Some(b) => b.visit(self, m, li, &some, &|e, mats| { let kind = b.kind(); one(e, &|k, x, n| crate::learn::go(kind, &mats[k], x, n, size(k).1), &|k, y, n| crate::learn::back(&mats[k], y, n, size(k).1)) }),
            None => pfor(some.len(), |s| { let e = some[s]; let at = |k: usize| { let l = [&ly.g, &ly.u, &ly.d][k]; &self.p[l.w][e * l.out * l.inp..(e + 1) * l.out * l.inp] };
                one(e, &|k, x, n| { let (o, i) = size(k); let mut y = vec![0f32; n * o]; gemm_st(n, o, i, x, i, 1, at(k), 1, i, &mut y, o, false, 1.0); y }, &|k, y, n| { let (o, i) = size(k); let mut x = vec![0f32; n * i]; gemm_st(n, i, o, y, o, 1, at(k), i, 1, &mut x, i, false, 1.0); x }) }),
        }
        let py = SPtr(dy.as_mut_ptr()); prows(n, 8, |a, b| for i in a..b { let t = unsafe { py.slice(i * d, d) }; t.fill(0.0); let s = i * used..(i + 1) * used; let mean: f32 = s.clone().map(|s| to[s].1 * c[s]).sum();
            for s in s { let (e, p) = (to[s].0 as usize, to[s].1); let l = p * (c[s] - mean); for ((t, a), w) in t.iter_mut().zip(&da[s * d..s * d + d]).zip(&w[e * d..e * d + d]) { *t += a + l * w } } });
    }
    fn layer_fwd(&self, li: usize, x: &mut Vec<f32>, b: usize, t: usize, c: &mut Lc) {
        let cfg = &self.cfg; let (d, n) = (cfg.dim, b * t); let ly = &self.layers[li]; assert!(cfg.net.is_none(), "linear attention only answers, from its GGUF file");
        rms_fwd(x, &self.p[ly.n1], n, d, cfg.eps, &mut c.xh1, &mut c.rs1, &mut c.y1);
        self.lin_fwd(&ly.q, &c.y1, n, &mut c.q, false, &mut c.uq);
        self.lin_fwd(&ly.k, &c.y1, n, &mut c.k, false, &mut c.uk);
        self.lin_fwd(&ly.v, &c.y1, n, &mut c.v, false, &mut c.uv);
        self.qk_fwd(ly, c, n);
        let win = cfg.window(li);
        self.rope(win > 0, &mut c.q[..n * cfg.qdim()], n, t, cfg.heads, 0, false);
        self.rope(win > 0, &mut c.k[..n * cfg.kdim()], n, t, cfg.kv_heads, 0, false);
        self.attn_fwd(win, c, b, t);
        self.attn_out(ly, c, n, x);
        rms_fwd(x, &self.p[ly.n2], n, d, cfg.eps, &mut c.xh2, &mut c.rs2, &mut c.y2);
        if let Some(m) = cfg.experts(li) { return match self.afar(ly.g.w) { Some(b) => b.say(self, m, li, &c.y2[..n * d], n, x), None => self.moe_fwd(m, None, ly, &c.y2, n, x, &mut X8::default()) } }
        self.lin_fwd(&ly.g, &c.y2, n, &mut c.gt, false, &mut c.ug);
        self.lin_fwd(&ly.u, &c.y2, n, &mut c.up, false, &mut c.uu);
        swiglu_fwd(&c.gt, &c.up, n * cfg.ffn, cfg.gemma.is_some(), &mut c.s, &mut c.sg);
        self.mlp_out(ly, c, n, x);
    }
    fn layer_bwd(&self, li: usize, dx: &mut Vec<f32>, b: usize, t: usize, c: &Lc, bw: &mut Bw, g: &mut Grads) {
        let cfg = &self.cfg; let (d, n, f) = (cfg.dim, b * t, cfg.ffn); let ly = &self.layers[li];
        // gradient through a norm on the way out of a block, or straight from the residual
        let out = |w: Option<usize>, xh: &[f32], rs: &[f32], dx: &[f32], dp: &mut Vec<f32>, g: &mut Grads| if let Some(w) = w { ensure(dp, n * d); dp[..n * d].fill(0.0); rms_bwd(xh, rs, &self.p[w], dx, n, d, dp, &mut g.g[w]) };
        if let Some(m) = cfg.experts(li) { ensure(&mut bw.dyn_, n * d); self.moe_bwd(m, li, &c.y2, dx, n, &mut bw.dyn_) } else {
        out(ly.pf, &c.fxh, &c.frs, dx, &mut bw.dp, g);
        self.lin_bwd(&ly.d, &c.s, if ly.pf.is_some() { &bw.dp } else { dx }, n, &mut bw.ds, false, &c.ud, g, &mut bw.du);
        ensure(&mut bw.dgt, n * f); ensure(&mut bw.dup, n * f);
        { let (pg, pu) = (SPtr(bw.dgt.as_mut_ptr()), SPtr(bw.dup.as_mut_ptr())); let (ds, gt, up, sgv) = (&bw.ds, &c.gt, &c.up, &c.sg);
          prows(n * f, 8192, |a, b| { let (dg, du) = unsafe { (pg.slice(a, b - a), pu.slice(a, b - a)) };
            if cfg.gemma.is_some() { for i in a..b { let (gv, sg) = (gt[i], sgv[i]); dg[i - a] = ds[i] * up[i] * sg * (1.0 + gv * (1.0 - sg) * dgz(gv)); du[i - a] = ds[i] * gv * sg; } }
            else { for i in a..b { let (gv, sg) = (gt[i], sgv[i]); dg[i - a] = ds[i] * up[i] * sg * (1.0 + gv * (1.0 - sg)); du[i - a] = ds[i] * gv * sg; } } }); }
        self.lin_bwd(&ly.g, &c.y2, &bw.dgt, n, &mut bw.dyn_, false, &c.ug, g, &mut bw.du);
        self.lin_bwd(&ly.u, &c.y2, &bw.dup, n, &mut bw.dyn_, true, &c.uu, g, &mut bw.du); }
        rms_bwd(&c.xh2, &c.rs2, &self.p[ly.n2], &bw.dyn_, n, d, dx, &mut g.g[ly.n2]);
        out(ly.pa, &c.axh, &c.ars, dx, &mut bw.dp, g); let win = cfg.window(li);
        self.lin_bwd(&ly.o, &c.o, if ly.pa.is_some() { &bw.dp } else { dx }, n, &mut bw.do_, false, &c.uo, g, &mut bw.du);
        self.attn_bwd(win, c, &bw.do_, &mut bw.dq, &mut bw.dk, &mut bw.dv, b, t);
        self.rope(win > 0, &mut bw.dq[..n * cfg.qdim()], n, t, cfg.heads, 0, true);
        self.rope(win > 0, &mut bw.dk[..n * cfg.kdim()], n, t, cfg.kv_heads, 0, true);
        for (w, xh, rs, dv, nh) in [(ly.qn, &c.qxh, &c.qrs, &mut bw.dq, cfg.heads), (ly.kn, &c.kxh, &c.krs, &mut bw.dk, cfg.kv_heads)] {
            if let Some(w) = w {
                let hd = cfg.head_dim; let m = n * nh * hd; ensure(&mut bw.dn, m); bw.dn[..m].fill(0.0);
                rms_bwd(xh, rs, &self.p[w], dv, n * nh, hd, &mut bw.dn, &mut g.g[w]); std::mem::swap(dv, &mut bw.dn);
            }
        }
        self.lin_bwd(&ly.q, &c.y1, &bw.dq, n, &mut bw.dyn_, false, &c.uq, g, &mut bw.du);
        self.lin_bwd(&ly.k, &c.y1, &bw.dk, n, &mut bw.dyn_, true, &c.uk, g, &mut bw.du);
        self.lin_bwd(&ly.v, &c.y1, &bw.dv, n, &mut bw.dyn_, true, &c.uv, g, &mut bw.du);
        rms_bwd(&c.xh1, &c.rs1, &self.p[ly.n1], &bw.dyn_, n, d, dx, &mut g.g[ly.n1]);
    }

    /// How much each word fits after `n` rows.
    fn words(&self, y: &[f32], n: usize, o: &mut [f32]) { let (d, v, hw) = (self.cfg.dim, self.cfg.vocab, self.head_w()); match self.afar(hw) { Some(b) => b.times(hw, y, n, d, v, o, false), None => gemm(n, v, d, y, d, 1, &self.p[hw], 1, d, o, v, false, 1.0) } }
    fn head_w(&self) -> usize { self.head.unwrap_or(self.embed) }

    /// Final norm + cross-entropy, chunked over rows so logits never fill memory.
    /// Returns (sum of token losses, count). With `g`, writes dL/dx into ws.dx (mean over count).
    fn head_loss(&self, x: &[f32], tgt: &[i32], n: usize, ws: &mut Ws, mut g: Option<&mut Grads>) -> (f64, usize) {
        let _p = prof::g(6);
        let (d, v) = (self.cfg.dim, self.cfg.vocab); let hw = self.head_w();
        rms_fwd(x, &self.p[self.norm], n, d, self.cfg.eps, &mut ws.hxh, &mut ws.hrs, &mut ws.hy);
        let cnt = tgt[..n].iter().filter(|&&x| x >= 0).count(); let inv = 1.0 / cnt.max(1) as f32;
        if g.is_some() { ensure(&mut ws.hdy, n * d); }
        // only the places with a target need the vocabulary: gather them, and put their gradients back at the end
        let at: Vec<usize> = if cnt < n { (0..n).filter(|&i| tgt[i] >= 0).collect() } else { vec![] }; let (all, n) = (n, cnt);
        let some: Vec<i32>; let tgt = if at.is_empty() { tgt } else { some = at.iter().map(|&i| tgt[i]).collect(); for (k, &i) in at.iter().enumerate() { ws.hy.copy_within(i * d..i * d + d, k * d) } &some[..] };
        let ch = std::env::var("PYTHIA_CH").ok().and_then(|x| x.parse().ok()).unwrap_or(((16 << 20) / v).clamp(16, 256)).min(n.max(1)); // at most 64 MB of logits at a time
        ensure(&mut ws.logits, ch * v);
        let mut total = 0f64; let mut r0 = 0;
        while r0 < n {
            let cn = (n - r0).min(ch);
            self.words(&ws.hy[r0 * d..(r0 + cn) * d], cn, &mut ws.logits);
            let pl = SPtr(ws.logits.as_mut_ptr()); let back = g.is_some();
            let mut part = vec![0f64; cn]; let pp = part.as_mut_ptr() as usize;
            pfor(cn, |i| {
                let row = unsafe { pl.slice(i * v, v) }; let tg = tgt[r0 + i];
                if tg < 0 { row.fill(0.0); return; }
                let mx = vmax(row); let z = exp_sub_sum(row, mx) as f64;
                let p_t = row[tg as usize] as f64 / z;
                unsafe { *(pp as *mut f64).add(i) = -(p_t.max(1e-300)).ln() };
                if back { let s = inv / z as f32; for x in row.iter_mut() { *x *= s } row[tg as usize] -= inv; }
            });
            total += part.iter().sum::<f64>();
            if let Some(gr) = g.as_deref_mut() {
                match self.afar(hw) { Some(b) => b.back(hw, &ws.logits, cn, d, v, &mut ws.hdy[r0 * d..], false), None => gemm(cn, d, v, &ws.logits, v, 1, &self.p[hw], d, 1, &mut ws.hdy[r0 * d..], d, false, 1.0) }
                if self.train[hw] { gemm(v, d, cn, &ws.logits, 1, v, &ws.hy[r0 * d..], d, 1, &mut gr.g[hw], d, true, 1.0); }
            }
            r0 += cn;
        }
        if let Some(gr) = g {
            let n = all; if cnt < n { for k in (0..at.len()).rev() { ws.hdy.copy_within(k * d..k * d + d, at[k] * d) } let mut k = 0; for i in 0..n { if k < at.len() && at[k] == i { k += 1 } else { ws.hdy[i * d..i * d + d].fill(0.0) } } }
            ensure(&mut ws.dx, n * d); ws.dx[..n * d].fill(0.0);
            let (xh, rs, dy) = (std::mem::take(&mut ws.hxh), std::mem::take(&mut ws.hrs), std::mem::take(&mut ws.hdy));
            rms_bwd(&xh, &rs, &self.p[self.norm], &dy, n, d, &mut ws.dx, &mut gr.g[self.norm]);
            ws.hxh = xh; ws.hrs = rs; ws.hdy = dy;
        }
        (total, cnt)
    }

    fn embed_rows(&self, ids: &[u32], out: &mut [f32]) {
        let d = self.cfg.dim; let e = &self.p[self.embed];
        for (i, &id) in ids.iter().enumerate() { let o = &mut out[i * d..i * d + d]; match self.afar(self.embed) { Some(b) => b.row(self.embed, id as usize, o), None => o.copy_from_slice(&e[id as usize * d..id as usize * d + d]) } }
        let s = self.cfg.embed_scale(); if s != 1.0 { for x in &mut out[..ids.len() * d] { *x *= s } }
    }

    /// Loss over b sequences of length t (targets < 0 are ignored). With `g`, accumulates gradients
    /// of the mean loss. Returns (sum of losses, number of target tokens).
    pub fn forward_backward(&self, ids: &[u32], tgt: &[i32], b: usize, t: usize, ws: &mut Ws, g: Option<&mut Grads>) -> (f64, usize) { self.pass(ids, None, tgt, b, t, ws, g) }

    /// What `b` texts of length `t` look like on their way into layer `from`. Training the layers from there on
    /// (`upper`) needs this once, however many steps it takes.
    pub fn lower(&self, ids: &[u32], b: usize, t: usize, from: usize, ws: &mut Ws) -> Vec<f32> {
        let nd = b * t * self.cfg.dim; let mut x = vec![0f32; nd]; self.embed_rows(&ids[..b * t], &mut x);
        for l in 0..from { self.layer_fwd(l, &mut x, b, t, &mut ws.lc) } x
    }
    /// The same as `forward_backward` for a model whose layers under `from` are frozen; `h` comes from `lower`.
    pub fn upper(&self, h: &[f32], from: usize, tgt: &[i32], b: usize, t: usize, ws: &mut Ws, g: Option<&mut Grads>) -> (f64, usize) { self.pass(&[], Some((from, h)), tgt, b, t, ws, g) }

    /// The loss of a choice between two words.
    fn head_two(&self, x: &[f32], tgt: &[i32], n: usize, two: [u32; 2], ws: &mut Ws, g: Option<&mut Grads>) -> (f64, usize) {
        let d = self.cfg.dim; rms_fwd(x, &self.p[self.norm], n, d, self.cfg.eps, &mut ws.hxh, &mut ws.hrs, &mut ws.hy); let e = &self.p[self.head_w()]; let w = two.map(|t| &e[t as usize * d..t as usize * d + d]); let back = g.is_some(); if back { ensure(&mut ws.hdy, n * d) } let mut sum = 0f64;
        for i in 0..n { let y = &ws.hy[i * d..i * d + d]; let first = tgt[i] == two[0] as i32; let z = vdot(y, w[0]) - vdot(y, w[1]); let p = 1.0 / (1.0 + (-z).exp()); sum -= (if first { p } else { 1.0 - p }).max(1e-30).ln() as f64; if back { let k = (p - if first { 1.0 } else { 0.0 }) / n as f32; for (o, (a, b)) in ws.hdy[i * d..i * d + d].iter_mut().zip(w[0].iter().zip(w[1])) { *o = k * (a - b) } } }
        if let Some(g) = g { ensure(&mut ws.dx, n * d); ws.dx[..n * d].fill(0.0); rms_bwd(&ws.hxh, &ws.hrs, &self.p[self.norm], &ws.hdy, n, d, &mut ws.dx, &mut g.g[self.norm]) } (sum, n)
    }
    /// Can the last layer learn through `tail`? Only plain Llama layers, for now.
    pub fn has_tail(&self) -> bool { if self.cfg.moe.is_some() || self.p[self.head_w()].is_empty() { return false } let l = &self.layers[self.cfg.layers - 1]; l.qn.is_none() && l.kn.is_none() && l.pa.is_none() && l.pf.is_none() && self.cfg.window(self.cfg.layers - 1) == 0 && self.cfg.gemma.is_none() }
    /// Teach the last layer one token at the end of each text. Nobody reads what this layer says about the tokens before
    /// it, so they are only looked at, never worked out: a step costs a small part of one through `upper`.
    /// `h`: the texts on their way into the last layer, one after the other without padding; `len`: their lengths.
    /// `two`: choose between these two words alone, instead of the whole vocabulary.
    pub fn tail(&self, h: &[f32], len: &[usize], tgt: &[i32], two: Option<[u32; 2]>, ws: &mut Ws, mut g: Option<&mut Grads>) -> (f64, usize) {
        assert!(self.has_tail()); let cfg = &self.cfg; let ly = &self.layers[cfg.layers - 1]; let (d, m, n, f) = (cfg.dim, len.len(), len.iter().sum::<usize>(), cfg.ffn); let (hd, nh, rep, qd, kd, sc) = (cfg.head_dim, cfg.heads, cfg.heads / cfg.kv_heads, cfg.qdim(), cfg.kdim(), cfg.attn_scale());
        let at: Vec<usize> = len.iter().scan(0, |a, &l| { let s = *a; *a += l; Some(s) }).collect(); let mut lc = std::mem::take(&mut ws.lc); let c = &mut lc; let mut x = std::mem::take(&mut ws.x); ensure(&mut x, m * d); let mut last = vec![0f32; m * d];
        rms_fwd(h, &self.p[ly.n1], n, d, cfg.eps, &mut c.xh1, &mut c.rs1, &mut c.y1);
        for r in 0..m { let e = at[r] + len[r] - 1; last[r * d..r * d + d].copy_from_slice(&c.y1[e * d..e * d + d]); x[r * d..r * d + d].copy_from_slice(&h[e * d..e * d + d]) }
        self.lin_fwd(&ly.q, &last, m, &mut c.q, false, &mut c.uq); self.lin_fwd(&ly.k, &c.y1, n, &mut c.k, false, &mut c.uk); self.lin_fwd(&ly.v, &c.y1, n, &mut c.v, false, &mut c.uv);
        for r in 0..m { self.rope(false, &mut c.k[at[r] * kd..(at[r] + len[r]) * kd], len[r], len[r], cfg.kv_heads, 0, false); self.rope(false, &mut c.q[r * qd..r * qd + qd], 1, 1, nh, len[r] - 1, false) }
        ensure(&mut c.o, m * qd); c.o[..m * qd].fill(0.0); let mut pr = vec![0f32; n * nh]; // how much each last token looks at each token of its text
        for r in 0..m { for q in 0..nh { let (a, l) = (at[r], len[r]); let p = &mut pr[a * nh + q * l..a * nh + q * l + l]; let qq = &c.q[r * qd + q * hd..r * qd + q * hd + hd]; let kv = |j: usize| (a + j) * kd + q / rep * hd;
            for j in 0..l { p[j] = vdot(qq, &c.k[kv(j)..kv(j) + hd]) * sc } let mx = vmax(p); let iz = 1.0 / exp_sub_sum(p, mx); let o = &mut c.o[r * qd + q * hd..r * qd + q * hd + hd]; for j in 0..l { p[j] *= iz; let w = p[j]; for (o, v) in o.iter_mut().zip(&c.v[kv(j)..kv(j) + hd]) { *o += w * v } } } }
        self.attn_out(ly, c, m, &mut x); rms_fwd(&x, &self.p[ly.n2], m, d, cfg.eps, &mut c.xh2, &mut c.rs2, &mut c.y2); self.lin_fwd(&ly.g, &c.y2, m, &mut c.gt, false, &mut c.ug); self.lin_fwd(&ly.u, &c.y2, m, &mut c.up, false, &mut c.uu); swiglu_fwd(&c.gt, &c.up, m * f, false, &mut c.s, &mut c.sg); self.mlp_out(ly, c, m, &mut x);
        let out = match two { Some(t) => self.head_two(&x, tgt, m, t, ws, g.as_deref_mut()), None => self.head_loss(&x, tgt, m, ws, g.as_deref_mut()) };
        if let Some(g) = g {
            let mut dx = std::mem::take(&mut ws.dx); let mut bw = std::mem::take(&mut ws.bw); let b = &mut bw;
            self.lin_bwd(&ly.d, &c.s, &dx, m, &mut b.ds, false, &c.ud, g, &mut b.du); ensure(&mut b.dgt, m * f); ensure(&mut b.dup, m * f);
            for i in 0..m * f { let (gv, sg) = (c.gt[i], c.sg[i]); b.dgt[i] = b.ds[i] * c.up[i] * sg * (1.0 + gv * (1.0 - sg)); b.dup[i] = b.ds[i] * gv * sg }
            self.lin_bwd(&ly.g, &c.y2, &b.dgt, m, &mut b.dyn_, false, &c.ug, g, &mut b.du); self.lin_bwd(&ly.u, &c.y2, &b.dup, m, &mut b.dyn_, true, &c.uu, g, &mut b.du); rms_bwd(&c.xh2, &c.rs2, &self.p[ly.n2], &b.dyn_, m, d, &mut dx, &mut g.g[ly.n2]);
            self.lin_bwd(&ly.o, &c.o, &dx, m, &mut b.do_, false, &c.uo, g, &mut b.du); for (v, k) in [(&mut b.dq, m * qd), (&mut b.dk, n * kd), (&mut b.dv, n * kd)] { ensure(v, k); v[..k].fill(0.0) }
            for r in 0..m { for q in 0..nh { let (a, l) = (at[r], len[r]); let p = &pr[a * nh + q * l..a * nh + q * l + l]; let w = r * qd + q * hd..r * qd + q * hd + hd; let (dd, qq) = (&b.do_[w.clone()], &c.q[w.clone()]); let di = vdot(dd, &c.o[w.clone()]);
                for j in 0..l { let k = (a + j) * kd + q / rep * hd; let e = p[j] * (vdot(dd, &c.v[k..k + hd]) - di) * sc; for i in 0..hd { b.dq[w.start + i] += e * c.k[k + i]; b.dk[k + i] += e * qq[i]; b.dv[k + i] += p[j] * dd[i] } } } }
            for r in 0..m { self.rope(false, &mut b.dk[at[r] * kd..(at[r] + len[r]) * kd], len[r], len[r], cfg.kv_heads, 0, true); self.rope(false, &mut b.dq[r * qd..r * qd + qd], 1, 1, nh, len[r] - 1, true) }
            self.lin_bwd(&ly.q, &last, &b.dq, m, &mut b.dn, false, &c.uq, g, &mut b.du); self.lin_bwd(&ly.k, &c.y1, &b.dk, n, &mut b.dyn_, false, &c.uk, g, &mut b.du); self.lin_bwd(&ly.v, &c.y1, &b.dv, n, &mut b.dyn_, true, &c.uv, g, &mut b.du);
            for r in 0..m { let e = at[r] + len[r] - 1; for i in 0..d { b.dyn_[e * d + i] += b.dn[r * d + i] } } if self.train[ly.n1] { ensure(&mut b.dp, n * d); rms_bwd(&c.xh1, &c.rs1, &self.p[ly.n1], &b.dyn_, n, d, &mut b.dp, &mut g.g[ly.n1]) }
            ws.dx = dx; ws.bw = bw;
        }
        ws.x = x; ws.lc = lc; out
    }

    fn pass(&self, ids: &[u32], h: Option<(usize, &[f32])>, tgt: &[i32], b: usize, t: usize, ws: &mut Ws, g: Option<&mut Grads>) -> (f64, usize) {
        let (d, nl) = (self.cfg.dim, self.cfg.layers); let n = b * t; let nd = n * d; let l0 = h.map_or(0, |x| x.0);
        assert!((h.is_some() || ids.len() >= n) && tgt.len() >= n);
        let start = |x: &mut [f32]| match h { Some((_, h)) => x[..nd].copy_from_slice(&h[..nd]), None => self.embed_rows(&ids[..n], x) };
        assert!(t <= self.rope_len, "sequence length {t} exceeds rope table {}", self.rope_len);
        let train = g.is_some(); if train { self.can_learn().unwrap() }
        if let (Some(big), false, None) = (&self.big, train, h) {
            let v = self.cfg.vocab; let (mut sum, mut cnt) = (0f64, 0); for s in 0..b { let lg = big.infer(self, &ids[s * t..(s + 1) * t], &mut Said::default(), &mut Tables::default(), 0, t);
                for (r, y) in lg.chunks_exact(v).zip(&tgt[s * t..(s + 1) * t]) { if *y >= 0 { let mx = vmax(r); sum += r.iter().map(|x| ((x - mx) as f64).exp()).sum::<f64>().ln() - (r[*y as usize] - mx) as f64; cnt += 1 } } }
            return (sum, cnt)
        }
        if !train {
            let mut x = std::mem::take(&mut ws.x); ensure(&mut x, nd); start(&mut x);
            for l in l0..nl { self.layer_fwd(l, &mut x, b, t, &mut ws.lc) }
            let r = self.head_loss(&x, tgt, n, ws, None); ws.x = x; return r;
        }
        let g = g.unwrap();
        ensure(&mut ws.xs, (nl + 1) * nd);
        let mut xs = std::mem::take(&mut ws.xs); let mut x = std::mem::take(&mut ws.x); ensure(&mut x, nd);
        start(&mut x);
        let c = &self.cfg; let per_layer = 4 * n * (6 * c.dim + 2 * c.qdim() + 2 * c.kdim() + 4 * c.ffn + 7 * self.lora_r + c.heads + if c.qk_norm { 2 * c.qdim() + 2 * c.kdim() } else { 0 } + if c.gemma.is_some() { 5 * c.dim } else { 0 });
        let keep = per_layer * (nl - l0) <= ws.cache_budget;
        if keep { while ws.lcs.len() < nl { ws.lcs.push(Lc::default()) } } else { ws.lcs.clear() }
        for l in l0..nl {
            xs[l * nd..(l + 1) * nd].copy_from_slice(&x[..nd]);
            if keep { self.layer_fwd(l, &mut x, b, t, &mut ws.lcs[l]) } else { self.layer_fwd(l, &mut x, b, t, &mut ws.lc) }
        }
        let r = self.head_loss(&x, tgt, n, ws, Some(&mut *g));
        let mut dx = std::mem::take(&mut ws.dx); let mut xr = std::mem::take(&mut ws.xr); ensure(&mut xr, nd);
        for l in (l0..nl).rev() {
            if keep {
                self.layer_bwd(l, &mut dx, b, t, &ws.lcs[l], &mut ws.bw, g);
            } else {
                xr[..nd].copy_from_slice(&xs[l * nd..(l + 1) * nd]);
                self.layer_fwd(l, &mut xr, b, t, &mut ws.lc);
                self.layer_bwd(l, &mut dx, b, t, &ws.lc, &mut ws.bw, g);
            }
        }
        if h.is_none() && self.train[self.embed] {
            let ge = &mut g.g[self.embed]; let s = self.cfg.embed_scale();
            for (i, &id) in ids[..n].iter().enumerate() { for j in 0..d { ge[id as usize * d + j] += dx[i * d + j] * s } }
        }
        ws.xs = xs; ws.x = x; ws.dx = dx; ws.xr = xr;
        r
    }

    /// The `k` likeliest tokens after every position of `b` texts of length `t`, with their share of the choice.
    pub fn likely(&self, ids: &[u32], b: usize, t: usize, k: usize, ws: &mut Ws) -> Vec<Vec<(u32, f32)>> {
        let (d, n) = (self.cfg.dim, b * t);
        let mut x = std::mem::take(&mut ws.x); ensure(&mut x, n * d); self.embed_rows(&ids[..n], &mut x);
        self.say_next(x, 0, b, t, k, ws)
    }
    /// The same from what `lower` gave.
    pub fn likely_from(&self, h: &[f32], from: usize, b: usize, t: usize, k: usize, ws: &mut Ws) -> Vec<Vec<(u32, f32)>> { self.say_next(h.to_vec(), from, b, t, k, ws) }
    fn say_next(&self, mut x: Vec<f32>, from: usize, b: usize, t: usize, k: usize, ws: &mut Ws) -> Vec<Vec<(u32, f32)>> {
        let (d, v, n) = (self.cfg.dim, self.cfg.vocab, b * t); for l in from..self.cfg.layers { self.layer_fwd(l, &mut x, b, t, &mut ws.lc) }
        rms_fwd(&x, &self.p[self.norm], n, d, self.cfg.eps, &mut ws.hxh, &mut ws.hrs, &mut ws.hy); ws.x = x;
        let ch = 64.min(n); ensure(&mut ws.logits, ch * v); let mut out = Vec::with_capacity(n);
        for r in (0..n).step_by(ch) {
            let cn = ch.min(n - r); self.words(&ws.hy[r * d..(r + cn) * d], cn, &mut ws.logits);
            out.extend(ws.logits[..cn * v].chunks(v).map(|row| crate::train::likeliest(row, k)));
        }
        out
    }

    /// The same for a model used in place, with the logits of the last `last` tokens, one after the other.
    pub fn infer_last(&mut self, toks: &[u32], kv: &mut KvCache, last: usize) -> Vec<f32> {
        let need = kv.len + toks.len(); if need > self.rope_len { self.ensure_rope((need * 2).min(self.cfg.max_pos.max(need))) } let b = self.big.clone().expect("a model used in place"); let lg = b.infer(self, toks, &mut kv.said, &mut kv.net, kv.len, last); kv.len = need; kv.net.len = need; lg
    }
    /// Incremental forward for generation. Returns logits of the last token.
    pub fn infer(&mut self, toks: &[u32], kv: &mut KvCache, ws: &mut Ws) -> Vec<f32> {
        if self.big.is_some() { return self.infer_last(toks, kv, 1) }
        let need = kv.len + toks.len(); if need > self.rope_len { self.ensure_rope((need * 2).min(self.cfg.max_pos.max(need))) }
        let cfg = self.cfg.clone(); let (d, n, qd, kd, hd) = (cfg.dim, toks.len(), cfg.qdim(), cfg.kdim(), cfg.head_dim);
        let (nh, rep) = (cfg.heads, cfg.heads / cfg.kv_heads); let p0 = kv.len; let tot = p0 + n; let sc = cfg.attn_scale();
        let mut x = vec![0f32; n * d]; let fast = self.fast.clone(); let fast = fast.as_deref(); let mut x8 = X8::default(); match fast.and_then(|f| f[self.embed].as_ref()) { Some(q) => { for (i, &t) in toks.iter().enumerate() { q.row(t as usize, &mut x[i * d..]) } let s = cfg.embed_scale(); if s != 1.0 { for v in &mut x { *v *= s } } } None => self.embed_rows(toks, &mut x) }
        let c = &mut ws.lc;
        for li in 0..cfg.layers {
            let ly = self.layers[li].clone(); let win = cfg.window(li);
            rms_fwd(&x, &self.p[ly.n1], n, d, cfg.eps, &mut c.xh1, &mut c.rs1, &mut c.y1);
            if let (Some(w), Some(nc)) = (&ly.net, &cfg.net) { let (mut qkv, mut z, mut b, mut a, mut o, mut y) = (vec![], vec![], vec![], vec![], vec![0f32; n * w.out.inp], vec![]); for (l, y) in [(&w.qkv, &mut qkv), (&w.z, &mut z), (&w.b, &mut b), (&w.a, &mut a)] { self.lin8(fast, l, &c.y1, n, y, &mut c.uq, &mut x8) }
                if kv.net.t.is_empty() { kv.net.t = vec![Default::default(); cfg.layers] } delta::run(nc, &self.small(w, &mut vec![]), &mut kv.net.t[li], n, &qkv, &z, &b, &a, &mut o, &|n, f| pfor(n, f)); self.lin8(fast, &w.out, &o, n, &mut y, &mut c.uo, &mut x8); add_into(&mut x, &y, n * d);
                rms_fwd(&x, &self.p[ly.n2], n, d, cfg.eps, &mut c.xh2, &mut c.rs2, &mut c.y2); self.moe_fwd(cfg.experts(li).unwrap(), fast, &ly, &c.y2, n, &mut x, &mut x8); continue }
            self.lin8(fast, &ly.q, &c.y1, n, &mut c.q, &mut c.uq, &mut x8);
            // half of what this matrix gives is a gate on the answer of each head
            let gate: Vec<f32> = if cfg.net.is_some() { let g = (0..n * nh).flat_map(|r| c.q[(2 * r + 1) * hd..(2 * r + 2) * hd].iter().map(|x| fsigmoid(*x))).collect(); for r in 1..n * nh { c.q.copy_within(2 * r * hd..(2 * r + 1) * hd, r * hd) } g } else { vec![] };
            self.lin8(fast, &ly.k, &c.y1, n, &mut c.k, &mut c.uk, &mut x8);
            self.lin8(fast, &ly.v, &c.y1, n, &mut c.v, &mut c.uv, &mut x8);
            self.qk_fwd(&ly, c, n);
            self.rope(win > 0, &mut c.q[..n * qd], n, n, nh, p0, false);
            self.rope(win > 0, &mut c.k[..n * kd], n, n, cfg.kv_heads, p0, false);
            kv.k[li].truncate(p0 * kd); kv.v[li].truncate(p0 * kd);
            kv.k[li].extend_from_slice(&c.k[..n * kd]); kv.v[li].extend_from_slice(&c.v[..n * kd]);
            let (kk, vv) = (&kv.k[li], &kv.v[li]); ensure(&mut c.o, n * qd); let po = SPtr(c.o.as_mut_ptr()); let q = &c.q;
            pfor(nh, |h| {
                let g = h / rep; let mut s = vec![0f32; n * tot];
                gemm_st(n, tot, hd, &q[h * hd..], qd, 1, &kk[g * hd..], 1, kd, &mut s, tot, false, sc);
                for i in 0..n {
                    let row = &mut s[i * tot..(i + 1) * tot]; let lim = p0 + i; let lo = first_seen(lim, win);
                    let mx = row[lo..=lim].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut z = 0.0; for j in lo..=lim { row[j] = (row[j] - mx).exp(); z += row[j] }
                    for j in lo..=lim { row[j] /= z } row[..lo].fill(0.0); row[lim + 1..].fill(0.0);
                }
                let o = unsafe { po.slice(h * hd, (n - 1) * qd + hd) };
                gemm_st(n, hd, tot, &s, tot, 1, &vv[g * hd..], kd, 1, o, qd, false, 1.0);
            });
            for (o, g) in c.o.iter_mut().zip(&gate) { *o *= g }
            if fast.is_some() { self.lin8(fast, &ly.o, &c.o, n, &mut c.ao, &mut c.uo, &mut x8); match ly.pa { Some(w) => { rms_fwd(&c.ao, &self.p[w], n, d, cfg.eps, &mut c.axh, &mut c.ars, &mut c.py); add_into(&mut x, &c.py, n * d) } None => add_into(&mut x, &c.ao, n * d) } } else { self.attn_out(&ly, c, n, &mut x) }
            rms_fwd(&x, &self.p[ly.n2], n, d, cfg.eps, &mut c.xh2, &mut c.rs2, &mut c.y2);
            if let Some(m) = cfg.experts(li) { self.moe_fwd(m, fast, &ly, &c.y2, n, &mut x, &mut x8); continue }
            self.lin8(fast, &ly.g, &c.y2, n, &mut c.gt, &mut c.ug, &mut x8);
            self.lin8(fast, &ly.u, &c.y2, n, &mut c.up, &mut c.uu, &mut x8);
            swiglu_fwd(&c.gt, &c.up, n * cfg.ffn, cfg.gemma.is_some(), &mut c.s, &mut c.sg);
            if fast.is_some() { self.lin8(fast, &ly.d, &c.s, n, &mut c.fo, &mut c.ud, &mut x8); match ly.pf { Some(w) => { rms_fwd(&c.fo, &self.p[w], n, d, cfg.eps, &mut c.fxh, &mut c.frs, &mut c.py); add_into(&mut x, &c.py, n * d) } None => add_into(&mut x, &c.fo, n * d) } } else { self.mlp_out(&ly, c, n, &mut x) }
        }
        kv.len = tot; kv.net.len = tot;
        let last = &x[(n - 1) * d..n * d]; let mut xh = vec![]; let mut rs = vec![]; let mut y = vec![];
        rms_fwd(last, &self.p[self.norm], 1, d, cfg.eps, &mut xh, &mut rs, &mut y);
        let mut lg = vec![0f32; cfg.vocab];
        match fast.and_then(|f| f[self.head_w()].as_ref()) { Some(q) => q.mul(&y, 1, &mut lg, &mut x8), None => gemm(1, cfg.vocab, d, &y, d, 1, &self.p[self.head_w()], 1, d, &mut lg, cfg.vocab, false, 1.0) }
        lg
    }
}
