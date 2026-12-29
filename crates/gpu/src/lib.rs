//! Portable GPU backend for Pythia, on wgpu: one set of WGSL kernels for Vulkan (NVIDIA, AMD, Intel),
//! Metal (Apple Silicon), DirectX 12 and WebGPU. Runs LoRA training and generation with the base
//! weights in f32, f16, Q8 or Q4. Checked against the CPU engine, itself checked against PyTorch.
mod kernels;

pub mod pc;
pub mod teach;
use pythia_core::{config::Cfg, model::*, util::{f16_to_f32, f32_to_f16}, Res};
use std::collections::HashMap;
use wgpu::util::DeviceExt;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum WFmt { F32, F16, Q8, Q4 }
impl WFmt {
    pub fn parse(s: &str) -> Option<WFmt> { Some(match s { "f32" => WFmt::F32, "f16" => WFmt::F16, "q8" => WFmt::Q8, "q4" => WFmt::Q4, _ => return None }) }
    pub fn tag(&self) -> &'static str { match self { WFmt::F32 => "f32", WFmt::F16 => "f16", WFmt::Q8 => "q8", WFmt::Q4 => "q4" } }
    /// Bytes per weight, including block scales.
    pub fn bytes_per_weight(&self) -> f64 { match self { WFmt::F32 => 4.0, WFmt::F16 => 2.0, WFmt::Q8 => 1.0 + 2.0 / 32.0, WFmt::Q4 => 0.5 + 2.0 / 32.0 } }
}

/// Pack weights for the GPU. Q8/Q4 use blocks of 32 consecutive weights with one f16 scale.
/// Returns (words, word offset of the quantized data after the scales).
pub fn pack(w: &[f32], fmt: WFmt) -> (Vec<u32>, u32) {
    match fmt {
        WFmt::F32 => (w.iter().map(|x| x.to_bits()).collect(), 0),
        WFmt::F16 => (w.chunks(2).map(|c| f32_to_f16(c[0]) as u32 | (f32_to_f16(*c.get(1).unwrap_or(&0.0)) as u32) << 16).collect(), 0),
        WFmt::Q8 | WFmt::Q4 => {
            let (qmax, per_word) = if fmt == WFmt::Q8 { (127.0f32, 4) } else { (7.0f32, 8) };
            let nb = (w.len() + 31) / 32;
            let scales: Vec<u16> = (0..nb).map(|b| { let blk = &w[b * 32..((b + 1) * 32).min(w.len())]; f32_to_f16(blk.iter().fold(0f32, |m, x| m.max(x.abs())) / qmax) }).collect();
            let mut out: Vec<u32> = scales.chunks(2).map(|c| c[0] as u32 | (*c.get(1).unwrap_or(&0) as u32) << 16).collect();
            let qoff = out.len() as u32;
            let mut words = vec![0u32; (w.len() + per_word - 1) / per_word];
            for (e, x) in w.iter().enumerate() {
                let s = f16_to_f32(scales[e / 32]); let q = if s > 0.0 { (x / s).round() } else { 0.0 };
                if fmt == WFmt::Q8 { let q = q.clamp(-127.0, 127.0) as i32 as u8 as u32; words[e / 4] |= q << (8 * (e % 4)); }
                else { let q = (q.clamp(-8.0, 7.0) as i32 + 8) as u32; words[e / 8] |= q << (4 * (e % 8)); }
            }
            out.extend(words); (out, qoff)
        }
    }
}
/// The exact values the GPU sees after dequantization (for tests and quality checks).
pub fn dequant(w: &[f32], fmt: WFmt) -> Vec<f32> {
    match fmt {
        WFmt::F32 => w.to_vec(),
        WFmt::F16 => w.iter().map(|x| f16_to_f32(f32_to_f16(*x))).collect(),
        _ => {
            let (words, qoff) = pack(w, fmt);
            (0..w.len()).map(|e| {
                let b = e / 32; let sw = words[b / 2]; let s = f16_to_f32(if b % 2 == 0 { sw as u16 } else { (sw >> 16) as u16 });
                if fmt == WFmt::Q8 { ((words[qoff as usize + e / 4] >> (8 * (e % 4))) as u8 as i8) as f32 * s }
                else { (((words[qoff as usize + e / 8] >> (4 * (e % 8))) & 15) as f32 - 8.0) * s }
            }).collect()
        }
    }
}

pub struct Gpu { pub device: wgpu::Device, pub queue: wgpu::Queue, pub name: String, pub backend: String, pub kind: String, pub max_binding: u64, pipes: HashMap<String, wgpu::ComputePipeline> }

/// What `probe` found, without creating a device.
#[derive(Clone, Debug)]
pub struct GpuInfo { pub name: String, pub backend: String, pub kind: String, pub max_buffer_mb: u64 }
fn kind_of(t: wgpu::DeviceType) -> &'static str {
    match t { wgpu::DeviceType::DiscreteGpu => "discrete", wgpu::DeviceType::IntegratedGpu => "integrated", wgpu::DeviceType::VirtualGpu => "virtual", wgpu::DeviceType::Cpu => "software", _ => "other" }
}
fn adapter() -> Res<wgpu::Adapter> {
    let inst = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, force_fallback_adapter: false, compatible_surface: None, apply_limit_buckets: false }))
        .map_err(|e| format!("no GPU found ({e}); run without --gpu to use the CPU"))
}
/// The GPU Pythia would use, or an error if there is none.
pub fn probe() -> Res<GpuInfo> {
    let ad = adapter()?; let i = ad.get_info();
    Ok(GpuInfo { name: i.name, backend: format!("{:?}", i.backend), kind: kind_of(i.device_type).into(), max_buffer_mb: ad.limits().max_storage_buffer_binding_size as u64 >> 20 })
}

impl Gpu {
    pub fn new() -> Res<Gpu> {
        let ad = adapter()?;
        let info = ad.get_info(); let limits = ad.limits();
        let (device, queue) = pollster::block_on(ad.request_device(&wgpu::DeviceDescriptor { label: Some("pythia"), required_features: wgpu::Features::empty(), required_limits: limits.clone(), ..Default::default() }))
            .map_err(|e| format!("GPU device: {e}"))?;
        let mut g = Gpu { device, queue, name: info.name.clone(), backend: format!("{:?}", info.backend), kind: kind_of(info.device_type).into(), max_binding: limits.max_storage_buffer_binding_size as u64, pipes: HashMap::new() };
        for f in ["f32", "f16", "q8", "q4"] { g.pipe(&format!("mm_{f}"), &kernels::with_format(kernels::MATMUL, f)); g.pipe(&format!("gather_{f}"), &kernels::with_format(kernels::GATHER, f)); }
        for (n, s) in [("rms_fwd", kernels::RMS_FWD), ("rms_bwd", kernels::RMS_BWD), ("rope", kernels::ROPE), ("bias", kernels::ADD_BIAS), ("softmax", kernels::SOFTMAX), ("attn_p", kernels::ATTN_P),
            ("rowdot", kernels::ROWDOT), ("attn_ds", kernels::ATTN_DS), ("swiglu_fwd", kernels::SWIGLU_FWD), ("swiglu_bwd", kernels::SWIGLU_BWD), ("ce", kernels::CE), ("ce_soft", kernels::CE_SOFT), ("sumsq", kernels::SUMSQ), ("adam", kernels::ADAM)] { g.pipe(n, s) }
        Ok(g)
    }
    fn pipe(&mut self, name: &str, src: &str) {
        let m = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(name), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let p = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(name), layout: None, module: &m, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        self.pipes.insert(name.to_string(), p);
    }
    pub fn buf(&self, n_words: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (n_words.max(1) * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
    }
    pub fn upload(&self, words: &[u32]) -> wgpu::Buffer {
        let w: &[u32] = if words.is_empty() { &[0] } else { words };
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(w), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST })
    }
    pub fn upload_f32(&self, x: &[f32]) -> wgpu::Buffer { self.upload(bytemuck::cast_slice(x)) }
    pub fn read_f32(&self, b: &wgpu::Buffer, n: usize) -> Vec<f32> {
        if n == 0 { return vec![]; }
        let st = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (n * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut e = self.device.create_command_encoder(&Default::default()); e.copy_buffer_to_buffer(b, 0, &st, 0, (n * 4) as u64);
        self.queue.submit([e.finish()]);
        st.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let v = { let view = st.slice(..).get_mapped_range().expect("map"); bytemuck::cast_slice::<u8, f32>(&view).to_vec() }; st.unmap(); v
    }
}

/// One matmul C = [C +] alpha A B, batched over z = (batch, head) with strides and offsets (in elements).
#[derive(Clone, Copy, Default)]
pub struct Mm { pub m: usize, pub n: usize, pub k: usize, pub ars: usize, pub acs: usize, pub brs: usize, pub bcs: usize, pub ldc: usize,
    pub aoff: usize, pub boff: usize, pub coff: usize, pub asb: usize, pub ash: usize, pub bsb: usize, pub bsh: usize, pub csb: usize, pub csh: usize,
    pub nbh: usize, pub rep: usize, pub z: usize, pub acc: bool, pub alpha: f32 }
impl Mm { fn new(m: usize, n: usize, k: usize) -> Mm { Mm { m, n, k, nbh: 1, rep: 1, z: 1, alpha: 1.0, ..Default::default() } } }

pub struct Enc<'a> { g: &'a Gpu, e: wgpu::CommandEncoder }
impl<'a> Enc<'a> {
    pub fn new(g: &'a Gpu) -> Enc<'a> { Enc { g, e: g.device.create_command_encoder(&Default::default()) } }
    fn run(&mut self, k: &str, params: &[u32], bufs: &[&wgpu::Buffer], grid: (u32, u32, u32)) {
        let mut pv = params.to_vec(); while pv.len() % 4 != 0 { pv.push(0) }
        let ub = self.g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&pv), usage: wgpu::BufferUsages::UNIFORM });
        let pipe = &self.g.pipes[k]; let layout = pipe.get_bind_group_layout(0);
        let mut ent = vec![wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }];
        for (i, b) in bufs.iter().enumerate() { ent.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: b.as_entire_binding() }) }
        let bg = self.g.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &ent });
        let mut pass = self.e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
        pass.set_pipeline(pipe); pass.set_bind_group(0, &bg, &[]); pass.dispatch_workgroups(grid.0, grid.1, grid.2);
    }
    fn grid(groups: usize) -> (u32, u32, u32) { let x = groups.clamp(1, 65535); (x as u32, ((groups + x - 1) / x).max(1) as u32, 1) }
    fn threads(n: usize) -> (u32, u32, u32) { Self::grid((n + 255) / 256) }
    pub fn mm(&mut self, s: &Mm, a: &wgpu::Buffer, b: &GW, c: &wgpu::Buffer) {
        if s.m == 0 || s.n == 0 { return; }
        let u = |x: usize| x as u32;
        let p = [u(s.m), u(s.n), u(s.k), s.acc as u32, u(s.ars), u(s.acs), u(s.brs), u(s.bcs), u(s.ldc), u(s.nbh), u(s.rep), s.alpha.to_bits(),
            u(s.aoff), u(s.boff), u(s.coff), b.qoff, u(s.asb), u(s.ash), u(s.bsb), u(s.bsh), u(s.csb), u(s.csh), 0, 0];
        self.run(&format!("mm_{}", b.fmt.tag()), &p, &[a, &b.buf, c], (((s.n + 63) / 64) as u32, ((s.m + 63) / 64) as u32, s.z as u32));
    }
    fn copy(&mut self, src: &wgpu::Buffer, so: usize, dst: &wgpu::Buffer, d_o: usize, n: usize) { if n > 0 { self.e.copy_buffer_to_buffer(src, (so * 4) as u64, dst, (d_o * 4) as u64, (n * 4) as u64) } }
    fn clear(&mut self, b: &wgpu::Buffer) { self.e.clear_buffer(b, 0, None) }
    pub fn submit(self) { self.g.queue.submit([self.e.finish()]); }
}

/// A tensor on the GPU, in any storage format.
pub struct GW { pub buf: wgpu::Buffer, pub fmt: WFmt, pub qoff: u32, pub n: usize }
/// A conversation on the GPU: its keys and values, and the tokens they stand for.
pub struct GSession { kv: GKv, ids: Vec<u32> }
pub struct GKv { k: Vec<wgpu::Buffer>, v: Vec<wgpu::Buffer>, pub len: usize, cap: usize }

pub struct GpuModel {
    pub g: Gpu, pub cfg: Cfg, pub fmt: WFmt,
    layers: Vec<Layer>, names: Vec<String>, shapes: Vec<Vec<usize>>,
    w: Vec<GW>, grad: HashMap<usize, wgpu::Buffer>, am: HashMap<usize, wgpu::Buffer>, av: HashMap<usize, wgpu::Buffer>,
    embed: usize, norm: usize, head: Option<usize>, lora_r: usize, lora_scale: f32, pub lora_on: bool,
    cos: wgpu::Buffer, sin: wgpu::Buffer, local: Option<(wgpu::Buffer, wgpu::Buffer)>, rope_len: usize, ws: HashMap<&'static str, wgpu::Buffer>, wsz: HashMap<&'static str, usize>, t_adam: i32,
    pub vram: u64,
}

impl GpuModel {
    /// Upload a model. Matrices are stored in `fmt`; norms, biases and LoRA adapters stay f32.
    pub fn new(m: &mut Model, fmt: WFmt) -> Res<GpuModel> {
        if m.cfg.moe.is_some() { return Err("a mixture of experts runs on the processor only, for now: leave the graphics card out".into()) }
        let g = Gpu::new()?;
        let rope_len = m.cfg.max_pos.min(8192).max(64);
        let (c, s) = m.rope_tables(rope_len); let (lc, ls) = m.local_rope_tables(rope_len);
        let mut w = vec![]; let mut vram = 0u64;
        for i in 0..m.p.len() {
            let f = if m.shapes[i].len() == 2 && !m.train[i] { fmt } else { WFmt::F32 };
            let (words, qoff) = pack(&m.weight(i)?, f); // read from the model files if lazy, then dropped
            if (words.len() * 4) as u64 > g.max_binding { return Err(format!("{} needs {} MB in one buffer; this GPU allows {} MB. Try --weights q4.", m.names[i], words.len() * 4 >> 20, g.max_binding >> 20)); }
            vram += (words.len() * 4) as u64;
            w.push(GW { buf: g.upload(&words), fmt: f, qoff, n: m.numel(i) });
        }
        let mut grad = HashMap::new(); let mut am = HashMap::new(); let mut av = HashMap::new();
        for i in 0..m.p.len() { if m.train[i] { let n = m.p[i].len(); grad.insert(i, g.buf(n)); am.insert(i, g.buf(n)); av.insert(i, g.buf(n)); vram += 12 * n as u64; } }
        let (cos, sin) = (g.upload_f32(&c), g.upload_f32(&s)); let local = (!lc.is_empty()).then(|| (g.upload_f32(&lc), g.upload_f32(&ls)));
        Ok(GpuModel { cfg: m.cfg.clone(), fmt, layers: m.layers.clone(), names: m.names.clone(), shapes: m.shapes.clone(), w, grad, am, av,
            embed: m.embed, norm: m.norm, head: m.head, lora_r: m.lora_r, lora_scale: m.lora_scale, lora_on: m.lora_on, cos, sin, local, rope_len,
            ws: HashMap::new(), wsz: HashMap::new(), t_adam: 0, vram, g })
    }
    pub fn trainable(&self) -> Vec<usize> { let mut v: Vec<usize> = self.grad.keys().cloned().collect(); v.sort(); v }
    /// Copy trained weights (the LoRA adapter) back into the CPU model, for saving or exporting.
    pub fn download_trainable(&self, m: &mut Model) { for i in self.trainable() { m.p[i] = self.g.read_f32(&self.w[i].buf, self.w[i].n) } }
    /// Copy the trainable weights of the CPU model to the GPU (e.g. to restore the best checkpoint).
    pub fn upload_trainable(&self, m: &Model) { for i in self.trainable() { self.g.queue.write_buffer(&self.w[i].buf, 0, bytemuck::cast_slice(&m.p[i])) } }
    pub fn read_grads(&self) -> Vec<(String, Vec<usize>, Vec<f32>)> { self.trainable().into_iter().map(|i| (self.names[i].clone(), self.shapes[i].clone(), self.g.read_f32(&self.grad[&i], self.w[i].n))).collect() }

    fn need(&mut self, specs: &[(&'static str, usize)]) {
        for &(k, n) in specs { if self.wsz.get(k).map_or(true, |&c| c < n) { self.ws.insert(k, self.g.buf(n)); self.wsz.insert(k, n); } }
    }
    fn b(&self, k: &str) -> &wgpu::Buffer { &self.ws[k] }
    fn f32buf<'a>(&'a self, k: &str) -> GW { GW { buf: self.ws[k].clone(), fmt: WFmt::F32, qoff: 0, n: 0 } }
    fn hw(&self) -> usize { self.head.unwrap_or(self.embed) }

    fn alloc(&mut self, b: usize, t: usize, train: bool) {
        let c = self.cfg.clone(); let n = b * t; let (d, f, qd, kd, h, r) = (c.dim, c.ffn, c.qdim(), c.kdim(), c.heads, self.lora_r.max(1));
        let mut v: Vec<(&'static str, usize)> = vec![("x", n * d), ("xr", n * d), ("xh1", n * d), ("y1", n * d), ("xh2", n * d), ("y2", n * d), ("rs1", n), ("rs2", n),
            ("q", n * qd), ("k", n * kd), ("v", n * kd), ("o", n * qd), ("lse", b * h * t), ("S", b * h * t * t), ("gt", n * f), ("up", n * f), ("s", n * f), ("sg", n * f),
            ("uq", n * r), ("uk", n * r), ("uv", n * r), ("uo", n * r), ("ug", n * r), ("uu", n * r), ("ud", n * r),
            ("hxh", n * d), ("hrs", n), ("hy", n * d), ("logits", 64.min(n) * c.vocab), ("loss", n), ("ids", n), ("tg", n)];
        if c.qk_norm { v.extend([("qr", n * qd), ("qxh", n * qd), ("qrs", n * h), ("kr", n * kd), ("kxh", n * kd), ("krs", n * c.kv_heads)]); if train { v.extend([("dqr", n * qd), ("dkr", n * kd)]) } }
        if c.gemma.is_some() { v.extend([("ao", n * d), ("axh", n * d), ("ars", n), ("fo", n * d), ("fxh", n * d), ("frs", n), ("py", n * d)]); if train { v.push(("dp", n * d)) } }
        if train { v.extend([("xs", (c.layers + 1) * n * d), ("dx", n * d), ("hdy", n * d), ("dyn", n * d), ("dP", b * h * t * t), ("D", b * h * t), ("do", n * qd), ("dq", n * qd), ("dk", n * kd), ("dv", n * kd),
            ("ds", n * f), ("dgt", n * f), ("dup", n * f), ("du", n * r), ("sq", self.grad.len().max(1))]) }
        self.need(&v);
    }

    fn lin_fwd(&self, e: &mut Enc, l: &Lin, x: &wgpu::Buffer, n: usize, y: &wgpu::Buffer, acc: bool, u: &str) {
        let mut s = Mm::new(n, l.out, l.inp); s.ars = l.inp; s.acs = 1; s.brs = 1; s.bcs = l.inp; s.ldc = l.out; s.acc = acc;
        e.mm(&s, x, &self.w[l.w], y);
        if let Some(bi) = l.b { e.run("bias", &[n as u32, l.out as u32], &[&self.w[bi].buf, y], Enc::threads(n * l.out)); }
        if let (Some(a), Some(bm), true) = (l.la, l.lb, self.lora_on) {
            let r = self.lora_r; let ub = self.b(u);
            let mut s1 = Mm::new(n, r, l.inp); s1.ars = l.inp; s1.acs = 1; s1.brs = 1; s1.bcs = l.inp; s1.ldc = r; e.mm(&s1, x, &self.w[a], ub);
            let mut s2 = Mm::new(n, l.out, r); s2.ars = r; s2.acs = 1; s2.brs = 1; s2.bcs = r; s2.ldc = l.out; s2.acc = true; s2.alpha = self.lora_scale; e.mm(&s2, ub, &self.w[bm], y);
        }
    }
    fn lin_bwd(&self, e: &mut Enc, l: &Lin, x: &wgpu::Buffer, dy: &wgpu::Buffer, n: usize, dx: &wgpu::Buffer, acc: bool, u: &str) {
        let mut s = Mm::new(n, l.inp, l.out); s.ars = l.out; s.acs = 1; s.brs = l.inp; s.bcs = 1; s.ldc = l.inp; s.acc = acc;
        e.mm(&s, dy, &self.w[l.w], dx);
        if let (Some(a), Some(bm), true) = (l.la, l.lb, self.lora_on) {
            let (r, sc) = (self.lora_r, self.lora_scale); let (ub, du) = (self.f32buf(u), self.b("du"));
            if let Some(gb) = self.grad.get(&bm) { let mut s1 = Mm::new(l.out, r, n); s1.ars = 1; s1.acs = l.out; s1.brs = r; s1.bcs = 1; s1.ldc = r; s1.acc = true; s1.alpha = sc; e.mm(&s1, dy, &ub, gb); }
            let mut s2 = Mm::new(n, r, l.out); s2.ars = l.out; s2.acs = 1; s2.brs = r; s2.bcs = 1; s2.ldc = r; s2.alpha = sc; e.mm(&s2, dy, &self.w[bm], du);
            if let Some(ga) = self.grad.get(&a) { let mut s3 = Mm::new(r, l.inp, n); s3.ars = 1; s3.acs = r; s3.brs = l.inp; s3.bcs = 1; s3.ldc = l.inp; s3.acc = true; e.mm(&s3, du, &GW { buf: x.clone(), fmt: WFmt::F32, qoff: 0, n: 0 }, ga); }
            let mut s4 = Mm::new(n, l.inp, r); s4.ars = r; s4.acs = 1; s4.brs = l.inp; s4.bcs = 1; s4.ldc = l.inp; s4.acc = true; e.mm(&s4, du, &self.w[a], dx);
        }
    }
    fn rms(&self, e: &mut Enc, x: &wgpu::Buffer, wi: usize, n: usize, xh: &str, rs: &str, y: &str) {
        e.run("rms_fwd", &[n as u32, self.cfg.dim as u32, self.cfg.eps.to_bits()], &[x, &self.w[wi].buf, self.b(xh), self.b(rs), self.b(y)], Enc::grid(n));
    }
    /// Qwen3: RMS norm over each head of the queries or keys (`raw` -> `y`), before the rotary embedding.
    fn head_rms(&self, e: &mut Enc, wi: usize, rows: usize, raw: &str, xh: &str, rs: &str, y: &str) {
        e.run("rms_fwd", &[rows as u32, self.cfg.head_dim as u32, self.cfg.eps.to_bits()], &[self.b(raw), &self.w[wi].buf, self.b(xh), self.b(rs), self.b(y)], Enc::grid(rows));
    }
    fn rope(&self, e: &mut Enc, local: bool, x: &wgpu::Buffer, n: usize, t: usize, nh: usize, pos0: usize, back: bool) {
        let hd = self.cfg.head_dim; let (cos, sin) = match &self.local { Some((c, s)) if local => (c, s), _ => (&self.cos, &self.sin) };
        e.run("rope", &[n as u32, t as u32, nh as u32, hd as u32, pos0 as u32, back as u32], &[x, cos, sin], Enc::threads(n * nh * hd / 2));
    }
    /// x += what a block gives back: straight from its last matrix, or through Gemma's norm.
    fn out_fwd(&self, e: &mut Enc, l: &Lin, norm: Option<usize>, from: &str, n: usize, x: &wgpu::Buffer, u: &str, raw: &str, xh: &str, rs: &str) {
        let Some(w) = norm else { return self.lin_fwd(e, l, self.b(from), n, x, true, u) }; let nd = n * self.cfg.dim;
        self.lin_fwd(e, l, self.b(from), n, self.b(raw), false, u); self.rms(e, self.b(raw), w, n, xh, rs, "py");
        e.run("bias", &[1, nd as u32], &[self.b("py"), x], Enc::threads(nd));
    }
    /// Gradient at the output of a block's last matrix: the residual's, or that taken back through Gemma's norm.
    fn out_bwd<'a>(&'a self, e: &mut Enc, norm: Option<usize>, n: usize, dx: &'a wgpu::Buffer, xh: &str, rs: &str) -> &'a wgpu::Buffer {
        let Some(w) = norm else { return dx }; let dp = self.b("dp"); e.clear(dp);
        e.run("rms_bwd", &[n as u32, self.cfg.dim as u32], &[self.b(xh), self.b(rs), &self.w[w].buf, dx, dp], Enc::grid(n)); dp
    }
    fn gelu(&self) -> u32 { self.cfg.gemma.is_some() as u32 }
    /// Attention over b sequences of t tokens (training).
    fn attn_fwd(&self, e: &mut Enc, win: usize, b: usize, t: usize) {
        let c = &self.cfg; let (hd, h, qd, kd) = (c.head_dim, c.heads, c.qdim(), c.kdim()); let rep = h / c.kv_heads;
        let mut s = Mm::new(t, t, hd); s.ars = qd; s.acs = 1; s.asb = t * qd; s.ash = hd; s.brs = 1; s.bcs = kd; s.bsb = t * kd; s.bsh = hd; s.rep = rep;
        s.ldc = t; s.csb = h * t * t; s.csh = t * t; s.nbh = h; s.z = b * h; s.alpha = c.attn_scale();
        e.mm(&s, self.b("q"), &self.f32buf("k"), self.b("S"));
        e.run("softmax", &[(b * h * t) as u32, t as u32, t as u32, t as u32, 0, win as u32], &[self.b("S"), self.b("lse")], Enc::grid(b * h * t));
        let mut o = Mm::new(t, hd, t); o.ars = t; o.acs = 1; o.asb = h * t * t; o.ash = t * t; o.brs = kd; o.bcs = 1; o.bsb = t * kd; o.bsh = hd; o.rep = rep;
        o.ldc = qd; o.csb = t * qd; o.csh = hd; o.nbh = h; o.z = b * h;
        e.mm(&o, self.b("S"), &self.f32buf("v"), self.b("o"));
    }
    fn attn_bwd(&self, e: &mut Enc, win: usize, b: usize, t: usize) {
        let c = &self.cfg; let (hd, h, kvh, qd, kd) = (c.head_dim, c.heads, c.kv_heads, c.qdim(), c.kdim()); let rep = h / kvh; let sc = c.attn_scale();
        let pr = [(b * h * t) as u32, t as u32, t as u32, t as u32, 0, win as u32];
        let mut s = Mm::new(t, t, hd); s.ars = qd; s.acs = 1; s.asb = t * qd; s.ash = hd; s.brs = 1; s.bcs = kd; s.bsb = t * kd; s.bsh = hd; s.rep = rep;
        s.ldc = t; s.csb = h * t * t; s.csh = t * t; s.nbh = h; s.z = b * h; s.alpha = sc;
        e.mm(&s, self.b("q"), &self.f32buf("k"), self.b("S"));
        e.run("attn_p", &pr, &[self.b("S"), self.b("lse")], Enc::threads(b * h * t * t));
        let mut dp = s; dp.alpha = 1.0; e.mm(&dp, self.b("do"), &self.f32buf("v"), self.b("dP"));
        e.run("rowdot", &[b as u32, t as u32, h as u32, hd as u32, qd as u32], &[self.b("do"), self.b("o"), self.b("D")], Enc::threads(b * h * t));
        e.run("attn_ds", &pr, &[self.b("S"), self.b("D"), self.b("dP")], Enc::threads(b * h * t * t));
        let mut dq = Mm::new(t, hd, t); dq.ars = t; dq.acs = 1; dq.asb = h * t * t; dq.ash = t * t; dq.brs = kd; dq.bcs = 1; dq.bsb = t * kd; dq.bsh = hd; dq.rep = rep;
        dq.ldc = qd; dq.csb = t * qd; dq.csh = hd; dq.nbh = h; dq.z = b * h; dq.alpha = sc;
        e.mm(&dq, self.b("dP"), &self.f32buf("k"), self.b("dq"));
        for r in 0..rep {
            // dK[b, g] += dS^T Q over the heads of group g; one dispatch per head of the group, so writes never race
            let mut dk = Mm::new(t, hd, t); dk.ars = 1; dk.acs = t; dk.aoff = r * t * t; dk.asb = h * t * t; dk.ash = rep * t * t;
            dk.brs = qd; dk.bcs = 1; dk.boff = r * hd; dk.bsb = t * qd; dk.bsh = rep * hd; dk.ldc = kd; dk.csb = t * kd; dk.csh = hd; dk.nbh = kvh; dk.z = b * kvh;
            dk.acc = r > 0; dk.alpha = sc;
            e.mm(&dk, self.b("dP"), &self.f32buf("q"), self.b("dk"));
            let mut dv = dk; dv.alpha = 1.0;
            e.mm(&dv, self.b("S"), &self.f32buf("do"), self.b("dv"));
        }
    }
    fn layer_fwd(&self, e: &mut Enc, li: usize, x: &wgpu::Buffer, b: usize, t: usize) {
        let c = &self.cfg; let n = b * t; let ly = &self.layers[li];
        self.rms(e, x, ly.n1, n, "xh1", "rs1", "y1");
        self.lin_fwd(e, &ly.q, self.b("y1"), n, self.b(if ly.qn.is_some() { "qr" } else { "q" }), false, "uq");
        self.lin_fwd(e, &ly.k, self.b("y1"), n, self.b(if ly.kn.is_some() { "kr" } else { "k" }), false, "uk");
        if let (Some(q), Some(k)) = (ly.qn, ly.kn) { self.head_rms(e, q, n * c.heads, "qr", "qxh", "qrs", "q"); self.head_rms(e, k, n * c.kv_heads, "kr", "kxh", "krs", "k"); }
        self.lin_fwd(e, &ly.v, self.b("y1"), n, self.b("v"), false, "uv");
        let win = c.window(li); self.rope(e, win > 0, self.b("q"), n, t, c.heads, 0, false); self.rope(e, win > 0, self.b("k"), n, t, c.kv_heads, 0, false);
        self.attn_fwd(e, win, b, t);
        self.out_fwd(e, &ly.o, ly.pa, "o", n, x, "uo", "ao", "axh", "ars");
        self.rms(e, x, ly.n2, n, "xh2", "rs2", "y2");
        self.lin_fwd(e, &ly.g, self.b("y2"), n, self.b("gt"), false, "ug");
        self.lin_fwd(e, &ly.u, self.b("y2"), n, self.b("up"), false, "uu");
        e.run("swiglu_fwd", &[(n * c.ffn) as u32, self.gelu()], &[self.b("gt"), self.b("up"), self.b("s"), self.b("sg")], Enc::threads(n * c.ffn));
        self.out_fwd(e, &ly.d, ly.pf, "s", n, x, "ud", "fo", "fxh", "frs");
    }
    fn layer_bwd(&self, e: &mut Enc, li: usize, b: usize, t: usize) {
        let c = &self.cfg; let n = b * t; let ly = &self.layers[li]; let dx = self.b("dx");
        let dy = self.out_bwd(e, ly.pf, n, dx, "fxh", "frs"); self.lin_bwd(e, &ly.d, self.b("s"), dy, n, self.b("ds"), false, "ud");
        e.run("swiglu_bwd", &[(n * c.ffn) as u32, self.gelu()], &[self.b("ds"), self.b("gt"), self.b("up"), self.b("sg"), self.b("dgt"), self.b("dup")], Enc::threads(n * c.ffn));
        self.lin_bwd(e, &ly.g, self.b("y2"), self.b("dgt"), n, self.b("dyn"), false, "ug");
        self.lin_bwd(e, &ly.u, self.b("y2"), self.b("dup"), n, self.b("dyn"), true, "uu");
        e.run("rms_bwd", &[n as u32, c.dim as u32], &[self.b("xh2"), self.b("rs2"), &self.w[ly.n2].buf, self.b("dyn"), dx], Enc::grid(n));
        let dy = self.out_bwd(e, ly.pa, n, dx, "axh", "ars"); self.lin_bwd(e, &ly.o, self.b("o"), dy, n, self.b("do"), false, "uo"); let win = c.window(li);
        self.attn_bwd(e, win, b, t);
        self.rope(e, win > 0, self.b("dq"), n, t, c.heads, 0, true); self.rope(e, win > 0, self.b("dk"), n, t, c.kv_heads, 0, true);
        let (mut dq, mut dk) = ("dq", "dk");
        if let (Some(q), Some(k)) = (ly.qn, ly.kn) {
            for (w, xh, rs, dy, out, nh) in [(q, "qxh", "qrs", "dq", "dqr", c.heads), (k, "kxh", "krs", "dk", "dkr", c.kv_heads)] {
                e.clear(self.b(out)); e.run("rms_bwd", &[(n * nh) as u32, c.head_dim as u32], &[self.b(xh), self.b(rs), &self.w[w].buf, self.b(dy), self.b(out)], Enc::grid(n * nh));
            }
            (dq, dk) = ("dqr", "dkr");
        }
        self.lin_bwd(e, &ly.q, self.b("y1"), self.b(dq), n, self.b("dyn"), false, "uq");
        self.lin_bwd(e, &ly.k, self.b("y1"), self.b(dk), n, self.b("dyn"), true, "uk");
        self.lin_bwd(e, &ly.v, self.b("y1"), self.b("dv"), n, self.b("dyn"), true, "uv");
        e.run("rms_bwd", &[n as u32, c.dim as u32], &[self.b("xh1"), self.b("rs1"), &self.w[ly.n1].buf, self.b("dyn"), dx], Enc::grid(n));
    }

    /// Loss over b sequences of length t; with `train`, accumulates LoRA gradients on the GPU.
    /// Each layer is recomputed from its saved input during the backward pass, so memory stays small.
    pub fn forward_backward(&mut self, ids: &[u32], tgt: &[i32], b: usize, t: usize, train: bool) -> (f64, usize) { self.pass(ids, tgt, None, b, t, train) }
    /// The same against whole answers, one per place that has a target, counted `k` times (see `pythia_core::model::Text`): only the gradients, no loss.
    pub fn backward_soft(&mut self, ids: &[u32], tgt: &[i32], soft: &[Vec<(u32, f32)>], k: f32) { self.pass(ids, tgt, Some((soft, k)), 1, ids.len(), true); }
    fn pass(&mut self, ids: &[u32], tgt: &[i32], soft: Option<(&[Vec<(u32, f32)>], f32)>, b: usize, t: usize, train: bool) -> (f64, usize) {
        assert!(t <= self.rope_len, "sequence longer than the GPU rope table");
        let n = b * t; self.alloc(b, t, train);
        if let Some((q, _)) = soft {
            // 64 places for each, the empty ones on tokens that have no share and are not among the others
            self.need(&[("who", n * 64), ("had", n * 64)]); let (mut who, mut had) = (Vec::with_capacity(n * 64), Vec::with_capacity(n * 64)); for q in q { assert_eq!(q.len(), 64); for (t, p) in q { who.push(*t); had.push(*p) } }
            self.g.queue.write_buffer(self.b("who"), 0, bytemuck::cast_slice(&who)); self.g.queue.write_buffer(self.b("had"), 0, bytemuck::cast_slice(&had));
        }
        let s = &*self; let c = &s.cfg; let (d, v, nl) = (c.dim, c.vocab, c.layers);
        s.g.queue.write_buffer(s.b("ids"), 0, bytemuck::cast_slice(&ids[..n]));
        s.g.queue.write_buffer(s.b("tg"), 0, bytemuck::cast_slice(&tgt[..n]));
        let cnt = tgt[..n].iter().filter(|&&x| x >= 0).count();
        let mut e = Enc::new(&s.g);
        let ew = &s.w[s.embed];
        e.run(&format!("gather_{}", ew.fmt.tag()), &[n as u32, d as u32, ew.qoff, c.embed_scale().to_bits()], &[s.b("ids"), &ew.buf, s.b("x")], Enc::threads(n * d));
        for l in 0..nl { if train { e.copy(s.b("x"), 0, s.b("xs"), l * n * d, n * d) } s.layer_fwd(&mut e, l, s.b("x"), b, t) }
        s.rms(&mut e, s.b("x"), s.norm, n, "hxh", "hrs", "hy");
        let hw = &s.w[s.hw()]; let ch = 64.min(n); let inv = soft.map_or(1.0, |s| s.1) / cnt.max(1) as f32;
        let mut r0 = 0;
        while r0 < n {
            let cn = (n - r0).min(ch);
            let mut lg = Mm::new(cn, v, d); lg.ars = d; lg.acs = 1; lg.aoff = r0 * d; lg.brs = 1; lg.bcs = d; lg.ldc = v;
            e.mm(&lg, s.b("hy"), hw, s.b("logits"));
            if soft.is_some() { e.run("ce_soft", &[cn as u32, v as u32, r0 as u32, 0, inv.to_bits(), 0, 0, 0], &[s.b("logits"), s.b("tg"), s.b("who"), s.b("had")], Enc::grid(cn)) } else {
            e.run("ce", &[cn as u32, v as u32, r0 as u32, train as u32, inv.to_bits()], &[s.b("logits"), s.b("tg"), s.b("loss")], Enc::grid(cn)); }
            if train { let mut dy = Mm::new(cn, d, v); dy.ars = v; dy.acs = 1; dy.brs = d; dy.bcs = 1; dy.ldc = d; dy.coff = r0 * d; e.mm(&dy, s.b("logits"), hw, s.b("hdy")); }
            r0 += cn;
        }
        if train {
            e.clear(s.b("dx"));
            e.run("rms_bwd", &[n as u32, d as u32], &[s.b("hxh"), s.b("hrs"), &s.w[s.norm].buf, s.b("hdy"), s.b("dx")], Enc::grid(n));
            for l in (0..nl).rev() {
                e.copy(s.b("xs"), l * n * d, s.b("xr"), 0, n * d);
                s.layer_fwd(&mut e, l, s.b("xr"), b, t);
                s.layer_bwd(&mut e, l, b, t);
            }
        }
        e.submit(); if soft.is_some() { return (0.0, cnt) }
        let loss: f64 = s.g.read_f32(s.b("loss"), n).iter().map(|x| *x as f64).sum();
        (loss, cnt)
    }

    /// The `k` likeliest tokens after every position of `b` texts of length `t`; see `Model::likely`.
    pub fn likely(&mut self, ids: &[u32], b: usize, t: usize, k: usize) -> Vec<Vec<(u32, f32)>> { self.after(ids, b, t, |row| pythia_core::train::likeliest(row, k)) }
    /// What `f` makes of the logits after every position.
    pub fn after<T>(&mut self, ids: &[u32], b: usize, t: usize, f: impl Fn(&[f32]) -> T) -> Vec<T> {
        let n = b * t; self.alloc(b, t, false); let s = &*self; let c = &s.cfg; let (d, v) = (c.dim, c.vocab);
        s.g.queue.write_buffer(s.b("ids"), 0, bytemuck::cast_slice(&ids[..n]));
        let mut e = Enc::new(&s.g); let ew = &s.w[s.embed];
        e.run(&format!("gather_{}", ew.fmt.tag()), &[n as u32, d as u32, ew.qoff, c.embed_scale().to_bits()], &[s.b("ids"), &ew.buf, s.b("x")], Enc::threads(n * d));
        for l in 0..c.layers { s.layer_fwd(&mut e, l, s.b("x"), b, t) }
        s.rms(&mut e, s.b("x"), s.norm, n, "hxh", "hrs", "hy"); e.submit();
        let hw = &s.w[s.hw()]; let ch = 64.min(n); let mut out = Vec::with_capacity(n);
        for r in (0..n).step_by(ch) {
            let cn = ch.min(n - r); let mut lg = Mm::new(cn, v, d); lg.ars = d; lg.acs = 1; lg.aoff = r * d; lg.brs = 1; lg.bcs = d; lg.ldc = v;
            let mut e = Enc::new(&s.g); e.mm(&lg, s.b("hy"), hw, s.b("logits")); e.submit();
            out.extend(s.g.read_f32(s.b("logits"), cn * v).chunks(v).map(&f));
        }
        out
    }

    /// One AdamW step on the LoRA adapter: zero grads, forward + backward, clip to norm 1, update.
    pub fn step(&mut self, ids: &[u32], tgt: &[i32], b: usize, t: usize, lr: f32) -> (f32, f32) {
        self.zero(); let (l, c) = self.forward_backward(ids, tgt, b, t, true); let norm = self.adam(lr, 1.0); ((l / c.max(1) as f64) as f32, norm)
    }
    pub fn zero(&self) { let mut e = Enc::new(&self.g); for g in self.grad.values() { e.clear(g) } e.submit(); }
    /// The step itself, on the gradients of `n` passes added up since `zero`: their mean, clipped to norm 1. Returns the norm of the sum.
    pub fn adam(&mut self, lr: f32, n: f32) -> f32 {
        let tr = self.trainable();
        let mut e = Enc::new(&self.g);
        for (slot, i) in tr.iter().enumerate() { e.run("sumsq", &[self.w[*i].n as u32, slot as u32], &[&self.grad[i], self.b("sq")], (1, 1, 1)); }
        e.submit();
        let norm = self.g.read_f32(self.b("sq"), tr.len()).iter().map(|x| *x as f64).sum::<f64>().sqrt() as f32;
        let clip = if norm > n { 1.0 / norm } else { 1.0 / n };
        self.t_adam += 1; let (b1, b2) = (0.9f32, 0.999f32);
        let (c1, c2) = (1.0 / (1.0 - b1.powi(self.t_adam)), 1.0 / (1.0 - b2.powi(self.t_adam)));
        let mut e = Enc::new(&self.g);
        for i in &tr {
            let n = self.w[*i].n;
            e.run("adam", &[n as u32, 0, 0, 0, lr.to_bits(), b1.to_bits(), b2.to_bits(), c1.to_bits(), c2.to_bits(), 1e-8f32.to_bits(), 0f32.to_bits(), clip.to_bits()],
                &[&self.w[*i].buf, &self.grad[i], &self.am[i], &self.av[i]], Enc::threads(n));
        }
        e.submit(); norm
    }

    pub fn new_kv(&self, cap: usize) -> GKv {
        let kd = self.cfg.kdim(); let cap = cap.min(self.rope_len);
        GKv { k: (0..self.cfg.layers).map(|_| self.g.buf(cap * kd)).collect(), v: (0..self.cfg.layers).map(|_| self.g.buf(cap * kd)).collect(), len: 0, cap }
    }
    /// Incremental forward for generation; returns the logits of the last token.
    pub fn infer(&mut self, toks: &[u32], kv: &mut GKv) -> Vec<f32> {
        let n = toks.len(); let p0 = kv.len; let tot = p0 + n; assert!(tot <= kv.cap, "context longer than the KV cache");
        let c = self.cfg.clone(); let (d, qd, kd, hd, h, f) = (c.dim, c.qdim(), c.kdim(), c.head_dim, c.heads, c.ffn); let rep = h / c.kv_heads; let r = self.lora_r.max(1);
        self.need(&[("ix", n * d), ("ixh", n * d), ("irs", n), ("iy", n * d), ("iq", n * qd), ("ik", n * kd), ("iv", n * kd), ("io", n * qd), ("iS", h * n * tot), ("ilse", h * n),
            ("igt", n * f), ("iup", n * f), ("is", n * f), ("isg", n * f), ("ids", n), ("ilast", d), ("ihxh", d), ("ihrs", 1), ("ihy", d), ("ilog", c.vocab),
            ("uq", n * r), ("uk", n * r), ("uv", n * r), ("uo", n * r), ("ug", n * r), ("uu", n * r), ("ud", n * r)]);
        if c.qk_norm { self.need(&[("qr", n * qd), ("qxh", n * qd), ("qrs", n * h), ("kr", n * kd), ("kxh", n * kd), ("krs", n * c.kv_heads)]) }
        if c.gemma.is_some() { self.need(&[("ao", n * d), ("axh", n * d), ("ars", n), ("fo", n * d), ("fxh", n * d), ("frs", n), ("py", n * d)]) }
        let s = &*self; s.g.queue.write_buffer(s.b("ids"), 0, bytemuck::cast_slice(toks));
        let mut e = Enc::new(&s.g); let ew = &s.w[s.embed]; let x = s.b("ix");
        e.run(&format!("gather_{}", ew.fmt.tag()), &[n as u32, d as u32, ew.qoff, c.embed_scale().to_bits()], &[s.b("ids"), &ew.buf, x], Enc::threads(n * d));
        for li in 0..c.layers {
            let ly = &s.layers[li]; let win = c.window(li);
            s.rms(&mut e, x, ly.n1, n, "ixh", "irs", "iy");
            s.lin_fwd(&mut e, &ly.q, s.b("iy"), n, s.b(if ly.qn.is_some() { "qr" } else { "iq" }), false, "uq");
            s.lin_fwd(&mut e, &ly.k, s.b("iy"), n, s.b(if ly.kn.is_some() { "kr" } else { "ik" }), false, "uk");
            if let (Some(q), Some(k)) = (ly.qn, ly.kn) { s.head_rms(&mut e, q, n * h, "qr", "qxh", "qrs", "iq"); s.head_rms(&mut e, k, n * c.kv_heads, "kr", "kxh", "krs", "ik"); }
            s.lin_fwd(&mut e, &ly.v, s.b("iy"), n, s.b("iv"), false, "uv");
            s.rope(&mut e, win > 0, s.b("iq"), n, n, h, p0, false); s.rope(&mut e, win > 0, s.b("ik"), n, n, c.kv_heads, p0, false);
            e.copy(s.b("ik"), 0, &kv.k[li], p0 * kd, n * kd); e.copy(s.b("iv"), 0, &kv.v[li], p0 * kd, n * kd);
            let mut sm = Mm::new(n, tot, hd); sm.ars = qd; sm.acs = 1; sm.ash = hd; sm.brs = 1; sm.bcs = kd; sm.bsh = hd; sm.rep = rep; sm.ldc = tot; sm.csh = n * tot; sm.nbh = h; sm.z = h; sm.alpha = c.attn_scale();
            e.mm(&sm, s.b("iq"), &GW { buf: kv.k[li].clone(), fmt: WFmt::F32, qoff: 0, n: 0 }, s.b("iS"));
            e.run("softmax", &[(h * n) as u32, tot as u32, tot as u32, n as u32, p0 as u32, win as u32], &[s.b("iS"), s.b("ilse")], Enc::grid(h * n));
            let mut om = Mm::new(n, hd, tot); om.ars = tot; om.acs = 1; om.ash = n * tot; om.brs = kd; om.bcs = 1; om.bsh = hd; om.rep = rep; om.ldc = qd; om.csh = hd; om.nbh = h; om.z = h;
            e.mm(&om, s.b("iS"), &GW { buf: kv.v[li].clone(), fmt: WFmt::F32, qoff: 0, n: 0 }, s.b("io"));
            s.out_fwd(&mut e, &ly.o, ly.pa, "io", n, x, "uo", "ao", "axh", "ars");
            s.rms(&mut e, x, ly.n2, n, "ixh", "irs", "iy");
            s.lin_fwd(&mut e, &ly.g, s.b("iy"), n, s.b("igt"), false, "ug");
            s.lin_fwd(&mut e, &ly.u, s.b("iy"), n, s.b("iup"), false, "uu");
            e.run("swiglu_fwd", &[(n * f) as u32, s.gelu()], &[s.b("igt"), s.b("iup"), s.b("is"), s.b("isg")], Enc::threads(n * f));
            s.out_fwd(&mut e, &ly.d, ly.pf, "is", n, x, "ud", "fo", "fxh", "frs");
        }
        e.copy(x, (n - 1) * d, s.b("ilast"), 0, d);
        s.rms(&mut e, s.b("ilast"), s.norm, 1, "ihxh", "ihrs", "ihy");
        let mut lg = Mm::new(1, c.vocab, d); lg.ars = d; lg.acs = 1; lg.brs = 1; lg.bcs = d; lg.ldc = c.vocab;
        e.mm(&lg, s.b("ihy"), &s.w[s.hw()], s.b("ilog"));
        e.submit();
        kv.len = tot;
        s.g.read_f32(s.b("ilog"), c.vocab)
    }

    /// Mean loss over a token stream, in windows of `t` tokens, `b` windows at a time.
    pub fn evaluate(&mut self, ids: &[u32], mask: &[bool], t: usize, b: usize) -> f32 {
        if ids.len() < 2 { return f32::NAN; }
        let (mut tot, mut cnt) = (0f64, 0usize); let starts: Vec<usize> = (0..ids.len() - 1).step_by(t).collect();
        for ch in starts.chunks(b) {
            let (mut x, mut y) = (vec![], vec![]);
            for &s in ch { for i in 0..t { let nx = s + i + 1; x.push(ids.get(s + i).cloned().unwrap_or(0)); y.push(if nx < ids.len() && mask[nx] { ids[nx] as i32 } else { -1 }) } }
            let (l, c) = self.forward_backward(&x, &y, ch.len(), t, false); tot += l; cnt += c;
        }
        (tot / cnt.max(1) as f64) as f32
    }
    /// Mean held-out loss of `d`, by whole conversations when there are any (see `train::val_windows`).
    pub fn evaluate_data(&mut self, d: &pythia_core::train::Data, t: usize, b: usize) -> f32 {
        match pythia_core::train::val_windows(d, t) {
            None => self.evaluate(&d.val, &d.val_mask, t, b),
            Some((x, y, n)) => {
                let (mut tot, mut cnt) = (0f64, 0usize);
                for i in (0..n).step_by(b) { let k = b.min(n - i); let (l, c) = self.forward_backward(&x[i * t..(i + k) * t], &y[i * t..(i + k) * t], k, t, false); tot += l; cnt += c; }
                (tot / cnt.max(1) as f64) as f32
            }
        }
    }
    /// The longest text this model can hold on the GPU, in tokens.
    pub fn context(&self) -> usize { self.rope_len }
    /// Sample up to `max` tokens after `prompt`; `on_token` returns false to stop early.
    pub fn generate(&mut self, prompt: &[u32], max: usize, s: &pythia_core::generate::Sampler, seed: u64, stop: &[u32], on_token: impl FnMut(u32) -> bool) -> Vec<u32> {
        let mut se = GSession { kv: self.new_kv(prompt.len() + max + 1), ids: vec![] }; self.generate_in(&mut se, prompt, max, s, seed, stop, on_token).0
    }
    /// A conversation kept on the GPU between turns; see `pythia_core::generate::Session`.
    pub fn session(&self) -> GSession { GSession { kv: self.new_kv(1), ids: vec![] } }
    /// Only what `se` has not seen is read. Returns the new tokens and how many of the prompt's were already there.
    pub fn generate_in(&mut self, se: &mut GSession, prompt: &[u32], max: usize, s: &pythia_core::generate::Sampler, seed: u64, stop: &[u32], mut on_token: impl FnMut(u32) -> bool) -> (Vec<u32>, usize) {
        let need = (prompt.len() + max + 1).min(self.rope_len);
        // room for a few more turns, so that growing (which means reading again) stays rare
        if se.kv.cap < need { se.kv = self.new_kv(if se.kv.cap <= 1 { need.max(2048) } else { need * 2 }); se.ids.clear() }
        let kept = pythia_core::generate::shared(&se.ids, prompt); se.kv.len = kept; se.ids.truncate(kept);
        let mut rng = pythia_core::util::Rng::new(seed); let mut out = vec![]; let mut hist = prompt.to_vec(); let mut lg = vec![];
        for c in prompt[kept..].chunks(pythia_core::generate::READ) { lg = self.infer(c, &mut se.kv); se.ids.extend(c); }
        if lg.is_empty() { return (out, kept) }
        for _ in 0..max {
            let recent = pythia_core::generate::penalized(&hist, prompt.len(), stop); let t = s.pick(&mut lg, &recent, &mut rng);
            if stop.contains(&t) { break; } out.push(t); hist.push(t); if !on_token(t) || se.kv.len >= se.kv.cap { break; } lg = self.infer(&[t], &mut se.kv); se.ids.push(t);
        }
        (out, kept)
    }
}
