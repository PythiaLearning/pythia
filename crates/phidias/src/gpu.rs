//! The same light on a graphics card, through Vulkan, DirectX 12 or Metal.
use crate::{card, trace::Opt, world::World};
use wgpu::util::DeviceExt;

type Res<T> = Result<T, String>;
const PARTS: [&str; 7] = ["nodes", "tris", "normals", "objs", "mats", "env", "lamps"];
struct Size { w: usize, h: usize, film: wgpu::Buffer, a: wgpu::Buffer, b: wgpu::Buffer, c: wgpu::Buffer, m: wgpu::Buffer, levels: Vec<[u32; 3]>, page: wgpu::Texture }
pub struct Card {
    dev: wgpu::Device, queue: wgpu::Queue, pub name: String, /** drawn by the processor in truth */ pub soft: bool,
    trace: wgpu::ComputePipeline, steps: Vec<wgpu::ComputePipeline>, show: wgpu::RenderPipeline, lt: wgpu::BindGroupLayout, ld: wgpu::BindGroupLayout, ls: wgpu::BindGroupLayout,
    parts: Vec<Option<wgpu::Buffer>>, size: Option<Size>, sent: (u32, usize), /** milliseconds for one path */ rate: f64, bad: std::sync::Arc<std::sync::Mutex<Option<String>>>,
}
const STORE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST).union(wgpu::BufferUsages::COPY_SRC);
impl Card {
    pub fn open() -> Res<Card> {
        // Vulkan or Metal first: DirectX takes much longer to get ready
        let find = |b: wgpu::Backends| { let mut d = wgpu::InstanceDescriptor::new_without_display_handle(); d.backends &= b; pollster::block_on(wgpu::Instance::new(d).request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })) };
        let ad = find(wgpu::Backends::VULKAN | wgpu::Backends::METAL).ok().filter(|a| a.get_info().device_type != wgpu::DeviceType::Cpu).map_or_else(|| find(wgpu::Backends::all()), Ok).map_err(|e| format!("no graphics card: {e}"))?;
        let (info, l) = (ad.get_info(), ad.limits());
        let limits = wgpu::Limits { max_storage_buffer_binding_size: l.max_storage_buffer_binding_size, max_buffer_size: l.max_buffer_size, ..wgpu::Limits::default().using_resolution(l) };
        let (dev, queue) = pollster::block_on(ad.request_device(&wgpu::DeviceDescriptor { label: Some("phidias"), required_limits: limits, ..Default::default() })).map_err(|e| format!("graphics card: {e}"))?;
        let bad = std::sync::Arc::new(std::sync::Mutex::new(None)); { let b = bad.clone(); dev.on_uncaptured_error(std::sync::Arc::new(move |e: wgpu::Error| { b.lock().unwrap().get_or_insert(e.to_string()); })); }
        let module = |n, s: &str| dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(n), source: wgpu::ShaderSource::Wgsl(s.into()) }); let (mt, md, ms) = (module("trace", card::TRACE), module("develop", card::DEVELOP), module("show", card::SHOW));
        // u: numbers, r: a list to read, w: a list to write
        let lay = |k: &str, vis| { let e: Vec<_> = k.chars().enumerate().map(|(i, c)| wgpu::BindGroupLayoutEntry { binding: i as u32, visibility: vis, ty: wgpu::BindingType::Buffer { ty: if c == 'u' { wgpu::BufferBindingType::Uniform } else { wgpu::BufferBindingType::Storage { read_only: c == 'r' } }, has_dynamic_offset: false, min_binding_size: None }, count: None }).collect(); dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &e }) };
        let (lt, ld, ls) = (lay("urrrrrrrw", wgpu::ShaderStages::COMPUTE), lay("urwwww", wgpu::ShaderStages::COMPUTE), lay("urr", wgpu::ShaderStages::FRAGMENT));
        let pl = |b: &wgpu::BindGroupLayout| dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(b)], immediate_size: 0 });
        let cp = |m, e, b| dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(&pl(b)), module: m, entry_point: Some(e), compilation_options: Default::default(), cache: None });
        let trace = cp(&mt, "trace", &lt); let steps = ["prep", "sure", "clean", "shine", "down", "up"].iter().map(|e| cp(&md, e, &ld)).collect();
        let show = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: Some("show"), layout: Some(&pl(&ls)), vertex: wgpu::VertexState { module: &ms, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: None, multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &ms, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())] }), multiview_mask: None, cache: None });
        let c = Card { name: info.name.clone(), soft: info.device_type == wgpu::DeviceType::Cpu, dev, queue, trace, steps, show, lt, ld, ls, parts: (0..7).map(|_| None).collect(), size: None, sent: (u32::MAX, 0), rate: 0.0, bad }; c.well()?; Ok(c)
    }
    fn well(&self) -> Res<()> { match self.bad.lock().unwrap().take() { Some(e) => Err(format!("graphics card: {e}")), None => Ok(()) } }
    /// Whether a picture of this size goes in its memory: 64 bytes for each pixel, in one list.
    pub fn fits(&self, w: usize, h: usize) -> bool { let l = self.dev.limits(); (w * h * 64) as u64 <= l.max_buffer_size.min(l.max_storage_buffer_binding_size as u64) && w.max(h) <= l.max_texture_dimension_2d as usize }
    fn buf(&self, n: usize) -> wgpu::Buffer { self.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: (n.max(256) as u64).next_multiple_of(16), usage: STORE, mapped_at_creation: false }) }
    fn group(&self, l: &wgpu::BindGroupLayout, b: &[&wgpu::Buffer]) -> wgpu::BindGroup { let e: Vec<_> = b.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect(); self.dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: l, entries: &e }) }
    fn numbers(&self, b: &[u8]) -> wgpu::Buffer { self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: b, usage: wgpu::BufferUsages::UNIFORM }) }
    fn wait(&self) -> Res<()> { self.dev.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("graphics card: {e}"))?; self.well() }

    /// One finished picture of a time of the world, three bytes for each pixel. `on` hears how far it is, from 0 to 1.
    pub fn picture(&mut self, world: &mut World, t: f32, opt: &Opt, clean: f32, on: &dyn Fn(f32)) -> Res<Vec<u8>> {
        let (w, h) = (opt.w, opt.h); world.shapes_back(); world.at(t, true)?; let age = world.age; let (exposure, bloom) = (world.look.exposure, world.look.bloom); let s = world.scene.as_ref().unwrap(); let now = (age, s.shapes.tris.len()); let (bytes, places) = card::pack(s, t, w, h, now == self.sent); self.sent = now;
        for (n, a, len) in places { if let Some(i) = PARTS.iter().position(|p| *p == n) { if self.parts[i].as_ref().map_or(true, |b| b.size() < len as u64) { let room = if self.parts[i].is_some() { len * 3 / 2 } else { len }; self.parts[i] = Some(self.buf(room)); } self.queue.write_buffer(self.parts[i].as_ref().unwrap(), 0, &bytes[a..a + len]); } }
        if self.size.as_ref().map_or(true, |z| (z.w, z.h) != (w, h)) {
            self.size = None; let px = w * h; let mut levels = vec![[w as u32, h as u32, 0u32]]; let mut at = px as u32; while levels.len() < 7 { let [x, y, _] = *levels.last().unwrap(); if x <= 8 || y <= 8 { break } let l = [x.div_ceil(2), y.div_ceil(2), at]; at += l[0] * l[1]; levels.push(l); }
            let page = self.dev.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
            self.size = Some(Size { w, h, film: self.buf(px * 64), a: self.buf(px * 16), b: self.buf(px * 16), c: self.buf(px * 16), m: self.buf(at as usize * 16), levels, page });
        }
        let mut look = bytes[..192].to_vec(); let set = |l: &mut [u8], i: usize, v: u32| l[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes()); set(&mut look, 3, opt.bounces); set(&mut look, 4, opt.frame); let far = f32::from_le_bytes(look[60..64].try_into().unwrap()) * 2.0;
        { let z = self.size.as_ref().unwrap(); let mut e = self.dev.create_command_encoder(&Default::default()); e.clear_buffer(&z.film, 0, None); self.queue.submit([e.finish()]); }
        // bands of rows, each short enough to leave the screen of the computer alive
        let (mut n, mut row) = (0u32, 0u32); let rows_all = h as u32;
        while n < opt.spp {
            let t0 = std::time::Instant::now(); let mut work = if self.rate > 0.0 { 120.0 / self.rate } else { (w * 16) as f64 }; let mut did = 0.0; let z = self.size.as_ref().unwrap();
            while work > 0.0 && n < opt.spp { let rows = (((work / w as f64 / 4.0).ceil() as u32).max(1) * 4).min(rows_all - row); set(&mut look, 2, n); set(&mut look, 43, row); set(&mut look, 47, row + rows); let u = self.numbers(&look); let p = |i: usize| self.parts[i].as_ref().unwrap(); let g = self.group(&self.lt, &[&u, p(0), p(1), p(2), p(3), p(4), p(5), p(6), &z.film]); let mut e = self.dev.create_command_encoder(&Default::default()); { let mut q = e.begin_compute_pass(&Default::default()); q.set_pipeline(&self.trace); q.set_bind_group(0, &g, &[]); q.dispatch_workgroups((w as u32).div_ceil(8), rows.div_ceil(4), 1); } self.queue.submit([e.finish()]); did += rows as f64 * w as f64; work -= rows as f64 * w as f64; row += rows; if row >= rows_all { row = 0; n += 1 } }
            self.wait()?; let r = t0.elapsed().as_secs_f64() * 1000.0 / did; self.rate = if self.rate > 0.0 { self.rate * 0.6 + r * 0.4 } else { r }; on((n as f32 + row as f32 / rows_all as f32) / opt.spp as f32);
        }
        // the darkroom
        let z = self.size.as_ref().unwrap(); let dev = |l: [u32; 6]| { let mut b = Vec::with_capacity(64); for x in [w as u32, h as u32] { b.extend(x.to_le_bytes()) } for x in [n as f32, clean, exposure, bloom, far] { b.extend(x.to_le_bytes()) } b.extend(0u32.to_le_bytes()); for x in l { b.extend(x.to_le_bytes()) } b.resize(64, 0); self.numbers(&b) }; let grp = |u: &wgpu::Buffer| self.group(&self.ld, &[u, &z.film, &z.a, &z.b, &z.c, &z.m]);
        let mut e = self.dev.create_command_encoder(&Default::default()); let go = |e: &mut wgpu::CommandEncoder, i: usize, g: &wgpu::BindGroup, x: u32, y: u32| { let mut q = e.begin_compute_pass(&Default::default()); q.set_pipeline(&self.steps[i]); q.set_bind_group(0, g, &[]); q.dispatch_workgroups(x.div_ceil(8), y.div_ceil(8), 1); };
        let u0 = dev([0; 6]); let g0 = grp(&u0); for i in 0..4 { go(&mut e, i, &g0, w as u32, h as u32) }
        if bloom > 0.0 { let l = &z.levels; for i in 1..l.len() { let (s, d) = (l[i - 1], l[i]); go(&mut e, 4, &grp(&dev([s[0], s[1], s[2], d[0], d[1], d[2]])), d[0], d[1]) } for i in (1..l.len()).rev() { let (s, d) = (l[i], l[i - 1]); go(&mut e, 5, &grp(&dev([s[0], s[1], s[2], d[0], d[1], d[2]])), d[0], d[1]) } }
        let view = z.page.create_view(&Default::default()); { let g = self.group(&self.ls, &[&u0, &z.c, &z.m]); let mut r = e.begin_render_pass(&wgpu::RenderPassDescriptor { label: None, color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })], ..Default::default() }); r.set_pipeline(&self.show); r.set_bind_group(0, &g, &[]); r.draw(0..3, 0..1); }
        let line = (w * 4).next_multiple_of(256); let back = self.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: (line * h) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        e.copy_texture_to_buffer(z.page.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &back, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(line as u32), rows_per_image: None } }, z.page.size()); self.queue.submit([e.finish()]); back.slice(..).map_async(wgpu::MapMode::Read, |_| {}); self.wait()?;
        let v = back.slice(..).get_mapped_range().map_err(|e| format!("graphics card: {e}"))?; let mut o = Vec::with_capacity(w * h * 3); for y in 0..h { for p in v[y * line..y * line + w * 4].chunks(4) { o.extend(&p[..3]) } } Ok(o)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    /// The card and the processor follow the same paths, so they draw the same picture.
    #[test] fn same_picture() {
        let mut c = match Card::open() { Ok(c) => c, Err(e) => { eprintln!("not tested, {e}"); return } }; let mut w = World::new("size 160 90\ncamera 3 2 5 look 0 .6 0 lens 40\nsky studio\nfloor matte\nball .6 at -1 0 0 sit glass\nbox 1 round .1 at .5 0 -.5 sit turn 30 paint #ff4f00\ntorus .4 .12 at 1.4 0 .6 sit metal #f3b52c").unwrap();
        let o = Opt { w: 160, h: 90, spp: 8, bounces: 8, ..Default::default() }; let a = c.picture(&mut w, 0.0, &o, 1.0, &|_| {}).unwrap(); let (b, _) = w.picture(0.0, &o, 1.0, false, &|| {}).unwrap(); assert_eq!(a.len(), b.len()); let e = (a.iter().zip(&b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt(); let mean = a.iter().map(|x| *x as f64).sum::<f64>() / a.len() as f64; eprintln!("{}: {e:.3} of 255 apart, brightness {mean:.0}", c.name); if let Ok(d) = std::env::var("PHIDIAS_LOOK") { let mut v = a.clone(); v.extend(&b); v.extend(a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y).saturating_mul(6))); std::fs::write(d, crate::post::png(&v, 160, 270)).unwrap() } assert!(e < 1.5 && mean > 30.0);
    }
}
