//! The program: draw a scene from its text. `me` is how it was called.
use std::{io::{IsTerminal, Write}, path::Path, sync::atomic::{AtomicUsize, Ordering::Relaxed}, time::Instant};
use crate::{post, trace::Opt, world::World};

const HELP: &str = "Phidias, a 3D engine in one small program: say what you want, or write it: one line makes one thing

  ME make   \"a red ball on a table\" [\"make it blue\"] [-o ball.png|.mp4|.glb|.svg|.phi]   say it, in English or in French
  ME new    <scene.phi>                  a first scene to change
  ME render <scene.phi> [-o picture.png] [--at SECONDS] [--samples 128] [--size 1920x1080] [--clear]
  ME film   <scene.phi> [-o film.mp4]    [--samples 48] [--size 1280x720] [--from S] [--to S]
  ME export <scene.phi> [-o model.glb]   the shapes and their motion, for a web page, a game or another program
  ME cut    <scene.phi> [-o plan.svg]    the drawing that a laser cutter follows, in .svg and .dxf, when it is made of boards
  ME check  <scene.phi>                  read the scene and say what is in it
  ME words                               every word of the language, for you or for the AI you ask for a scene

  --samples N   paths of light for each pixel: more is cleaner and slower
  --clean K     how much grain to take out (1, or 0 to keep it)
  --clear       a see-through background
  --cpu         leave the graphics card alone
  -o frames/%04d.png   a film as pictures";
/// The guide of the language, the same whatever a copy of the sources did to the ends of its lines.
pub fn words() -> String { include_str!("../WORDS.md").replace('\r', "") }
fn die(s: &str) -> ! { eprintln!("{s}"); std::process::exit(1) }
struct Args(Vec<String>);
impl Args { fn s(&self, k: &str) -> Option<&str> { self.0.iter().position(|x| x == k).and_then(|i| self.0.get(i + 1)).map(|x| x.as_str()) } fn f(&self, k: &str, d: f32) -> f32 { self.s(k).map_or(d, |v| v.parse().unwrap_or_else(|_| die(&format!("{k} needs a number, not {v}")))) } fn has(&self, k: &str) -> bool { self.0.iter().any(|x| x == k) } }
fn time(s: f64) -> String { if s < 90.0 { format!("{s:.0} s") } else if s < 5400.0 { format!("{:.0} min", s / 60.0) } else { format!("{:.1} h", s / 3600.0) } }

/// Who draws: the graphics card when there is a real one, or the processor.
struct Hand { #[cfg(feature = "gpu")] card: Option<crate::gpu::Card> }
impl Hand {
    fn new(_a: &Args, _w: usize, _h: usize, _clear: bool) -> Hand { #[cfg(feature = "gpu")] { let card = if _a.has("--cpu") || _clear { None } else { match crate::gpu::Card::open() { Ok(c) if (!c.soft || _a.has("--gpu")) && c.fits(_w, _h) => Some(c), Ok(_) => None, Err(e) => { if _a.has("--gpu") { die(&e) } None } } }; Hand { card } } #[cfg(not(feature = "gpu"))] Hand {} }
    fn name(&self) -> String { #[cfg(feature = "gpu")] if let Some(c) = &self.card { return format!(", on {}", c.name) } String::new() }
    fn draw(&mut self, w: &mut World, t: f32, o: &Opt, clean: f32, clear: bool, on: &(dyn Fn(f32) + Sync)) -> Vec<u8> {
        #[cfg(feature = "gpu")] if let Some(c) = &mut self.card { match c.picture(w, t, o, clean, &|x| on(x)) { Ok(p) => return p, Err(e) => { if !e.starts_with("graphics") { die(&e) } eprintln!("\r{e}. The processor goes on."); self.card = None } } }
        let done = AtomicUsize::new(0); w.picture(t, o, clean, clear, &|| { let n = done.fetch_add(1, Relaxed) + 1; if n % 8 == 0 { on(n as f32 / o.h as f32) } }).unwrap_or_else(|e| die(&e)).0
    }
}

pub fn run(me: &str, args: Vec<String>) {
    let a = Args(args); let help = HELP.replace("ME", me); let cmd = a.0.first().map(|x| x.as_str()).unwrap_or(""); if cmd == "words" { println!("{}", words()); return } if !["render", "film", "check", "export", "cut", "new", "make"].contains(&cmd) { println!("{help}"); return }
    let Some(file) = a.0.get(1) else { die(&help) }; if cmd == "new" { if Path::new(file).exists() { die(&format!("{file} is already there")) } let w = words(); let first = w.split("```phi\n").nth(1).and_then(|x| x.split("```").next()).unwrap_or("ball 1\n"); std::fs::write(file, first).unwrap_or_else(|e| die(&format!("{file}: {e}"))); println!("{file} is ready. Now: {me} render {file}"); return } 
    // a sentence is a scene that nobody has to write
    let (mut cmd, mut file) = (cmd, file.clone()); let text = if cmd == "make" { let l: Vec<&str> = a.0[1..].iter().take_while(|x| !x.starts_with('-')).map(|x| x.as_str()).collect(); let s = crate::say::say(&l).unwrap_or_else(|e| die(&e)); for (x, y) in &s.near { eprintln!("no {x} yet: this is the closest, a {y}") } if !s.unknown.is_empty() { eprintln!("not understood: {}", s.unknown.join(", ")) } let slug: Vec<String> = l[0].split(|c: char| !c.is_alphanumeric()).filter(|x| !x.is_empty()).take(6).map(|x| x.to_lowercase()).collect(); file = if slug.is_empty() { "scene.phi".into() } else { slug.join("-") + ".phi" }; let x = a.s("-o").and_then(|o| Path::new(o).extension()).map(|x| x.to_string_lossy().to_lowercase()).unwrap_or("png".into()); if x == "phi" { let o = a.s("-o").unwrap(); std::fs::write(o, &s.text).unwrap_or_else(|e| die(&format!("{o}: {e}"))); println!("{o}"); return } cmd = match x.as_str() { "mp4" => "film", "glb" => "export", "svg" | "dxf" => "cut", _ => "render" }; s.text } else { std::fs::read_to_string(&file).unwrap_or_else(|e| die(&format!("{file}: {e}"))) }; let file = &file; let mut w = World::open(&text, Path::new(file).parent().unwrap_or(Path::new("."))).unwrap_or_else(|e| die(&e));
    if cmd == "cut" { // one file for each sheet; both kinds, unless the name says which
        let s = w.stage(a.f("--at", 0.0)).unwrap_or_else(|e| die(&e)); let p = crate::flat::plan(&s).unwrap_or_else(|e| die(&e)); let o = a.s("-o").map(Path::new).unwrap_or(Path::new(file)); let ext = a.s("-o").and_then(|_| o.extension()).map(|x| x.to_string_lossy().to_lowercase()); if let Some(x) = &ext { if x != "svg" && x != "dxf" { die(&format!("a plan is a .svg or a .dxf, not a .{x}")) } }
        for (i, (svg, dxf)) in p.sheets.iter().enumerate() { let base = o.with_extension("").to_string_lossy().to_string() + &if p.sheets.len() > 1 { format!("-{}", i + 1) } else { String::new() }; for (x, d) in [("svg", svg), ("dxf", dxf)] { if ext.as_ref().is_none_or(|e| e == x) { let f = format!("{base}.{x}"); std::fs::write(&f, d).unwrap_or_else(|e| die(&format!("{f}: {e}"))); println!("{f}") } } } println!("{p}"); return
    }
    if cmd == "check" { let s = w.stage(0.0).unwrap_or_else(|e| die(&e)); let n: usize = s.things.iter().map(|t| { let (x, y) = w.maker.shapes.span[t.shape]; (y - x) as usize }).sum(); println!("{} things, {} shapes, {} triangles{}", s.things.len(), w.maker.shapes.roots.len(), n, if w.look.secs > 0.0 { format!(", {} seconds, {} frames", w.look.secs, w.frames()) } else { String::new() }); return }
    if cmd == "export" { let o = a.s("-o").map(|x| x.to_string()).unwrap_or(Path::new(file).with_extension("glb").to_string_lossy().into()); let b = crate::file::glb(&mut w).unwrap_or_else(|e| die(&e)); std::fs::write(&o, &b).unwrap_or_else(|e| die(&format!("{o}: {e}"))); eprintln!("{o}: {:.1} MB", b.len() as f64 / 1e6); return }
    let (mut wd, mut hd) = (w.look.w, w.look.h); if let Some(s) = a.s("--size") { let v: Vec<usize> = s.split('x').filter_map(|x| x.parse().ok()).collect(); if v.len() != 2 { die("--size is written 1280x720") } (wd, hd) = (v[0], v[1]) }
    let film = cmd == "film"; let spp = a.f("--samples", if film { 48.0 } else { 128.0 }).max(1.0) as u32; let clean = a.f("--clean", 1.0); let clear = a.has("--clear"); let stem = Path::new(file).with_extension(if film { "mp4" } else { "png" }); let out = a.s("-o").map(|x| x.to_string()).unwrap_or(stem.to_string_lossy().into()); let tty = std::io::stderr().is_terminal();
    let t0 = Instant::now(); let opt = Opt { w: wd, h: hd, spp, bounces: a.f("--bounces", 10.0) as u32, ..Default::default() };
    if !film { let mut by = Hand::new(&a, wd, hd, clear); let on = |x: f32| if tty { eprint!("\r  {:.0}%   ", x * 100.0) }; let px = by.draw(&mut w, a.f("--at", 0.0), &opt, clean, clear, &on); std::fs::write(&out, post::png(&px, wd, hd)).unwrap_or_else(|e| die(&format!("{out}: {e}"))); eprintln!("\r{out}: {wd} x {hd}, {spp} samples, {}{}", time(t0.elapsed().as_secs_f64()), by.name()); return }
    let fps = w.look.fps; let all = w.frames(); let (from, to) = ((a.f("--from", 0.0) * fps) as usize, a.s("--to").map_or(all, |_| ((a.f("--to", 0.0) * fps) as usize).min(all))); if w.look.secs <= 0.0 { die("this scene does not say how long it lasts: add a line like seconds 6") }
    let (wd, hd) = (wd & !1, hd & !1); let png = out.contains('%'); let mut ff = if png { None } else { Some(std::process::Command::new("ffmpeg").args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{wd}x{hd}"), "-r", &fps.to_string(), "-i", "-", "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", &out]).stdin(std::process::Stdio::piped()).spawn().unwrap_or_else(|_| die("a film needs ffmpeg on this computer; or write pictures with -o frames/%04d.png"))) };
    let mut by = Hand::new(&a, wd, hd, false);
    for i in from..to { let o = Opt { w: wd, h: hd, frame: i as u32 + 1, ..opt }; let px = by.draw(&mut w, i as f32 / fps, &o, clean, false, &|_| {}); match ff.as_mut() { Some(f) => { if f.stdin.as_mut().unwrap().write_all(&px).is_err() { die("ffmpeg stopped") } } None => { let p = out.replace("%04d", &format!("{i:04}")); if let Some(d) = Path::new(&p).parent() { std::fs::create_dir_all(d).ok(); } std::fs::write(&p, post::png(&px, wd, hd)).unwrap_or_else(|e| die(&format!("{p}: {e}"))) } } let n = i - from + 1; let e = t0.elapsed().as_secs_f64(); if tty || n % 10 == 0 { eprint!("\r  {n} of {}, {} left   {}", to - from, time(e / n as f64 * (to - from - n) as f64), if tty { "" } else { "\n" }) } }
    if let Some(mut f) = ff { drop(f.stdin.take()); f.wait().ok(); } eprintln!("\r{out}: {} frames, {}{}", to - from, time(t0.elapsed().as_secs_f64()), by.name());
}
