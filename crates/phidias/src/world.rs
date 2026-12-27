//! A text that plays: the scene at any time, ready to be drawn.
use crate::{lang::*, scene::*, trace::{self, Film, Opt}, post, Res};
use std::path::Path;

pub struct World { prog: Vec<St>, pub maker: Maker, pub look: Look, /** how many boards there are to cut */ pub boards: usize, /** where it is seen from, when the text does not say */ pub from: Option<Camera>, pub scene: Option<Scene>, sky: Option<Sky>, pub lines: Vec<u32>, /** goes up when the shapes are made again from nothing */ pub age: u32 }
/// A room lit like a photographer's, when the text says nothing about light.
fn unlit() -> Sky { Sky::studio(1.0) }
impl World {
    pub fn new(text: &str) -> Res<World> { let mut w = World { prog: parse(text)?, maker: Maker::default(), look: Look::default(), boards: 0, from: None, scene: None, sky: None, lines: vec![], age: 0 }; w.first()?; Ok(w) }
    /// The same, with the files that the text names, looked up next to it.
    pub fn open(text: &str, dir: &Path) -> Res<World> { let mut w = World { prog: parse(text)?, maker: Maker::default(), look: Look::default(), boards: 0, from: None, scene: None, sky: None, lines: vec![], age: 0 }; files(&w.prog, &mut |f| if let Ok(d) = std::fs::read(dir.join(f)) { w.maker.files.insert(f.to_string(), d); }); w.first()?; Ok(w) }
    /// New words, keeping the shapes already made.
    pub fn change(&mut self, text: &str) -> Res<()> { let p = parse(text)?; let was = std::mem::replace(&mut self.prog, p); self.first().inspect_err(|_| self.prog = was) }
    fn first(&mut self) -> Res<()> { let s = play(&self.prog, 0.0, &mut self.maker)?; self.look = s.look; self.boards = s.boards.len(); self.from = (!s.aimed).then_some(s.cam); Ok(()) }
    pub fn frames(&self) -> usize { ((self.look.secs * self.look.fps).round() as usize).max(1) }
    pub fn stage(&mut self, t: f32) -> Res<Stage> { play(&self.prog, t, &mut self.maker) }
    /// Put everything where it is at `t`. With `blur`, what moves while the shutter is open is seen moving.
    pub fn at(&mut self, t: f32, blur: bool) -> Res<&mut Scene> {
        if self.maker.shapes.roots.len() > 1500 { let f = std::mem::take(&mut self.maker.files); self.maker = Maker { files: f, ..Default::default() }; self.age += 1 } // sizes that change with the time leave many shapes behind
        let a = play(&self.prog, t, &mut self.maker)?; let open = a.look.shutter / a.look.fps; let b = if blur && open > 0.0 && a.look.secs > 0.0 { play(&self.prog, t + open, &mut self.maker).ok() } else { None }; let later: std::collections::HashMap<u64, &Thing> = b.iter().flat_map(|b| &b.things).map(|x| (x.key, x)).collect();
        let mut mats: Vec<Mat> = vec![]; let mut objs = vec![]; self.lines.clear();
        for x in &a.things { if x.m.det().abs() < 1e-18 { continue } let k = mats.iter().rposition(|m| *m == x.mat).unwrap_or_else(|| { mats.push(x.mat); mats.len() - 1 }); let mut o = Obj::new(x.shape, k, x.m); if let Some(y) = later.get(&x.key) { if y.shape == x.shape && y.m.det().abs() >= 1e-18 { o = o.to(y.m) } } o.hidden = x.hidden; o.grain = x.grain; o.tag = x.line; self.lines.push(x.line); objs.push(o) }
        let sky = a.sky.clone().unwrap_or_else(unlit); let same = self.sky.as_ref().is_some_and(|s| format!("{s:?}") == format!("{sky:?}")); self.look = a.look;
        let shapes = std::mem::take(&mut self.maker.shapes); let mut s = match self.scene.take() { Some(mut s) => { s.shapes = shapes; s.mats = mats; if !same { s.env = Env::new(&sky, 512); s.sky = sky.clone() } s.cam = a.cam; s.place(objs); s } None => Scene::new(shapes, mats, objs, a.cam, sky.clone()) }; s.cam = a.cam; self.sky = Some(sky); self.scene = Some(s); Ok(self.scene.as_mut().unwrap())
    }
    /// Give the shapes back before the text is played again.
    fn rest(&mut self) { if let Some(s) = self.scene.as_mut() { if !s.shapes.tris.is_empty() { self.maker.shapes = std::mem::take(&mut s.shapes) } } }
    /// One finished picture, as bytes.
    pub fn picture(&mut self, t: f32, opt: &Opt, clean: f32, clear: bool, on: &(dyn Fn() + Sync)) -> Res<(Vec<u8>, usize)> {
        self.rest(); self.at(t, true)?; let mut f = Film::new(opt.w, opt.h); trace::render(self.scene.as_ref().unwrap(), opt, &mut f, on); let look = self.look; self.rest(); let mut c = if clean > 0.0 { post::clean(&f, clean) } else { f.color() }; post::bloom(&mut c, opt.w, opt.h, look.bloom); Ok((post::bytes(&c, opt.w, look.exposure, Some(&f.alpha), clear), if clear { 4 } else { 3 }))
    }
    pub fn shapes_back(&mut self) { self.rest() }
}
fn files(p: &[St], f: &mut dyn FnMut(&str)) { for s in p { match s { St::Do { args, body, .. } => { for a in args { if let Ex::S(x) = a { if x.contains('.') { f(x) } } } if let Some(b) = body { files(b, f) } } St::Shape(_, _, b) => files(b, f), St::If(_, a, b, _) => { files(a, f); files(b, f) } St::Pixels(_, k, _, _) => for (_, b) in k { files(b, f) }, _ => {} } } }

#[cfg(test)]
mod tests {
    use super::*;
    /// Every scene of the guide, and every line of its tables, plays.
    #[test] fn the_guide_is_true() {
        let g = crate::cli::words(); let mut n = 0; for p in g.split("```phi\n").skip(1) { let s = p.split("```").next().unwrap(); let mut w = World::new(s).unwrap_or_else(|e| panic!("{e}\n{s}")); for t in [0.0, 1.1, 2.9] { let q = w.stage(t).unwrap_or_else(|e| panic!("{e}\n{s}")); assert!(q.things.len() > 2) } n += 1 } assert_eq!(n, 6);
        let words = ["box", "ball", "cylinder", "cone", "capsule", "torus", "plane", "text", "path", "tube", "lathe", "group", "repeat", "pixels", "camera", "sky", "panel", "sun", "light", "back", "film", "seconds", "shape", "sheet", "case", "board"]; let mut m = 0; for (i, c) in g.split('`').enumerate() { if i % 2 == 0 || c.contains('\n') || c.contains('…') { continue } let h = c.split(' ').next().unwrap(); if !words.contains(&h) || h == c { continue } let c = c.replace("\\|", "|"); World::new(&format!("leaf = matte green\nname = leaf\n{c}")).unwrap_or_else(|e| panic!("{e}\n{c}")); m += 1 } assert!(m > 25, "{m}");
    }
}
