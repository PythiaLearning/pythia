//! The engine for a web page: plain numbers in and out, no glue. Several of these run at once, each adding its own paths.
use crate::{post, trace::{self, Film, Opt}, world::World};
use std::cell::RefCell;

struct Web { w: Option<World>, f: Film, out: Vec<u8>, msg: String, t: f32, sent: (u32, usize) }
thread_local! { static S: RefCell<Web> = RefCell::new(Web { w: None, f: Film::default(), out: vec![], msg: String::new(), t: 0.0, sent: (u32::MAX, 0) }) }
fn with<R>(f: impl FnOnce(&mut Web) -> R) -> R { S.with(|s| f(&mut s.borrow_mut())) }
#[no_mangle] pub extern "C" fn alloc(n: usize) -> *mut u8 { let mut v = Vec::<u8>::with_capacity(n.max(1)); let p = v.as_mut_ptr(); std::mem::forget(v); p }
#[no_mangle] pub unsafe extern "C" fn dealloc(p: *mut u8, n: usize) { drop(Vec::from_raw_parts(p, 0, n.max(1))) }
#[no_mangle] pub extern "C" fn msg_ptr() -> *const u8 { with(|s| s.msg.as_ptr()) }
#[no_mangle] pub extern "C" fn msg_len() -> usize { with(|s| s.msg.len()) }
#[no_mangle] pub extern "C" fn out_ptr() -> *const u8 { with(|s| s.out.as_ptr()) }
#[no_mangle] pub extern "C" fn out_len() -> usize { with(|s| s.out.len()) }

/// Read a text. 1 when it plays, with what it says about itself; 0 with what is wrong.
#[no_mangle] pub unsafe extern "C" fn open(p: *const u8, n: usize) -> u32 {
    let t = String::from_utf8_lossy(std::slice::from_raw_parts(p, n)).into_owned();
    with(|s| { if let Some(w) = s.w.as_mut() { w.shapes_back() } let r = match s.w.as_mut() { Some(w) => w.change(&t), None => World::new(&t).map(|w| s.w = Some(w)) }; match r { Ok(()) => { let w = s.w.as_ref().unwrap(); let l = w.look; let c = w.from.map_or("null".into(), |c| format!("[{},{},{},{},{},{}]", c.at.x, c.at.y, c.at.z, c.look.x, c.look.y, c.look.z)); s.msg = format!("{{\"w\":{},\"h\":{},\"secs\":{},\"fps\":{},\"boards\":{},\"from\":{c}}}", l.w, l.h, l.secs, l.fps, w.boards); 1 } Err(e) => { s.msg = e; 0 } } })
}
/// Get ready to draw a time of the scene at a size.
#[no_mangle] pub extern "C" fn start(t: f32, w: usize, h: usize) -> u32 { with(|s| { let Some(x) = s.w.as_mut() else { return 0 }; x.shapes_back(); s.t = t; match x.at(t, true) { Ok(_) => { s.f = Film::new(w.max(1), h.max(1)); 1 } Err(e) => { s.msg = e; 0 } } }) }
/// Add paths to every pixel: the `from`th to the `from + n`th of each.
#[no_mangle] pub extern "C" fn paths(from: u32, n: u32, bounces: u32) { with(|s| { let Some(x) = s.w.as_ref().and_then(|w| w.scene.as_ref()) else { return }; let o = Opt { w: s.f.w, h: s.f.h, spp: n, from, bounces, frame: (s.t * 1000.0) as u32, ..Default::default() }; trace::render(x, &o, &mut s.f, &|| {}) }) }
/// The film so far, as numbers: light twice, colour, direction, distance, presence.
#[no_mangle] pub extern "C" fn film_out() { with(|s| { let f = &s.f; let mut v: Vec<u8> = Vec::with_capacity(f.w * f.h * 56 + 4); for l in [&f.a, &f.b, &f.albedo, &f.normal] { for p in l.iter() { for x in p.arr() { v.extend(x.to_le_bytes()) } } } for l in [&f.depth, &f.alpha] { for x in l.iter() { v.extend(x.to_le_bytes()) } } v.extend(f.far.to_le_bytes()); s.out = v }) }
/// Take a film made of the work of all, and make the picture: cleaned when `clean` is above 0.
#[no_mangle] pub unsafe extern "C" fn develop(p: *const f32, w: usize, h: usize, n: u32, clean: f32, clear: u32) {
    let k = w * h; let d = std::slice::from_raw_parts(p, k * 14 + 1); let v = |i: usize| -> Vec<crate::math::V3> { d[i * k * 3..(i + 1) * k * 3].chunks(3).map(|c| crate::math::v3(c[0], c[1], c[2])).collect() }; let f = Film { w, h, a: v(0), b: v(1), albedo: v(2), normal: v(3), depth: d[k * 12..k * 13].to_vec(), alpha: d[k * 13..k * 14].to_vec(), n, far: d[k * 14] };
    with(|s| { let l = s.w.as_ref().map(|w| w.look).unwrap_or_default(); let mut c = if clean > 0.0 { post::clean(&f, clean) } else { f.color() }; post::bloom(&mut c, w, h, l.bloom); if clear != 0 { s.out = post::bytes(&c, w, l.exposure, Some(&f.alpha), true) } else { let b = post::bytes(&c, w, l.exposure, None, false); s.out = b.chunks(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect() } })
}
/// The line of the text that made what is at this place of the picture, or 0. Its distance and place go to the message.
#[no_mangle] pub extern "C" fn pick(x: f32, y: f32, ratio: f32) -> u32 { with(|s| { let Some(q) = s.w.as_ref().and_then(|w| w.scene.as_ref()) else { return 0 }; let mut c = q.cam; c.blur = 0.0; let (o, d) = trace::eye(&c, x, y, ratio, (0.0, 0.0)); match q.hit(o, d, f32::MAX, 0.0, true) { Some(h) => { let p = o + d * h.t; s.msg = format!("[{},{},{},{}]", p.x, p.y, p.z, h.t); q.objs[h.obj as usize].tag } None => 0 } }) }
/// The camera as it stands: where it is, where it looks, its lens.
#[no_mangle] pub extern "C" fn camera() { with(|s| if let Some(q) = s.w.as_ref().and_then(|w| w.scene.as_ref()) { let c = q.cam; s.msg = format!("[{},{},{},{},{},{},{}]", c.at.x, c.at.y, c.at.z, c.look.x, c.look.y, c.look.z, c.lens) }) }
#[no_mangle] pub extern "C" fn glb() -> u32 { with(|s| { let Some(w) = s.w.as_mut() else { return 0 }; w.shapes_back(); match crate::file::glb(w) { Ok(b) => { s.out = b; 1 } Err(e) => { s.msg = e; 0 } } }) }

/// The cutting plans, one svg and one dxf for each sheet, as a list in JSON; what they hold goes to the message.
#[no_mangle] pub extern "C" fn plan() -> u32 { with(|s| { let Some(w) = s.w.as_mut() else { return 0 }; w.shapes_back(); match w.stage(0.0).and_then(|s| crate::flat::plan(&s)) { Ok(p) => { let q = |t: &str| format!("\"{}\"", t.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")); s.msg = p.to_string(); s.out = format!("[{}]", p.sheets.iter().map(|x| format!("{{\"svg\":{},\"dxf\":{}}}", q(&x.0), q(&x.1))).collect::<Vec<_>>().join(",")).into_bytes(); 1 } Err(e) => { s.msg = e; 0 } } }) }

/// The scene as a graphics card wants it: lists of numbers one after the other, and in the message where each of them starts.
#[no_mangle] pub extern "C" fn card(all: u32) -> u32 { with(|s| { if all != 0 { s.sent = (u32::MAX, 0) } let age = s.w.as_ref().map_or(0, |w| w.age); let Some(q) = s.w.as_ref().and_then(|w| w.scene.as_ref()) else { return 0 }; let (b, m) = crate::card::pack(q, s.t, s.f.w, s.f.h, s.sent == (age, q.shapes.tris.len())); s.sent = (age, q.shapes.tris.len()); s.out = b; let l = s.w.as_ref().unwrap().look; s.msg = format!("{{{},\"exposure\":{},\"bloom\":{}}}", m.iter().map(|x| format!("\"{}\":[{},{}]", x.0, x.1, x.2)).collect::<Vec<_>>().join(","), l.exposure, l.bloom); 1 }) }

/// Sentences, one on each line, into the text of a scene. The message says what was understood.
#[no_mangle] pub unsafe extern "C" fn say(p: *const u8, n: usize) -> u32 {
    let t = String::from_utf8_lossy(std::slice::from_raw_parts(p, n)).into_owned(); let l: Vec<&str> = t.lines().collect(); let q = |t: &str| format!("\"{}\"", t.replace('\\', "\\\\").replace('"', "\\\"").replace(|c: char| c.is_control(), " ")); let list = |v: Vec<String>| format!("[{}]", v.join(","));
    with(|s| match crate::say::say(&l) { Ok(a) => { s.msg = format!("{{\"french\":{},\"kept\":{},\"moves\":{},\"things\":{},\"unknown\":{},\"near\":{}}}", a.french, a.kept, a.moves, list(a.things.iter().map(|x| q(x)).collect()), list(a.unknown.iter().map(|x| q(x)).collect()), list(a.near.iter().map(|x| format!("[{},{}]", q(&x.0), q(&x.1))).collect())); s.out = a.text.into_bytes(); 1 } Err(e) => { s.msg = e; 0 } })
}
