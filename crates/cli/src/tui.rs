//! `pythia` on its own: the whole thing in a terminal. Pick a model, talk to it, correct it, and it learns.
//! What has been said scrolls up like any terminal output; only the last few lines (what is being written,
//! the box, the hints) are redrawn. The model runs on its own thread, see `brain`.
use pythia_read::skill::Deck;
use crate::brain::{self, Ask, Card, Choice, Compute, Kind, Tell};
use crossterm::{cursor, event::{self, Event, KeyCode, KeyEventKind, KeyModifiers}, execute, queue, terminal};
use pythia_agent::{chain::{self, Report}, judge};
use serde_json::{json, Value};
use std::{io::{stdout, IsTerminal, Write}, path::PathBuf, sync::{atomic::{AtomicBool, Ordering}, mpsc::{channel, Receiver, Sender}, Arc}, time::{Duration, Instant, SystemTime, UNIX_EPOCH}};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

// ---------- colour ----------
type C = (u8, u8, u8);
const HOT: C = (255, 79, 0); const WARM: C = (255, 138, 76); const DIM: C = (139, 142, 150); const FAINT: C = (84, 87, 95); const GREEN: C = (76, 195, 138);
#[derive(Clone, Copy, PartialEq)] enum Depth { None, Some256, Full }
fn depth() -> Depth {
    let v = |k: &str| std::env::var(k).unwrap_or_default();
    if !v("NO_COLOR").is_empty() { return Depth::None }
    if cfg!(windows) || v("COLORTERM").contains("truecolor") || v("COLORTERM").contains("24bit") || !v("WT_SESSION").is_empty() || ["iTerm.app", "WezTerm", "vscode", "ghostty"].contains(&v("TERM_PROGRAM").as_str()) || v("TERM").contains("kitty") { Depth::Full } else { Depth::Some256 }
}
fn code(c: C, d: Depth, back: bool) -> String {
    let k = if back { 48 } else { 38 };
    match d {
        Depth::None => String::new(), Depth::Full => format!("\x1b[{k};2;{};{};{}m", c.0, c.1, c.2),
        Depth::Some256 => {
            let near = |v: u8| if v < 48 { 0 } else if v < 115 { 1 } else { ((v as u16 - 35) / 40).min(5) as u8 }; let (r, g, b) = (near(c.0), near(c.1), near(c.2));
            let (mx, mn) = (c.0.max(c.1).max(c.2), c.0.min(c.1).min(c.2)); let n = if mx - mn < 14 { let a = (c.0 as u16 + c.1 as u16 + c.2 as u16) / 3; if a < 8 { 16 } else if a > 238 { 231 } else { 232 + ((a - 8) / 10) as u8 } } else { 16 + 36 * r + 6 * g + b }; format!("\x1b[{k};5;{n}m")
        }
    }
}
fn mix(a: C, b: C, k: f32) -> C { let k = k.clamp(0.0, 1.0); let f = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * k).round() as u8; (f(a.0, b.0), f(a.1, b.1), f(a.2, b.2)) }

/// A line as it will be printed, and how many columns it takes.
#[derive(Clone, Default)] struct Line { s: String, w: usize }
struct Pen { d: Depth }
impl Pen {
    fn put(&self, l: &mut Line, t: &str, c: Option<C>, bold: bool) {
        if self.d == Depth::None { l.s.push_str(t) } else {
            let mut o = String::new(); if bold { o.push_str("\x1b[1m") } if let Some(c) = c { o.push_str(&code(c, self.d, false)) }
            if o.is_empty() { l.s.push_str(t) } else { l.s.push_str(&o); l.s.push_str(t); l.s.push_str("\x1b[0m") }
        }
        l.w += t.width();
    }
    fn line(&self, parts: &[(&str, Option<C>, bool)]) -> Line { let mut l = Line::default(); for (t, c, b) in parts { self.put(&mut l, t, *c, *b) } l }
}

// ---------- Pyth ----------
const PYTH: [&str; 22] = ["        ######", "      ##########", "     ############", "    ##############", "    ###oo####oo###", "    ###oo####oo###", "     ############", "      ##########", "       ########", "        ######", "         ####", "       ## oo", "      ## o  o", "      ##", "      ##", "       ##", "        ##", "       #########", "      ###########", "  #  ##         ##", "   ## ###########", "     ###########"];
const NAME: [&str; 6] = ["####   #   #  #####  #   #  ###   ### ", "#   #  #   #    #    #   #   #   #   #", "#   #   # #     #    #   #   #   #   #", "####     #      #    #####   #   #####", "#        #      #    #   #   #   #   #", "#        #      #    #   #  ###  #   #"];
/// Two pixels per character, one above the other. `on` tells which pixels are there yet.
fn pixels(p: &Pen, art: &[&str], on: impl Fn(usize, usize) -> bool, blink: bool) -> Vec<Line> {
    let w = art.iter().map(|r| r.len()).max().unwrap_or(0); let at = |y: usize, x: usize| art.get(y).and_then(|r| r.as_bytes().get(x)).filter(|_| on(y, x)).map(|c| if *c == b'o' { if p.d == Depth::None { if y < 6 { 0 } else { 1 } } else if blink && y < 6 { 1 } else { 2 } } else if *c == b'#' { 1 } else { 0 }).unwrap_or(0);
    (0..art.len()).step_by(2).map(|y| {
        let mut l = Line::default();
        for x in 0..w {
            match (at(y, x), at(y + 1, x)) {
                (0, 0) => p.put(&mut l, " ", None, false), (1, 1) => p.put(&mut l, "█", None, false), (2, 2) => p.put(&mut l, "█", Some(HOT), false),
                (1, 0) => p.put(&mut l, "▀", None, false), (0, 1) => p.put(&mut l, "▄", None, false), (2, 0) => p.put(&mut l, "▀", Some(HOT), false), (0, 2) => p.put(&mut l, "▄", Some(HOT), false),
                (a, _) => { if p.d == Depth::None { l.s.push('█') } else { l.s.push_str(&format!("{}{}\x1b[0m", code(HOT, p.d, true), if a == 1 { "▀" } else { "▄" })) } l.w += 1 }
            }
        }
        l
    }).collect()
}

// ---------- text ----------
/// An answer as lines: words wrapped, with the little Markdown that models write. Only the last line can still change.
fn layout(p: &Pen, text: &str, width: usize) -> Vec<Line> {
    #[derive(Clone, Copy, PartialEq)] struct S { bold: bool, code: bool, dim: bool }
    let (mut out, mut s, mut fence) = (vec![], S { bold: false, code: false, dim: false }, false); let style = |s: S| (if s.code { Some(WARM) } else if s.dim { Some(FAINT) } else { None }, s.bold);
    let text = text.replace("<think>", "\u{1}").replace("</think>", "\u{2}\n"); let text = text.trim_start_matches('\n');
    for raw in text.split('\n') {
        let t = raw.trim_start();
        if t.starts_with("```") { fence = !fence; continue }
        let mut l = Line::default(); let mut hang = 0;
        if fence { let mut left = raw; loop { let mut n = 0; let mut w = 0; for c in left.chars() { let k = c.width().unwrap_or(0); if w + k + 2 > width { break } w += k; n += c.len_utf8() } let mut l = Line::default(); p.put(&mut l, "│ ", Some(FAINT), false); p.put(&mut l, &left[..n], Some(WARM), false); out.push(l); left = &left[n..]; if left.is_empty() || n == 0 { break } } continue }
        let mut body = raw.to_string();
        if let Some(h) = t.strip_prefix("### ").or(t.strip_prefix("## ")).or(t.strip_prefix("# ")) { s.bold = true; body = h.into() }
        else if let Some(b) = t.strip_prefix("- ").or(t.strip_prefix("* ")).or(t.strip_prefix("• ")) { let pad = raw.len() - t.len(); p.put(&mut l, &" ".repeat(pad.min(6)), None, false); p.put(&mut l, "■ ", Some(HOT), false); hang = pad.min(6) + 2; body = b.into() }
        else if let Some((n, b)) = t.split_once(". ").filter(|(n, _)| !n.is_empty() && n.len() < 3 && n.bytes().all(|c| c.is_ascii_digit())) { p.put(&mut l, &format!("{n}. "), Some(HOT), false); hang = n.len() + 2; body = b.into() }
        let mut word: Vec<(String, S)> = vec![]; let mut gap = false; let heading = s.bold && t.starts_with('#');
        let flush = |word: &mut Vec<(String, S)>, l: &mut Line, gap: &mut bool, out: &mut Vec<Line>| {
            let w: usize = word.iter().map(|x| x.0.width()).sum(); if w == 0 { word.clear(); return }
            if l.w > hang && l.w + *gap as usize + w > width { out.push(std::mem::take(l)); p.put(l, &" ".repeat(hang), None, false); } else if *gap && l.w > hang { p.put(l, " ", None, false) }
            for (t, s) in word.drain(..) { let (c, b) = style(s); let mut cur = String::new(); for ch in t.chars() { if l.w + cur.width() + ch.width().unwrap_or(0) > width { p.put(l, &cur, c, b); cur.clear(); out.push(std::mem::take(l)); p.put(l, &" ".repeat(hang), None, false) } cur.push(ch) } p.put(l, &cur, c, b) }
            *gap = false;
        };
        let cs: Vec<char> = body.chars().collect(); let mut i = 0;
        while i < cs.len() {
            let c = cs[i];
            if c == '\u{1}' { s.dim = true } else if c == '\u{2}' { s.dim = false }
            else if c == '`' { s.code = !s.code } else if c == '*' && cs.get(i + 1) == Some(&'*') && !s.code { s.bold = !s.bold; i += 1 }
            else if c == ' ' || c == '\t' { flush(&mut word, &mut l, &mut gap, &mut out); gap = true }
            else { match word.last_mut() { Some((t, x)) if *x == s => t.push(c), _ => word.push((c.to_string(), s)) } }
            i += 1;
        }
        flush(&mut word, &mut l, &mut gap, &mut out); out.push(l); s.code = false; if heading { s.bold = false }
    }
    out
}

// ---------- the screen ----------
struct Screen { w: usize, h: usize, row: usize, p: Pen, wide: Vec<usize> }
impl Screen {
    fn new() -> Screen { let (w, h) = terminal::size().unwrap_or((80, 24)); Screen { w: w.max(30) as usize, h: h.max(10) as usize, row: 0, p: Pen { d: depth() }, wide: vec![] } }
    fn wipe(&mut self, o: &mut impl Write) { if self.row > 0 { queue!(o, cursor::MoveUp(self.row as u16)).ok(); } queue!(o, cursor::MoveToColumn(0), terminal::Clear(terminal::ClearType::FromCursorDown)).ok(); self.row = 0 }
    /// A narrower window folds the lines already there: find the top of the live part again.
    fn resize(&mut self, w: usize, h: usize) { if w > 0 && w < self.w { let r = self.row; self.row = (0..r).map(|i| self.wide.get(i).map_or(1, |x| x.div_ceil(w).max(1))).sum::<usize>().min(h.saturating_sub(1)) } self.w = w.max(30); self.h = h.max(10) }
    /// Lines that stay, then the live part under them with the cursor at (row, column), or hidden.
    fn show(&mut self, keep: &[Line], live: &[Line], at: Option<(usize, usize)>) {
        let mut o = std::io::BufWriter::new(stdout().lock()); queue!(o, terminal::BeginSynchronizedUpdate, cursor::Hide).ok(); self.wipe(&mut o);
        for l in keep { write!(o, "{}\r\n", l.s).ok(); }
        let live = &live[live.len().saturating_sub(self.h - 1)..];
        for (i, l) in live.iter().enumerate() { if i > 0 { write!(o, "\r\n").ok(); } write!(o, "{}", clip(l, self.w - 1)).ok(); }
        let end = live.len().saturating_sub(1); self.row = end; self.wide = live.iter().map(|l| l.w).collect();
        if let Some((r, c)) = at { let r = r.min(end); if end > r { queue!(o, cursor::MoveUp((end - r) as u16)).ok(); } queue!(o, cursor::MoveToColumn(c.min(self.w - 1) as u16), cursor::Show).ok(); self.row = r }
        queue!(o, terminal::EndSynchronizedUpdate).ok(); o.flush().ok();
    }
}

/// A line cut at the width of the window: a folded one would break the count of the lines to redraw.
fn clip(l: &Line, w: usize) -> std::borrow::Cow<'_, str> {
    if l.w <= w { return (&l.s).into() } let (mut o, mut n, mut esc) = (String::new(), 0, false);
    for c in l.s.chars() { if c == '\x1b' { esc = true } if esc { o.push(c); if c == 'm' { esc = false } continue } n += c.width().unwrap_or(0); if n <= w { o.push(c) } } o.into()
}

// ---------- the app ----------
const CMDS: [(&str, &str); 21] = [("/read", "ask a document: /read lease.pdf. It is read here and stays here"), ("/check", "check a token on Robinhood Chain: paste its contract"), ("/keep", "you would keep this token: /keep and why, if you like"), ("/pass", "you would pass on it: /pass insiders sold. It learns how you judge"), ("/rules", "what you accept in a token"), ("/rule", "change one: /rule wallet 3"), ("/key", "your own Blockscout key, to also follow where the ether of each wallet came from"), ("/fix", "write the answer it should have given"), ("/teach", "train your corrections into the model"), ("/again", "ask the last question in an empty chat"), ("/good", "keep this answer as an example to learn from"), ("/new", "start an empty chat"), ("/chats", "go back to a chat you had here or in the app"), ("/base", "hear the model from before the training, or yours again"), ("/model", "change model"), ("/system", "tell it who it is: /system You are a pirate"), ("/temp", "how free it is, from 0 to 1.5: /temp 0.7"), ("/name", "name this version: /name Pyth"), ("/export", "one GGUF file for Ollama and LM Studio"), ("/help", "every command"), ("/quit", "leave; your chat is kept")];
#[derive(PartialEq, Clone, Copy)] enum Mode { Pick, Wait, Idle, Say, Fix, Learn, Check }
/// An answer keeps every version it had, in the app's own form: what the model said, then what it should have said.
struct Msg { user: bool, text: String, alts: Vec<Value>, at: usize, done: bool, /** the passages of the documents that went with it */ given: Value }
impl Msg { fn lesson(&self) -> bool { self.alts.get(self.at).map_or(false, |a| a["lesson"].is_string()) } }
struct App {
    sc: Screen, ask: Sender<Ask>, tell: Receiver<Tell>, stop: Arc<AtomicBool>, mode: Mode, card: Card, picks: Vec<Choice>, sel: usize, input: Vec<char>, cur: usize, hist: Vec<String>, back: usize, menu: usize,
    msgs: Vec<Msg>, id: String, chat: Value, resume: Option<PathBuf>, max: usize, system: String, temp: f32, base: bool, text: String, printed: usize, tokens: usize, rate: f64, used: usize, wait: String, bar: f32, step: usize, read: bool, secs: f64, moved: Vec<f32>, t0: Instant, taught: bool, last_q: String, quit: bool, keep: Vec<Line>, warned: bool, opened: bool, queued: bool, old: bool, tells: Sender<Tell>, paste: String, report: Option<Report>, last: Option<serde_json::Value>, halt: Arc<AtomicBool>, docs: Vec<Value>, from: usize,
}
/// How a message is shown: a token's report is long, and was just printed.
fn shown(t: &str) -> String { match t.strip_prefix("Token ").and_then(|x| x.split_once(" on Robinhood Chain")) { Some((n, _)) => format!("What do you make of {n}?"), None => t.into() } }
fn stamp() -> u128 { SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0) }
fn group(n: usize) -> String { let s = n.to_string(); let mut o = String::new(); for (i, c) in s.chars().enumerate() { if i > 0 && (s.len() - i) % 3 == 0 { o.push(',') } o.push(c) } o }
fn human(n: usize) -> String { if n >= 1_000_000_000 { format!("{:.2} billion", n as f64 / 1e9) } else { format!("{:.1} million", n as f64 / 1e6) } }

impl App {
    fn width(&self) -> usize { (self.sc.w - 2).min(96) }
    fn say(&mut self, l: Line) { self.keep.push(l) }
    fn note(&mut self, t: &str, c: C) { let w = self.width() - 2; for (i, x) in layout(&self.sc.p, t, w - 2).into_iter().enumerate() { let mut l = Line::default(); self.sc.p.put(&mut l, if i == 0 { "  ■ " } else { "    " }, Some(c), false); let plain = x; l.s.push_str(&plain.s); l.w += plain.w; self.keep.push(l) } self.keep.push(Line::default()) }

    /// Pyth and the name, assembling tile by tile the first time.
    fn hello(&mut self, anim: bool) {
        let (p, w) = (Pen { d: self.sc.p.d }, self.sc.w); let side = w >= 62; let ver = env!("CARGO_PKG_VERSION");
        let frame = |k: f32, blink: bool| -> Vec<Line> {
            let on = |y: usize, x: usize| { let h = ((x * 7919 + y * 104729) % 97) as f32 / 97.0; k >= 1.0 || h * 0.55 + (21 - y.min(21)) as f32 / 21.0 * 0.45 < k };
            let a = pixels(&p, &PYTH, on, blink); if !side { return a }
            let n = pixels(&p, &NAME, |y, x| k >= 1.0 || (x as f32 / 38.0) * 0.8 + (y as f32) * 0.02 < k, false); let mut r: Vec<Line> = vec![Line::default(); 2]; r.extend(n); r.push(Line::default());
            if k >= 0.9 { r.push(p.line(&[("Talk to a model on this computer.", None, true)])); r.push(p.line(&[("Correct it, and it learns, right here.", Some(DIM), false)])); r.push(Line::default()); r.push(p.line(&[(&format!("version {ver} · open source · /help"), Some(FAINT), false)])) }
            a.into_iter().enumerate().map(|(i, mut l)| { let pad = 21usize.saturating_sub(l.w) + 3; p.put(&mut l, &" ".repeat(pad), None, false); if let Some(x) = r.get(i) { l.s.push_str(&x.s); l.w += x.w } let mut o = Line::default(); p.put(&mut o, " ", None, false); o.s.push_str(&l.s); o.w += l.w; o }).collect()
        };
        if anim && p.d != Depth::None { for i in 0..=16 { self.sc.show(&[], &frame(i as f32 / 16.0, false), None); std::thread::sleep(Duration::from_millis(34)) } for b in [true, false] { std::thread::sleep(Duration::from_millis(if b { 260 } else { 90 })); self.sc.show(&[], &frame(1.0, b), None) } }
        let mut f = vec![Line::default()]; f.extend(frame(1.0, false)); f.push(Line::default()); self.keep.extend(f);
    }
    fn about(&mut self) {
        let c = self.card.clone(); let p = Pen { d: self.sc.p.d }; let row = |k: &str, v: String| { let mut l = Line::default(); p.put(&mut l, &format!("  {k:<9}"), Some(FAINT), false); p.put(&mut l, &v, None, false); l };
        let mut h = Line::default(); p.put(&mut h, "  ■ ■  ", Some(HOT), false); p.put(&mut h, &c.name, None, true); if c.trained { p.put(&mut h, &format!("  your version of {}", c.base), Some(DIM), false) } self.say(h);
        self.say(row("weights", format!("{}, {} layers", human(c.params), c.layers))); self.say(row("holds", format!("{} tokens at once", group(c.context)))); self.say(row("runs on", c.device.clone())); self.say(Line::default());
        if !c.chat { self.note("This model only continues text: it was never taught to hold a conversation. For a real chat, /model and pick one that ends in Instruct or it.", HOT) }
    }
    fn open(&mut self, c: Choice) { self.wait = match c.kind { Kind::Get => format!("Getting {}", c.name), _ => format!("Opening {}", c.name) }; self.bar = 0.0; self.t0 = Instant::now(); self.mode = Mode::Wait; self.stop.store(false, Ordering::SeqCst); self.ask.send(Ask::Open(c)).ok(); }
    fn pick(&mut self) { self.old = !brain::chats().is_empty(); self.picks = brain::choices(); self.sel = 0; self.mode = Mode::Pick }

    fn fixes(&self) -> usize { self.msgs.iter().filter(|m| m.lesson() && !m.done).count() }
    fn send(&mut self, q: String) {
        let w = self.width() - 4; let p = Pen { d: self.sc.p.d };
        for (i, x) in wrap(&shown(&q), w).into_iter().enumerate() { let l = p.line(&[(if i == 0 { "  ■ " } else { "    " }, Some(HOT), false), (&x, None, true)]); self.say(l) } self.say(Line::default()); self.report = None;
        self.last_q = q.clone(); self.msgs.push(Msg { user: true, text: q, alts: vec![], at: 0, done: false, given: Value::Null }); self.taught = false; self.text.clear(); self.printed = 0; self.tokens = 0; self.mode = Mode::Say; self.t0 = Instant::now();
        let msgs = self.msgs.iter().map(|m| json!({"role": if m.user { "user" } else { "assistant" }, "content": m.text, "given": m.given})).collect(); self.stop.store(false, Ordering::SeqCst); let docs = if self.docs.is_empty() { None } else { Some(self.shelf()) };
        self.ask.send(Ask::Chat { msgs, system: self.system.clone(), max: self.max, temp: self.temp, base: self.base, seed: stamp() as u64, docs, from: self.from }).ok();
    }
    /// Where the documents of this chat are kept, for the app too.
    fn shelf(&self) -> PathBuf { brain::home().join("read").join(&self.id) }
    fn open_document(&mut self, f: &str) {
        let f = f.trim().trim_matches(['"', '\'']).replace("\\ ", " "); if f.is_empty() { return self.note("Write a file after it, or drop one on this window: /read lease.pdf", HOT) } let p = match f.strip_prefix("~/") { Some(r) => std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default().join(r), None => PathBuf::from(&f) };
        self.wait = format!("Opening {}", p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or(f)); self.bar = 0.0; self.mode = Mode::Wait; self.t0 = Instant::now(); self.ask.send(Ask::Read { file: p, dir: self.shelf() }).ok();
    }
    fn teach(&mut self) {
        if self.fixes() == 0 { return self.note("Nothing to teach yet. When an answer is wrong, /fix lets you write the right one.", HOT) }
        let last = self.msgs.iter().rposition(|m| m.lesson()).unwrap(); let mut v: Vec<Value> = if self.system.is_empty() { vec![] } else { vec![json!({"role": "system", "content": self.system})] };
        v.extend(self.msgs[..=last].iter().map(|m| if m.user { json!({"role": "user", "content": m.text}) } else { json!({"role": "assistant", "content": m.text, "weight": m.lesson() as u8}) }));
        self.mode = Mode::Learn; self.bar = 0.0; self.step = 0; self.read = true; self.moved.clear(); self.t0 = Instant::now(); self.base = false; self.stop.store(false, Ordering::SeqCst); self.ask.send(Ask::Teach(vec![json!({"chat": self.id, "messages": v})])).ok();
    }
    /// The chat, kept where the desktop app keeps its own, in the same form.
    fn store(&mut self) {
        if self.msgs.is_empty() { return } let d = brain::home().join("chats"); std::fs::create_dir_all(&d).ok(); let t = stamp() as u64;
        let m: Vec<Value> = self.msgs.iter().map(|m| if m.user { json!({"role": "user", "content": m.text, "given": m.given}) } else { json!({"role": "assistant", "alts": m.alts, "at": m.at}) }).collect();
        if !self.chat.is_object() { let title: String = shown(&self.msgs[0].text).split_whitespace().collect::<Vec<_>>().join(" ").chars().take(60).collect(); self.chat = json!({"title": title, "created": t}) }
        let c = &mut self.chat; c["updated"] = json!(t); c["model"] = json!(self.card.name); c["dir"] = json!(self.card.dir); c["opt"] = json!({"system": self.system, "temp": (self.temp as f64 * 100.0).round() / 100.0, "max": self.max}); c["messages"] = json!(m); c["docs"] = json!(self.docs); c["from"] = json!(self.from);
        let f = d.join(format!("{}.json", self.id)); let tmp = f.with_extension("tmp"); if std::fs::write(&tmp, serde_json::to_string_pretty(c).unwrap()).is_ok() { std::fs::rename(&tmp, &f).ok(); }
    }
    /// A chat from before, printed again and ready to go on.
    fn load(&mut self, f: PathBuf) {
        let Some(c) = std::fs::read_to_string(&f).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok()) else { return self.note("This chat could not be read.", HOT) };
        self.msgs = c["messages"].as_array().into_iter().flatten().filter_map(|m| if m["role"] == "user" { Some(Msg { user: true, text: m["content"].as_str()?.into(), alts: vec![], at: 0, done: false, given: m["given"].clone() }) } else { let a = m["alts"].as_array()?.clone(); let at = (m["at"].as_u64().unwrap_or(0) as usize).min(a.len().checked_sub(1)?); Some(Msg { user: false, text: a[at]["content"].as_str()?.into(), alts: a, at, done: self.card.trained, given: Value::Null }) }).collect(); self.docs = c["docs"].as_array().cloned().unwrap_or_default(); self.from = c["from"].as_u64().unwrap_or(0) as usize;
        self.id = f.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(); self.system = c["opt"]["system"].as_str().unwrap_or("").into(); self.used = 0; self.base = false; self.taught = false; let l = self.rule(c["title"].as_str().unwrap_or("chat")); self.say(l); self.say(Line::default()); self.chat = c;
        let (p, w) = (Pen { d: self.sc.p.d }, self.width() - 4); let mut o = vec![];
        for m in &self.msgs {
            if m.user { self.last_q = m.text.clone(); for (i, x) in wrap(&shown(&m.text), w).into_iter().enumerate() { o.push(p.line(&[(if i == 0 { "  ■ " } else { "    " }, Some(HOT), false), (&x, None, true)])) } }
            else { for x in layout(&p, &m.text, w) { let mut l = p.line(&[(if m.lesson() { "  ▌ " } else { "    " }, Some(HOT), false)]); l.s.push_str(&x.s); l.w += x.w; o.push(l) } } o.push(Line::default());
        }
        self.keep.extend(o)
    }
    fn fresh(&mut self) { self.store(); if self.msgs.is_empty() && !self.docs.is_empty() { std::fs::remove_dir_all(self.shelf()).ok(); } self.docs.clear(); self.from = 0; self.msgs.clear(); self.chat = Value::Null; self.id = format!("t{:x}", stamp()); self.used = 0; self.taught = false; let l = self.rule("empty chat"); self.say(l); self.say(Line::default()) }
    fn rule(&self, t: &str) -> Line { let w = self.width(); let p = &self.sc.p; let n = w.saturating_sub(t.width() + 6); p.line(&[("  ── ", Some(FAINT), false), (t, Some(DIM), false), (" ", None, false), (&"─".repeat(n), Some(FAINT), false)]) }

    // ---------- a token ----------
    fn check(&mut self, a: &str) {
        let Some(a) = chain::find_address(a) else { return self.note("Paste the token's contract after it: /check 0x…", HOT) };
        self.halt = Arc::new(AtomicBool::new(false)); self.wait = "the token".into(); self.t0 = Instant::now(); self.mode = Mode::Check; brain::check(a, self.tells.clone(), self.halt.clone());
    }
    /// The supply as a hundred squares, then every check, then how many rules are broken.
    fn show_report(&mut self, r: &Report) {
        let p = Pen { d: self.sc.p.d }; let w = self.width() - 6; let price = match (r.facts["market_cap_usd"].as_f64(), r.facts["liquidity_usd"].as_f64()) { (Some(m), Some(l)) => format!("  {} cap · {} liquidity", chain::usd(m), chain::usd(l)), (Some(m), None) => format!("  {} cap", chain::usd(m)), _ => String::new() };
        self.say(p.line(&[("  ■ ■  ", Some(HOT), false), (&r.name, None, true), (&format!("  {}", r.symbol), Some(DIM), false), (&price, Some(DIM), false)])); self.say(p.line(&[(&format!("       {}", r.address), Some(FAINT), false)])); self.say(Line::default());
        const KINDS: [(&str, &str, C); 7] = [("deployer", "the deployer", HOT), ("linked", "linked to the deployer", WARM), ("wallet", "wallets above 0.5%", (236, 236, 232)), ("contract", "other contracts", (170, 160, 210)), ("pool", "the pool", (92, 120, 160)), ("locked", "locked", GREEN), ("burn", "burned", (52, 54, 60))];
        let map: Vec<(&str, f64)> = r.facts["map"].as_array().into_iter().flatten().map(|h| (h["kind"].as_str().unwrap_or(""), h["pct"].as_f64().unwrap_or(0.0))).collect(); let sum = |k: &str| map.iter().filter(|h| h.0 == k && (k != "wallet" || h.1 >= 0.5)).map(|h| h.1).sum::<f64>();
        let mut parts: Vec<(&str, f64, C)> = KINDS.iter().map(|k| (k.1, sum(k.0), k.2)).filter(|x| x.1 >= 0.05).collect(); let rest = (100.0 - parts.iter().map(|x| x.1).sum::<f64>()).max(0.0); parts.push(("everyone else", rest, (112, 115, 124)));
        let mut cells: Vec<C> = vec![]; let mut acc = 0.0; for x in &parts { acc += x.1; while (cells.len() as f64) < acc.round() && cells.len() < 100 { cells.push(x.2) } } while cells.len() < 100 { cells.push(parts.last().unwrap().2) }
        if p.d != Depth::None {
            let side = w >= 78; let rows = 4.max(if side { parts.len() } else { 0 }); let legend = |x: &(&str, f64, C)| p.line(&[("■ ", Some(x.2), false), (&format!("{:>5}  ", if x.1 >= 10.0 { format!("{:.0}%", x.1) } else { format!("{:.1}%", x.1) }), None, false), (x.0, Some(DIM), false)]);
            for i in 0..rows { let mut l = p.line(&[("    ", None, false)]); for c in 0..25 { match cells.get(i * 25 + c) { Some(k) if i < 4 => p.put(&mut l, "■ ", Some(*k), false), _ => p.put(&mut l, "  ", None, false) } } if side { if let Some(x) = parts.get(i) { p.put(&mut l, "  ", None, false); let g = legend(x); l.s.push_str(&g.s); l.w += g.w } } self.say(l) }
            if !side { self.say(Line::default()); for x in &parts { let g = legend(x); let mut l = p.line(&[("    ", None, false)]); l.s.push_str(&g.s); l.w += g.w; self.say(l) } }
            self.say(p.line(&[("    One square is 1% of the supply", Some(FAINT), false)])); self.say(Line::default());
        }
        for c in &r.checks {
            let (mark, col) = match c.state() { "ok" => ("■", GREEN), "flag" => ("■", HOT), "note" => ("·", DIM), _ => ("?", FAINT) }; let head = format!("{:<17}", c.title);
            for (i, x) in wrap(&c.text, w.saturating_sub(19).max(20)).into_iter().enumerate() { let l = p.line(&[(&if i == 0 { format!("  {mark} ") } else { "    ".into() }, Some(col), false), (&if i == 0 { head.clone() } else { " ".repeat(17) }, None, i == 0), (&x, Some(if c.state() == "flag" { (236, 236, 232) } else { DIM }), false)]); self.say(l) }
        }
        self.say(Line::default()); let n = r.flags(); let desk = brain::desk(); self.last = Some(desk.file(r)); let mine = match desk.called(&r.address) { Some(c) => Some(format!("You {} it{}.", if c.keep { "kept" } else { "passed on" }, if c.why.is_empty() { String::new() } else { format!(": {}", c.why) })), None => desk.guess(&r.facts).map(|g| g.text()) };
        for (i, x) in wrap(&r.verdict(), w).into_iter().enumerate() { let l = p.line(&[(if i == 0 { "  ■ " } else { "    " }, Some(if n == 0 { GREEN } else { HOT }), false), (&x, None, true)]); self.say(l) }
        let k = &r.facts["risk"]; if let Some(sc) = k["score"].as_u64() {
            let l = p.line(&[("  ■ ", Some(if sc <= 3 { GREEN } else if sc <= 6 { WARM } else { HOT }), false), (&format!("Risk {sc} of 10, by your rules"), None, true)]); self.say(l);
            for x in k["lines"].as_array().into_iter().flatten().filter(|l| l["points"].as_f64().unwrap_or(0.0) > 0.0) { let t = format!("+{:.1}  {}", x["points"].as_f64().unwrap_or(0.0), x["title"].as_str().unwrap_or("")); let l = p.line(&[("    ", None, false), (&t, Some(FAINT), false)]); self.say(l) }
        }
        if let Some(t) = &mine { for (i, x) in wrap(t, w).into_iter().enumerate() { let l = p.line(&[(if i == 0 { "  ■ " } else { "    " }, Some(WARM), false), (&x, None, false)]); self.say(l) } }
        let l = p.line(&[(if mine.is_some() { "    /keep or /pass to tell it what you think" } else { "    What would you do? /keep or /pass, and why. It learns how you judge." }, Some(FAINT), false)]); self.say(l); self.say(Line::default());
    }
    /// The user's own call on the token shown last.
    fn judge(&mut self, keep: bool, why: &str) {
        let Some(r) = self.last.clone() else { return self.note("Check a token first: paste its contract.", HOT) }; let mut d = brain::desk(); let name = r["name"].as_str().unwrap_or("it").to_string();
        match d.call(&r, Some(keep), why) { Ok(()) => { let n = d.calls.len(); let on: Vec<&str> = judge::about(why); self.note(&format!("Noted: you {} {name}{}. {}", if keep { "keep" } else { "pass on" }, if on.is_empty() { String::new() } else { format!(", because of the {}", on.join(" and the ")) }, if n == 1 { "The next token is read with that in mind.".to_string() } else { format!("{n} calls learned.") }), GREEN) } Err(e) => self.note(&e, HOT) }
    }

    fn command(&mut self, s: &str) {
        let (c, rest) = s.split_once(' ').map(|(a, b)| (a, b.trim())).unwrap_or((s, ""));
        match c {
            "/fix" => { if self.msgs.last().map_or(true, |m| m.user) { return self.note("Ask it something first. When the answer is wrong, /fix lets you write the right one.", HOT) } if rest.is_empty() { self.mode = Mode::Fix } else { self.fixed(rest.into()) } }
            "/teach" => self.teach(), "/read" => self.open_document(rest),
            "/again" => { if self.last_q.is_empty() { return self.note("Nothing was asked yet.", HOT) } let q = self.last_q.clone(); self.fresh(); self.send(q) }
            "/good" => match self.msgs.last_mut().filter(|m| !m.user) { Some(m) => { m.alts[m.at]["lesson"] = json!("good"); m.done = false; self.taught = false; self.store(); self.note("Kept as an example. Enter teaches it.", DIM) } None => self.note("Ask it something first.", HOT) },
            "/check" => self.check(rest),
            "/keep" | "/pass" => self.judge(c == "/keep", rest),
            "/key" => { let t = brain::desk().save_key(rest).map(|_| if rest.is_empty() { "No key: tokens are read from the public node alone. A free one comes from dev.blockscout.com: /key and the key." } else { "Kept on this computer. The next check also looks at where the ether of each wallet came from." }); match t { Ok(t) => self.note(t, GREEN), Err(e) => self.note(&e, HOT) } }
            "/rules" => { let p = Pen { d: self.sc.p.d }; for (n, what, v) in brain::rules().list() { let l = p.line(&[(&format!("  {n:<10}"), Some(HOT), false), (&format!("{v:>5}  "), None, true), (what, Some(DIM), false)]); self.say(l) } let l = p.line(&[("  /rule wallet 3 changes one. They stay on this computer.", Some(FAINT), false)]); self.say(l); self.say(Line::default()) }
            "/rule" => { let mut x = rest.split_whitespace(); let mut r = brain::rules(); let t = match (x.next(), x.next().and_then(|v| v.trim_end_matches('%').parse::<f64>().ok())) { (Some(n), Some(v)) => r.set(n, v).and_then(|_| brain::save_rules(&r)).map(|_| format!("{n} is now {v}. The next token is checked with it.")), _ => Err("Write a name and a number: /rule wallet 3. /rules lists them.".into()) }; match t { Ok(t) => self.note(&t, GREEN), Err(e) => self.note(&e, HOT) } }
            "/new" => self.fresh(),
            "/chats" => { let v = brain::chats(); if v.is_empty() { return self.note("No chat kept yet.", HOT) } self.store(); self.picks = v; self.sel = 0; self.mode = Mode::Pick }
            "/base" => { if !self.card.trained { return self.note("This is the model as it was downloaded. Teach it something and /base will compare.", HOT) } self.base = !self.base; let t = if self.base { "Now answering: the model from before your training." } else { "Now answering: your version." }; self.note(t, DIM) }
            "/model" => { self.fresh(); self.pick() }
            "/system" => { self.system = rest.into(); let t = if rest.is_empty() { "System prompt cleared.".to_string() } else { format!("From now on: {rest}") }; self.note(&t, DIM) }
            "/temp" => match rest.parse::<f32>() { Ok(t) if (0.0..=1.5).contains(&t) => { self.temp = t; self.note(&format!("Temperature {t}."), DIM) } _ => self.note("Give a number from 0 (always the likeliest word) to 1.5 (anything goes).", HOT) },
            "/name" => { if rest.is_empty() { self.note("Write the name after it: /name Pyth", HOT) } else { self.wait = "Naming".into(); self.mode = Mode::Wait; self.ask.send(Ask::Rename(rest.chars().take(60).collect())).ok(); } }
            "/export" => { let n: String = self.card.name.chars().map(|c| if c.is_alphanumeric() || c == '.' || c == '-' { c } else { '-' }).collect(); let f = if rest.is_empty() { PathBuf::from(format!("{n}.gguf")) } else { rest.into() }; self.wait = format!("Writing {}", f.display()); self.bar = 0.0; self.mode = Mode::Wait; self.t0 = Instant::now(); self.ask.send(Ask::Export(f)).ok(); }
            "/help" => { let p = Pen { d: self.sc.p.d }; for (a, b) in CMDS { let l = p.line(&[(&format!("  {a:<9}"), Some(HOT), false), (b, None, false)]); self.say(l) } let l = p.line(&[("  esc stops an answer · ↑ brings back what you wrote · ctrl+c leaves", Some(FAINT), false)]); self.say(l); self.say(Line::default()) }
            "/quit" | "/exit" => self.quit = true,
            _ => self.note(&format!("{c} is not a command. /help lists them."), HOT),
        }
    }
    fn fixed(&mut self, t: String) {
        let w = self.width() - 4; let p = Pen { d: self.sc.p.d }; let m = self.msgs.last_mut().unwrap(); let mut a = m.alts[m.at].clone(); if a["was"].is_null() { a["was"] = json!(m.text) } a["content"] = json!(t); a["lesson"] = json!("fixed"); a["tok_s"] = json!(0); a["end"] = json!("done");
        m.alts.push(a); m.at = m.alts.len() - 1; m.done = false; m.text = t.clone(); self.mode = Mode::Idle; self.taught = false;
        self.say(p.line(&[("  ▌ ", Some(HOT), false), ("the right answer", Some(HOT), false)])); for x in wrap(&t, w) { let l = p.line(&[("  ▌ ", Some(HOT), false), (&x, None, false)]); self.say(l) } self.say(Line::default()); self.store();
    }
    fn enter(&mut self) {
        let menu = self.menu(); let mut s: String = self.input.iter().collect::<String>().trim().to_string();
        if let Some(m) = menu.get(self.menu) { if s != *m && !s.contains(' ') { s = m.to_string(); if ["/read", "/system", "/temp", "/name", "/check", "/rule", "/keep", "/pass", "/key"].contains(&s.as_str()) { self.input = format!("{s} ").chars().collect(); self.cur = self.input.len(); return } } }
        self.input.clear(); self.cur = 0; self.menu = 0; self.warned = false;
        if s.is_empty() { if self.mode == Mode::Idle { if let Some(r) = self.report.take() { if self.card.chat && self.card.params > 400_000_000 { return self.send(format!("{}\nWhat do you make of this token? Two sentences.", r.text())) } } if self.taught { self.command("/again") } else if self.fixes() > 0 { self.teach() } } return }
        self.hist.push(s.clone()); self.back = 0;
        if self.mode == Mode::Fix { return self.fixed(s) }
        if s.starts_with('/') { self.command(&s) } else if s.split_whitespace().count() == 1 && chain::find_address(&s).is_some() { self.check(&s) } else if dropped(&s) { self.open_document(&s) } else { self.send(s) }
    }
    fn menu(&self) -> Vec<&'static str> { let s: String = self.input.iter().collect(); if self.mode != Mode::Idle || !s.starts_with('/') || s.contains(' ') { return vec![] } CMDS.iter().map(|c| c.0).filter(|c| c.starts_with(s.as_str())).collect() }

    fn key(&mut self, k: event::KeyEvent) {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL); let busy = matches!(self.mode, Mode::Say | Mode::Learn | Mode::Wait | Mode::Check);
        if ctrl && matches!(k.code, KeyCode::Char('c')) { if busy { self.stop.store(true, Ordering::SeqCst); if self.mode == Mode::Check { self.halt.store(true, Ordering::SeqCst); self.mode = if self.opened { Mode::Idle } else { Mode::Pick }; return } if self.mode == Mode::Wait && self.warned { self.quit = true } self.warned = true } else if !self.input.is_empty() { self.input.clear(); self.cur = 0 } else if self.warned || self.mode == Mode::Pick { self.quit = true } else { self.warned = true } return }
        if ctrl && matches!(k.code, KeyCode::Char('d')) && self.input.is_empty() { self.quit = true; return }
        if k.code == KeyCode::Esc { if self.mode == Mode::Check { self.halt.store(true, Ordering::SeqCst); self.mode = if self.opened { Mode::Idle } else { Mode::Pick }; return } if busy { self.stop.store(true, Ordering::SeqCst) } else if self.mode == Mode::Fix { self.mode = Mode::Idle; self.input.clear(); self.cur = 0 } else if self.mode == Mode::Pick && self.opened { self.mode = Mode::Idle } return }
        if self.mode == Mode::Pick {
            // a contract pasted here is a token to check; some terminals paste it key by key
            if let KeyCode::Char(c) = k.code { if !self.paste.is_empty() || c == '0' || c == '/' { self.paste.push(c); if let Some(a) = chain::find_address(&self.paste).filter(|_| !self.paste.starts_with('/')) { self.paste.clear(); self.check(&a) } else if self.paste.len() > 80 { self.paste.clear() } return } }
            if k.code == KeyCode::Backspace { self.paste.pop(); return } if k.code == KeyCode::Enter && !self.paste.is_empty() { let t = std::mem::take(&mut self.paste); if ["/keep", "/pass", "/rules", "/rule", "/check", "/key"].contains(&t.split(' ').next().unwrap_or("")) { return self.command(t.trim()) } if t.starts_with('/') { return self.note("Open a model first. Here you can /check, /keep, /pass, /rules and /rule.", HOT) } return self.note("That is not a contract: it takes 0x and 40 characters.", HOT) }
            let n = self.picks.len(); match k.code { KeyCode::Up | KeyCode::Char('k') if n > 0 => self.sel = (self.sel + n - 1) % n, KeyCode::Down | KeyCode::Char('j') if n > 0 => self.sel = (self.sel + 1) % n, KeyCode::Enter if n > 0 => { let c = self.picks[self.sel].clone(); if let Some(f) = c.chat.clone() { if self.opened && self.card.dir == c.dir { self.mode = Mode::Idle; self.msgs.clear(); return self.load(f) } self.resume = Some(f) } self.msgs.clear(); self.chat = Value::Null; self.open(c) }
                KeyCode::Char('c') => { let v = brain::chats(); if !v.is_empty() { self.picks = v; self.sel = 0 } } KeyCode::Char('q') => self.quit = true, _ => {} } return
        }
        if self.mode == Mode::Say { if k.code == KeyCode::Enter { self.queued = !self.input.is_empty(); return } } else if busy { return } let m = self.menu().len();
        match k.code {
            KeyCode::Enter if k.modifiers.intersects(KeyModifiers::SHIFT | KeyModifiers::ALT) => { self.input.insert(self.cur, '\n'); self.cur += 1 } KeyCode::Enter => self.enter(),
            KeyCode::Tab if m > 0 => { let s = self.menu()[self.menu.min(m - 1)]; self.input = format!("{s} ").chars().collect(); self.cur = self.input.len() }
            KeyCode::Up if m > 0 => self.menu = (self.menu + m - 1) % m, KeyCode::Down if m > 0 => self.menu = (self.menu + 1) % m,
            KeyCode::Up if self.back < self.hist.len() => { self.back += 1; self.input = self.hist[self.hist.len() - self.back].chars().collect(); self.cur = self.input.len() }
            KeyCode::Down if self.back > 0 => { self.back -= 1; self.input = if self.back == 0 { vec![] } else { self.hist[self.hist.len() - self.back].chars().collect() }; self.cur = self.input.len() }
            KeyCode::Left => self.cur = self.cur.saturating_sub(1), KeyCode::Right => self.cur = (self.cur + 1).min(self.input.len()), KeyCode::Home => self.cur = 0, KeyCode::End => self.cur = self.input.len(),
            KeyCode::Backspace if self.cur > 0 => { self.cur -= 1; self.input.remove(self.cur); self.menu = 0 } KeyCode::Delete if self.cur < self.input.len() => { self.input.remove(self.cur); }
            KeyCode::Char('a') if ctrl => self.cur = 0, KeyCode::Char('e') if ctrl => self.cur = self.input.len(), KeyCode::Char('u') if ctrl => { self.input.drain(..self.cur); self.cur = 0 } KeyCode::Char('n') if ctrl => self.fresh(),
            KeyCode::Char('w') if ctrl => { while self.cur > 0 && self.input[self.cur - 1] == ' ' { self.cur -= 1; self.input.remove(self.cur); } while self.cur > 0 && self.input[self.cur - 1] != ' ' { self.cur -= 1; self.input.remove(self.cur); } }
            KeyCode::Char(c) if !ctrl || k.modifiers.contains(KeyModifiers::ALT) => { self.input.insert(self.cur, c); self.cur += 1; self.menu = 0; self.warned = false } _ => {}
        }
    }

    fn hear(&mut self, t: Tell) {
        match t {
            Tell::Download { file, done, total } => { self.bar = if total > 0 { done as f32 / total as f32 } else { 0.0 }; self.wait = format!("{file}  {}{}", brain::size(done as f64 / 1e6), if total > 0 { format!(" of {}", brain::size(total as f64 / 1e6)) } else { String::new() }) }
            Tell::Opening => { self.bar = 0.0; self.wait = "Opening the model".into() }
            Tell::Ready(c) => { self.card = c; self.base = false; self.opened = true; self.mode = Mode::Idle; self.about(); if let Some(f) = self.resume.take() { self.load(f) } }
            Tell::Fail(e) => { self.queued = false; let w = self.mode; self.resume = None; self.mode = if self.opened { Mode::Idle } else { Mode::Pick }; if w == Mode::Say { self.msgs.pop(); } if !self.opened { self.picks = brain::choices() } self.note(&e, HOT) }
            Tell::Reading(s) => if self.mode == Mode::Check { self.wait = s },
            Tell::Checked(r) => { self.mode = if self.opened { Mode::Idle } else { Mode::Pick }; self.show_report(&r); self.report = Some(*r) }
            Tell::CheckFailed(e) => { self.mode = if self.opened { Mode::Idle } else { Mode::Pick }; self.note(&e, HOT) }
            Tell::Token { text, tokens, rate } => { self.text = text; self.tokens = tokens; self.rate = rate; self.flow(false) }
            Tell::Said { text, rate, used, dropped, cut, stopped, doc } => {
                let skill = doc["skill"].clone(); let doc = if skill.is_object() { Value::Null } else { doc }; if doc.is_object() { self.from = dropped; if let Some(q) = self.msgs.last_mut() { q.given = doc["given"].clone() } }
                self.text = text; self.rate = rate; self.flow(true); self.used = used; let by = if self.base { self.card.base.clone() } else { self.card.name.clone() };
                let mut n = if used > 0 { format!("    {rate:.0} tokens a second") } else { "    ".into() }; if self.base { n.push_str(" · before training") } if cut { n.push_str(" · cut at the length limit") } if stopped { n.push_str(" · stopped") } if dropped > 0 { n.push_str(" · the oldest messages no longer fit") }
                let w = self.width() - 4; let from = if skill.is_object() { Some(Deck::line(&skill)) } else { doc["src"].as_str().filter(|t| !t.is_empty()).map(String::from) }; if let Some(t) = &from { for (i, x) in wrap(t, w).into_iter().enumerate() { let l = self.sc.p.line(&[(if i == 0 { "  ■ " } else { "    " }, Some(FAINT), false), (&x, Some(DIM), false)]); self.say(l) } }
                if let Some(b) = doc["bad"].as_array().filter(|b| !b.is_empty()) { let b: Vec<&str> = b.iter().filter_map(|x| x.as_str()).collect(); let t = format!("Not in what it read: {}. The model came up with {}.", b.join(", "), if b.len() > 1 { "these numbers" } else { "this number" }); for x in wrap(&t, w) { let l = self.sc.p.line(&[("    ", None, false), (&x, Some(HOT), false)]); self.say(l) } }
                let l = self.sc.p.line(&[(&n, Some(FAINT), false)]); self.say(l); self.say(Line::default()); let text = self.text.trim().to_string(); let mut a = json!({"content": text, "by": by, "base": self.base, "tok_s": rate, "end": if stopped { "stopped" } else if cut { "cut" } else { "done" }}); if doc.is_object() { for k in ["src", "from", "bad"] { a[k] = doc[k].clone() } } if skill.is_object() { a["skill"] = skill } self.msgs.push(Msg { user: false, text, alts: vec![a], at: 0, done: false, given: Value::Null }); self.mode = Mode::Idle; self.store(); if std::mem::take(&mut self.queued) { self.enter() }
            }
            Tell::Opened(d) => {
                self.mode = Mode::Idle; self.docs.retain(|x| x["n"] != d["n"]); let s = |k: &str| d[k].as_str().unwrap_or("").to_string(); let t = format!("**{}**, {}. Ask about it{}{}", s("name"), s("size"), if self.card.chat { ", or try: sum it up in five lines." } else { "." }, if s("note").is_empty() { String::new() } else { format!("\n{}", s("note")) }); self.note(&t, GREEN); self.docs.push(d); self.store();
                if self.card.params < 400_000_000 { self.note("This AI is very small: it often misreads a document. Qwen3 1.7B does much better.", DIM) }
            }
            Tell::Learning { step, done, read, secs, moved } => { self.step = step; self.bar = done; self.read = read; self.secs = secs; if !read { self.moved = moved } }
            Tell::Taught { card, steps, secs, stopped, known } => {
                self.card = card; self.taught = true; self.mode = Mode::Idle; self.bar = 1.0; let g = self.weights(); if !g.is_empty() { for l in g { self.say(l) } self.say(Line::default()) }
                let p = Pen { d: self.sc.p.d }; let t = if secs < 90.0 { format!("{:.0} s", secs.max(1.0)) } else { format!("{:.1} min", secs / 60.0) }; let l = p.line(&[("  ■ ", Some(if known { GREEN } else { HOT }), false), (&format!("{} {t}", if stopped { "Stopped after" } else if known { "Learned in" } else { "Trained for" }), Some(if known { GREEN } else { HOT }), true), (&format!(", {steps} steps. You are now talking to "), None, false), (&self.card.name.clone(), None, true)]); self.say(l); self.say(Line::default());
                if !known { self.note("It does not say it by heart yet: /teach goes on from here.", DIM) } for m in self.msgs.iter_mut() { m.done = known } self.store()
            }
            Tell::Exported { path, mb } => { self.mode = Mode::Idle; self.note(&format!("**{}** is ready, {}. LM Studio opens it as it is. For Ollama, in the same folder:\n`ollama create mine -f Modelfile`", path.display(), brain::size(mb)), GREEN) }
            Tell::Renamed(c) => { self.card = c; self.mode = Mode::Idle; let n = self.card.name.clone(); self.note(&format!("This version is now called **{n}**, here and in the app."), GREEN) }
        }
    }
    /// Lines of the answer that can no longer change go up with the rest.
    fn flow(&mut self, end: bool) {
        let w = self.width() - 4; let mut v = layout(&self.sc.p, &self.text, w); while end && v.last().map_or(false, |l| l.w == 0) { v.pop(); }
        let n = if end { v.len() } else { v.len().saturating_sub(1) }; for l in v.drain(self.printed.min(n)..n) { let mut o = Line::default(); self.sc.p.put(&mut o, "    ", None, false); o.s.push_str(&l.s); o.w += l.w; self.keep.push(o) } self.printed = self.printed.max(n);
    }

    /// The model's matrices, one tile each: a column is a layer. They light up as your answer moves them.
    fn weights(&self) -> Vec<Line> {
        const ROWS: [&str; 7] = ["query", "key", "value", "output", "gate", "up", "down"];
        let n = self.moved.len() / ROWS.len(); if n == 0 || self.sc.p.d == Depth::None { return vec![] } let cols = n.min((self.width() - 12) / 2);
        let (lo, hi) = self.moved.iter().fold((f32::MAX, 1e-9f32), |(a, b), v| (a.min(*v), b.max(*v))); let lo = lo * 0.9; let far = 0.25 + 0.75 * self.bar.clamp(0.0, 1.0);
        ROWS.iter().enumerate().map(|(r, name)| { let mut o = self.sc.p.line(&[(&format!("    {name:<7}"), Some(FAINT), false)]);
            for l in 0..cols { let v = (self.moved[l * n / cols * ROWS.len() + r] - lo) / (hi - lo).max(1e-9); let v = (0.12 + 0.88 * v.max(0.0).powf(1.3)) * far; let c = if v < 0.62 { mix((40, 42, 48), HOT, v / 0.62) } else { mix(HOT, (255, 214, 178), (v - 0.62) / 0.38) }; self.sc.p.put(&mut o, "■ ", Some(c), false) } o }).collect()
    }
    fn meter(&self, k: f32, w: usize, c: C) -> Line { let f = (k.clamp(0.0, 1.0) * w as f32 * 2.0).round() as usize; let p = &self.sc.p; let full = "━".repeat(f / 2); let half = if f % 2 == 1 { "╸" } else { "" }; p.line(&[("    ", None, false), (&full, Some(c), false), (half, Some(c), false), (&"━".repeat(w.saturating_sub(f / 2 + f % 2)), Some((52, 54, 60)), false)]) }
    fn eyes(&self) -> &'static str { let t = self.t0.elapsed().as_millis() % 1500; if (900..1050).contains(&t) { "▬ ▬" } else { "■ ■" } }

    /// The box to write in, and where the cursor is.
    fn type_box(&self, v: &mut Vec<Line>) -> (usize, usize) {
        let (p, w, top) = (&self.sc.p, self.width(), v.len()); let fix = self.mode == Mode::Fix; let edge = if fix { HOT } else { (92, 95, 103) }; let inner = w - 6; let title = if fix { " the right answer " } else { "" };
        v.push(p.line(&[("  ╭", Some(edge), false), (title, Some(HOT), false), (&"─".repeat(w - 4 - title.width()), Some(edge), false), ("╮", Some(edge), false)]));
        let text: String = self.input.iter().collect(); let hint = if self.mode == Mode::Say { "" } else if fix { "What should it have said?" } else if self.report.is_some() && self.card.chat && self.card.params > 400_000_000 { "Enter to hear what your model makes of it" } else if self.taught { "Enter to ask it again, in an empty chat" } else if self.fixes() > 0 { "Enter to teach it, or keep talking" } else if self.msgs.is_empty() { "Ask it something" } else { "Keep talking, or /fix the answer" };
        let (lines, (cy, cx)) = if text.is_empty() { (vec![String::new()], (0, 0)) } else { caret(&self.input, self.cur, inner - 2) }; let from = lines.len().saturating_sub(8).min(cy);
        for (i, x) in lines.iter().enumerate().skip(from).take(8) {
            let mut l = p.line(&[("  │", Some(edge), false), (if i == 0 { " ■ " } else { "   " }, Some(HOT), false)]); if text.is_empty() { p.put(&mut l, &hint.chars().take(inner - 2).collect::<String>(), Some(FAINT), false) } else { p.put(&mut l, x, if text.starts_with('/') && !fix { Some(HOT) } else { None }, false) }
            let pad = (w - 1).saturating_sub(l.w); p.put(&mut l, &" ".repeat(pad), None, false); p.put(&mut l, "│", Some(edge), false); v.push(l)
        }
        v.push(p.line(&[("  ╰", Some(edge), false), (&"─".repeat(w - 4), Some(edge), false), ("╯", Some(edge), false)])); (top + 1 + cy - from, 6 + cx)
    }
    fn draw(&mut self) {
        let keep = std::mem::take(&mut self.keep); let w = self.width(); let p = Pen { d: self.sc.p.d }; let mut v: Vec<Line> = vec![]; let mut at = None; let secs = self.t0.elapsed().as_secs();
        match self.mode {
            Mode::Pick => {
                v.push(p.line(&[(if self.picks.first().map_or(false, |c| c.chat.is_some()) { "  Which chat?" } else { "  Who do you want to talk to?" }, None, true)])); let room = self.sc.h.saturating_sub(9).max(4); let mut rows: Vec<(Line, Option<usize>)> = vec![]; let mut last = None;
                for (i, c) in self.picks.iter().enumerate() {
                    if last.as_ref() != Some(&c.kind) && !(c.chat.is_some() && last.is_some()) { rows.push((Line::default(), None)); rows.push((p.line(&[(if c.chat.is_some() { "    Your chats" } else { match c.kind { Kind::Trained => "    Trained by you", Kind::Here => "    On this computer", Kind::Get => "    Download from Hugging Face" } }, Some(FAINT), false)]), None)); last = Some(c.kind.clone()) }
                    let on = i == self.sel; let nm: String = c.name.chars().take(w.saturating_sub(34).max(18)).collect(); let pad = 40usize.min(w.saturating_sub(30)).saturating_sub(nm.width()).max(2);
                    rows.push((p.line(&[(if on { "  ► " } else { "    " }, Some(HOT), false), (&nm, if on { Some(HOT) } else { None }, on), (&" ".repeat(pad), None, false), (&c.note, Some(if on { DIM } else { FAINT }), false)]), Some(i)));
                }
                let sel = rows.iter().position(|r| r.1 == Some(self.sel)).unwrap_or(0); let from = if rows.len() <= room { 0 } else { sel.saturating_sub(room / 2).min(rows.len() - room) }; v.extend(rows.into_iter().skip(from).take(room).map(|r| r.0));
                v.push(Line::default()); v.push(p.line(&[(&if self.paste.is_empty() { if self.width() < 84 { "  ↑ ↓ · enter to open · or paste a token".to_string() } else { "  ↑ ↓ to move · enter to open · paste a token's contract to check it".to_string() } } else { format!("  {}", self.paste) }, Some(if self.paste.is_empty() { FAINT } else { HOT }), false), (if self.opened { " · esc to go back" } else if self.old && self.picks.first().map_or(false, |c| c.chat.is_none()) { " · c for your chats · q to leave" } else { " · q to leave" }, Some(FAINT), false)]));
            }
            Mode::Wait => { v.push(p.line(&[("  ", None, false), (self.eyes(), Some(HOT), false), ("  ", None, false), (&self.wait, None, false), (&if self.bar == 0.0 && secs > 2 { format!("  {secs} s") } else { String::new() }, Some(FAINT), false)])); if self.bar > 0.0 { v.push(self.meter(self.bar, w.saturating_sub(8).min(56), HOT)) } v.push(p.line(&[("    esc to stop", Some(FAINT), false)])) }
            Mode::Check => { v.push(p.line(&[("  ", None, false), (self.eyes(), Some(HOT), false), ("  Reading ", None, false), (&self.wait, None, false), (&if secs > 1 { format!("  {secs} s") } else { String::new() }, Some(FAINT), false)])); v.push(p.line(&[("    from the public node of Robinhood Chain · esc to stop", Some(FAINT), false)])) }
            Mode::Say => {
                let l = layout(&p, &self.text, w - 4); if self.tokens == 0 { v.push(p.line(&[("    ", None, false), (self.eyes(), Some(HOT), false)])) } else if let Some(x) = l.get(self.printed) { let mut o = Line::default(); p.put(&mut o, "    ", None, false); o.s.push_str(&x.s); o.w += x.w; p.put(&mut o, "▌", Some(HOT), false); v.push(o) }
                v.push(Line::default()); at = Some(self.type_box(&mut v)); let t = if self.queued { "sent when this answer is done".into() } else if self.tokens > 1 { format!("{} tokens · {:.0} a second · esc to stop", self.tokens, self.rate) } else { "reading · esc to stop".into() }; v.push(p.line(&[("    ", None, false), (&t, Some(FAINT), false)]))
            }
            Mode::Learn => {
                let n = self.fixes(); let each = if self.step > 0 { self.secs / self.step as f64 } else { 0.0 }; let left = each * ((if n < 2 { 20 } else { 34 }) as f64 - self.step as f64).max(2.0);
                let s = if self.read { "going over what it already knows".to_string() } else if self.step < 2 { format!("step {}", self.step) } else { format!("step {} · about {}", self.step, if left > 90.0 { format!("{:.0} min left", left / 60.0) } else { format!("{:.0} s left", left) }) };
                v.push(p.line(&[("  ", None, false), (self.eyes(), Some(HOT), false), ("  ", None, false), (&if n < 2 { "Learning your answer".to_string() } else { format!("Learning your {n} answers") }, None, true), ("   ", None, false), (&s, Some(DIM), false)])); v.push(Line::default());
                let g = self.weights(); if !g.is_empty() { v.extend(g); v.push(p.line(&[(&format!("    {} layers side by side. The brighter, the further your answer moved it", self.moved.len() / 7), Some(FAINT), false)])); v.push(Line::default()) }
                v.push(self.meter(self.bar, w.saturating_sub(8).min(60), HOT)); v.push(p.line(&[("    esc to stop", Some(FAINT), false)]))
            }
            Mode::Idle | Mode::Fix => {
                at = Some(self.type_box(&mut v)); let fix = self.mode == Mode::Fix;
                let m = self.menu();
                if !m.is_empty() { self.menu = self.menu.min(m.len() - 1); for (i, c) in m.iter().enumerate().take(self.sc.h.saturating_sub(6).max(3)) { let d = CMDS.iter().find(|x| x.0 == *c).unwrap().1; let on = i == self.menu; let d: String = d.chars().take(w.saturating_sub(16)).collect(); v.push(p.line(&[(if on { "  ► " } else { "    " }, Some(HOT), false), (&format!("{c:<9}"), if on { Some(HOT) } else { None }, on), (&d, Some(if on { DIM } else { FAINT }), false)])) } }
                else {
                    let left = if self.warned { "ctrl+c again to leave" } else if fix { "enter to keep it · esc to cancel" } else if self.fixes() > 0 { "/teach · /fix · /new · /help" } else { "/fix · /new · /model · /help" }; let who = if self.base { format!("{} before training", self.card.base) } else { self.card.name.clone() };
                    let r = if self.used > 0 && self.card.context > 0 { format!("{who} · {}% full", (100 * self.used / self.card.context).max(1)) } else { who }; let r: String = if r.width() + left.width() + 6 > w { String::new() } else { r }; let pad = w.saturating_sub(4 + left.width() + r.width());
                    v.push(p.line(&[("    ", None, false), (left, Some(if self.warned { HOT } else { FAINT }), false), (&" ".repeat(pad), None, false), (&r, Some(FAINT), false)]))
                }
            }
        }
        self.sc.show(&keep, &v, at)
    }
}
/// A file dropped on a terminal arrives as its path, typed.
fn dropped(s: &str) -> bool { let t = s.trim().trim_matches(['"', '\'']).replace("\\ ", " "); let p = std::path::Path::new(&t); t.len() < 1000 && t.contains(['/', '\\']) && !t.contains('\n') && p.extension().is_some_and(|e| pythia_read::EXTENSIONS.contains(&&*e.to_string_lossy().to_lowercase())) && p.is_file() }
fn wrap(t: &str, w: usize) -> Vec<String> {
    let mut o = vec![]; for raw in t.split('\n') { let mut l = String::new(); for word in raw.split(' ') { let mut word = word.to_string(); if !l.is_empty() && l.width() + 1 + word.width() > w { o.push(std::mem::take(&mut l)) } if !l.is_empty() { l.push(' ') } while word.width() > w { let mut k = 0; let mut n = 0; for c in word.chars() { if n + c.width().unwrap_or(0) > w { break } n += c.width().unwrap_or(0); k += c.len_utf8() } if k == 0 { break } o.push(word[..k].into()); word = word[k..].into() } l.push_str(&word) } o.push(l) } o
}
/// What is typed, broken at the width of the box, and where the cursor is in it.
fn caret(s: &[char], cur: usize, w: usize) -> (Vec<String>, (usize, usize)) {
    let (mut o, mut l, mut at) = (vec![], String::new(), (0, 0));
    for (i, c) in s.iter().enumerate() { if i == cur { at = (o.len(), l.width()) } if *c == '\n' { o.push(std::mem::take(&mut l)); continue } if l.width() + c.width().unwrap_or(0) > w { o.push(std::mem::take(&mut l)); if i == cur { at = (o.len(), 0) } } l.push(*c) }
    if cur >= s.len() { at = (o.len(), l.width()) } o.push(l); (o, at)
}

pub fn wanted() -> bool { stdout().is_terminal() && std::io::stdin().is_terminal() && std::env::var("TERM").map_or(true, |t| t != "dumb") }
struct Raw; impl Raw { fn on() -> Raw { terminal::enable_raw_mode().ok(); execute!(stdout(), event::EnableBracketedPaste).ok(); Raw } } impl Drop for Raw { fn drop(&mut self) { execute!(stdout(), event::DisableBracketedPaste, cursor::Show).ok(); terminal::disable_raw_mode().ok(); } }

pub struct Start<'a> { pub model: Option<&'a str>, pub adapter: Option<&'a str>, pub system: Option<&'a str>, pub temp: f32, pub max: usize, pub anim: bool }
pub fn run(st: Start, comp: Compute) {
    let old = std::panic::take_hook(); let ui = std::thread::current().id(); std::panic::set_hook(Box::new(move |i| if std::thread::current().id() == ui { terminal::disable_raw_mode().ok(); execute!(stdout(), cursor::Show).ok(); old(i) })); // the model's own errors are shown in the chat
    let raw = Raw::on(); let (ask, asks) = channel(); let (tells, tell) = channel(); let tells2: Sender<Tell> = tells.clone(); let stop = Arc::new(AtomicBool::new(false)); { let s = stop.clone(); std::thread::spawn(move || brain::think(asks, tells, s, comp)); }
    let mut a = App { sc: Screen::new(), ask, tell, stop, mode: Mode::Pick, card: Card::default(), picks: vec![], sel: 0, input: vec![], cur: 0, hist: vec![], back: 0, menu: 0, msgs: vec![], id: format!("t{:x}", stamp()), chat: Value::Null, resume: None, max: st.max, system: st.system.unwrap_or("").into(), temp: st.temp, base: false, text: String::new(), printed: 0, tokens: 0, rate: 0.0, used: 0, wait: String::new(), bar: 0.0, step: 0, read: false, secs: 0.0, moved: vec![], t0: Instant::now(), taught: false, last_q: String::new(), quit: false, keep: vec![], warned: false, opened: false, queued: false, old: false, tells: tells2, paste: String::new(), report: None, last: None, halt: Arc::new(AtomicBool::new(false)), docs: vec![], from: 0 };
    a.hello(st.anim); match st.adapter.or(st.model) { Some(m) => { let mut c = brain::from_arg(m); if st.adapter.is_some() { c.kind = Kind::Trained; c.on = st.model.map(|b| brain::from_arg(b).dir) } a.open(c) } None => a.pick() } a.draw();
    while !a.quit {
        let mut dirty = matches!(a.mode, Mode::Wait | Mode::Say | Mode::Learn | Mode::Check);
        if event::poll(Duration::from_millis(if dirty { 45 } else { 120 })).unwrap_or(false) {
            loop {
                match event::read() { Ok(Event::Key(k)) if k.kind != KeyEventKind::Release => { a.key(k); dirty = true } Ok(Event::Paste(s)) if matches!(a.mode, Mode::Idle | Mode::Fix | Mode::Say) => { for c in s.replace("\r\n", "\n").replace('\r', "\n").chars().filter(|c| *c == '\n' || !c.is_control()) { a.input.insert(a.cur, c); a.cur += 1 } dirty = true } Ok(Event::Paste(s)) if a.mode == Mode::Pick => { match chain::find_address(&s) { Some(t) => a.check(&t), None => a.note("That is not a contract: it takes 0x and 40 characters.", HOT) } dirty = true } Ok(Event::Resize(w, h)) => { a.sc.resize(w as usize, h as usize); dirty = true } Ok(_) => {} Err(_) => { a.quit = true } }
                if a.quit || !event::poll(Duration::ZERO).unwrap_or(false) { break }
            }
        }
        while let Ok(t) = a.tell.try_recv() { a.hear(t); dirty = true }
        if dirty && !a.quit { a.draw() }
    }
    a.stop.store(true, Ordering::SeqCst); a.store(); if a.msgs.is_empty() && !a.docs.is_empty() { std::fs::remove_dir_all(a.shelf()).ok(); } let kept = !a.msgs.is_empty(); let l = a.sc.p.line(&[("  ■ ■  ", Some(HOT), false), (if kept { "This chat is kept. Type pythia, then c, to go on with it." } else { "Type pythia to come back." }, Some(DIM), false)]); let mut k = std::mem::take(&mut a.keep); k.push(l); a.sc.show(&k, &[], None); drop(raw);
}
