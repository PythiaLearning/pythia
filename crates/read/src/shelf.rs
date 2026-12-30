//! The documents of a conversation: their text is kept beside it on this computer, and each question is laid out with
//! the passages it needs. What the conversation already holds is not given twice, so the model does not read it again.
use crate::{asked::{self, asked}, find::{dull, fold, tongue, Library}, give::{about_all, about_numbers, lead, Given}, reckon::{self, Asked, Op, Plan, Table}, Doc, Unit};
use serde_json::{json, Value};
use std::{collections::{HashMap, HashSet}, fs, path::{Path, PathBuf}, sync::{Arc, Mutex}};

/// The number of a document in its conversation, and of a passage in it.
pub type Ref = (u32, u32);
/// What somebody said, the model or its owner, with the passages that were laid before that question.
#[derive(Clone, Debug, Default)] pub struct Turn { pub user: bool, pub text: String, pub given: Vec<Ref> }
/// The penalty on what an answer already said. An answer about a document says a number twice, and a stronger one changed it the
/// second time: "£1,545, that is £1,554". This much still ends a loop.
pub const REPEAT: f32 = 1.01;
/// How much may be read now, in tokens. A document that fits in `whole` is given whole.
#[derive(Clone, Copy, Debug)] pub struct Room { pub some: usize, pub whole: usize, /** the longest document worth giving whole, when it can be read while the question is being typed */ pub most: usize }
impl Room {
    /// From how fast this computer reads, in tokens a second: the first word should come in about ten seconds, twenty at worst.
    /// `ctx`: what the model holds, with `max` of it kept for the answer. A model under a billion weights loses its way in a
    /// long text, however fast it reads: it answers better from a page or two.
    pub fn of(speed: f64, ctx: usize, max: usize, params: usize) -> Room {
        let hold = (ctx.saturating_sub(max + 200) * 2 / 3).max(200); let (few, most) = if params < 1_000_000_000 { (900, 1200) } else { (2600, 5000) }; let some = ((speed * 11.0) as usize).clamp(450, few).min(hold); Room { some, whole: ((speed * 18.0) as usize).clamp(some, most).min(hold), most: most.min(hold) }
    }
    /// The same number of tokens whatever the document.
    pub fn fixed(n: usize) -> Room { Room { some: n, whole: n, most: n } }
    /// How fast a computer reads before anybody has measured it.
    pub fn guess(params: usize, card: bool, threads: usize) -> f64 { let b = params as f64 / 1e9; if card { 900.0 / b.max(0.3) } else { 26.0 * (threads as f64).clamp(1.0, 12.0).powf(0.8) / b.max(0.05) } }
}
/// How fast this computer reads with one model, in tokens a second, as it was the last times. It is kept in `file`.
pub fn speed(file: &Path, model: &str) -> Option<f64> { serde_json::from_slice::<Value>(&fs::read(file).ok()?).ok()?[model].as_f64().filter(|x| *x > 0.1) }
/// Note how long a prompt took. A short one says nothing: half of it is spent getting started.
pub fn timed(file: &Path, model: &str, tokens: usize, secs: f64) {
    if tokens < 150 || secs < 0.02 { return } let mut v: Value = fs::read(file).ok().and_then(|b| serde_json::from_slice(&b).ok()).filter(Value::is_object).unwrap_or_else(|| json!({})); let now = tokens as f64 / secs; let was = v[model].as_f64().unwrap_or(now); v[model] = json!(((was + now * 2.0) / 3.0 * 10.0).round() / 10.0); fs::write(file, v.to_string()).ok();
}
/// The turns of a chat as it is kept: `given` holds the passages that went with a question.
pub fn turns(msgs: &[Value]) -> Vec<Turn> { msgs.iter().map(|m| Turn { user: m["role"] == "user", text: m["content"].as_str().unwrap_or("").into(), given: m["given"].as_array().into_iter().flatten().filter_map(|r| Some((r[0].as_u64()? as u32, r[1].as_u64()? as u32))).collect() }).collect() }
/// A conversation ready to be read by the model: what it hears, from which turn on, and what was chosen for the last question.
pub struct Ready { pub said: Vec<Value>, pub from: usize, pub turns: Vec<Turn>, pub all: bool, pub part: Option<f32> }

fn number(p: &Path) -> Option<u32> { (p.extension()? == "json").then(|| p.file_stem()?.to_str()?.parse().ok())? }
fn list(dir: &Path) -> Vec<(u32, PathBuf)> { let mut v: Vec<(u32, PathBuf)> = fs::read_dir(dir).into_iter().flatten().flatten().filter_map(|e| Some((number(&e.path())?, e.path()))).collect(); v.sort(); v }
/// Open a document and keep its text in `dir`. The same file again takes the place of the first.
pub fn add(dir: &Path, file: &Path) -> Result<Value, String> { add_with(dir, file, None) }
pub fn add_with(dir: &Path, file: &Path, eyes: Option<&crate::scan::Eyes>) -> Result<Value, String> { let d = crate::open_with(file, eyes)?; put(dir, d) }
pub fn put(dir: &Path, d: Doc) -> Result<Value, String> {
    fs::create_dir_all(dir).map_err(|e| e.to_string())?; let all = list(dir); let same = all.iter().find(|(_, p)| fs::read(p).ok().and_then(|b| serde_json::from_slice::<Doc>(&b).ok()).map_or(false, |o| o.name == d.name)).map(|x| x.0); let n = same.unwrap_or_else(|| all.last().map_or(1, |x| x.0 + 1));
    let (f, t) = (dir.join(format!("{n}.json")), dir.join(format!("{n}.part"))); fs::write(&t, serde_json::to_vec(&d).map_err(|e| e.to_string())?).and_then(|_| fs::rename(&t, &f)).map_err(|e| format!("{}: {e}", f.display()))?;
    Ok(json!({"n": n, "name": d.name, "size": d.size(), "words": d.words(), "note": d.note, "scans": d.pages.iter().filter(|p| p.scan).count(), "blind": d.note.contains("not read"), "ideas": asked::ideas(&reckon::tables(std::slice::from_ref(&d)))}))
}
pub fn remove(dir: &Path, n: u32) { fs::remove_file(dir.join(format!("{n}.json"))).ok(); }

/// What the model is told, by the language it is asked in: before the text, when the text speaks of all that is asked, when
/// it speaks of some of it, when it hardly does, and about a word that is nowhere in it. In the place of the first word,
/// what is said for a summary or a list: without it a small model writes two pages, and is cut before the end.
const SAY: [(&str, &str, &str, &str, &str, &str, [&str; 2]); 6] = [
    ("English", "Here is what {} says.", "Answer briefly, from this text only.", "Answer briefly, from this text only. If it does not say it, say that the document does not say it.", "This text may not hold the answer. If it does not, say that the document does not say it.", "The document never speaks of {}.", [" briefly,", " in a few short lines,"]),
    ("French", "Voici ce que dit {}.", "Réponds brièvement, en français, avec ce texte seulement.", "Réponds brièvement, en français, avec ce texte seulement. S'il ne le dit pas, dis que le document ne le dit pas.", "Réponds en français. Ce texte ne contient peut-être pas la réponse : dans ce cas, dis que le document ne le dit pas.", "Le document ne parle jamais de {}.", [" brièvement,", " en quelques lignes courtes,"]),
    ("Spanish", "Esto es lo que dice {}.", "Responde brevemente, en español, solo con este texto.", "Responde brevemente, en español, solo con este texto. Si no lo dice, di que el documento no lo dice.", "Responde en español. Puede que este texto no tenga la respuesta: en ese caso, di que el documento no lo dice.", "El documento nunca habla de {}.", [" brevemente,", " en unas pocas líneas cortas,"]),
    ("German", "Das steht in {}.", "Antworte kurz, auf Deutsch, nur mit diesem Text.", "Antworte kurz, auf Deutsch, nur mit diesem Text. Wenn es dort nicht steht, sage, dass das Dokument es nicht sagt.", "Antworte auf Deutsch. Vielleicht steht die Antwort nicht in diesem Text: dann sage, dass das Dokument es nicht sagt.", "Das Dokument spricht nie von {}.", [" kurz,", " in wenigen kurzen Zeilen,"]),
    ("Italian", "Ecco che cosa dice {}.", "Rispondi brevemente, in italiano, solo con questo testo.", "Rispondi brevemente, in italiano, solo con questo testo. Se non lo dice, di' che il documento non lo dice.", "Rispondi in italiano. Forse questo testo non contiene la risposta: in quel caso, di' che il documento non lo dice.", "Il documento non parla mai di {}.", [" brevemente,", " in poche righe brevi,"]),
    ("Portuguese", "Eis o que diz {}.", "Responde brevemente, em português, só com este texto.", "Responde brevemente, em português, só com este texto. Se não o disser, diz que o documento não o diz.", "Responde em português. Talvez este texto não tenha a resposta: nesse caso, diz que o documento não o diz.", "O documento nunca fala de {}.", [" brevemente,", " em poucas linhas curtas,"]),
];
/// The documents of `dir`, cut and counted once.
pub struct Shelf { pub lib: Library, nums: Vec<u32>, first: Vec<usize>, /** how many passages the conversation already holds are laid again beside a new question: a small model forgets what it read three answers ago */ pub again: usize, pub gate: bool, /** each question is read on its own, with the last exchange said again when it leans on it: a small model repeats its own answers otherwise */ pub alone: bool, tongue: Option<&'static str>, pub tables: Vec<Table>, /** the pages of each document that were pictures */ scans: Vec<Vec<usize>>, /** which documents are tables, and nothing much around them */ sheets: Vec<bool> }
impl Shelf {
    pub fn open(dir: &Path) -> Option<Arc<Shelf>> {
        type Seen = Option<(PathBuf, Vec<(u32, PathBuf, u64)>, Arc<Shelf>)>; static LAST: Mutex<Seen> = Mutex::new(None);
        let l: Vec<(u32, PathBuf, u64)> = list(dir).into_iter().map(|(n, p)| { let t = p.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos() as u64); (n, p, t) }).collect(); if l.is_empty() { return None }
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner()); if let Some((d, k, s)) = &*last { if d == dir && *k == l { return Some(s.clone()) } }
        let ds: Vec<(u32, Doc)> = l.iter().filter_map(|(n, p, _)| Some((*n, serde_json::from_slice(&fs::read(p).ok()?).ok()?))).collect(); if ds.is_empty() { return None } let s = Arc::new(Shelf::of(ds)); *last = Some((dir.into(), l, s.clone())); Some(s)
    }
    pub fn of(ds: Vec<(u32, Doc)>) -> Shelf { let (nums, docs): (Vec<u32>, Vec<Doc>) = ds.into_iter().unzip(); let tables = reckon::tables(&docs); let sheets = docs.iter().map(|d| d.unit == Unit::Sheet || { let (mut t, mut all) = (0, 1); for b in d.pages.iter().flat_map(|p| &p.blocks) { all += b.text.len(); if b.table { t += b.text.len() } } t * 10 >= all * 8 }).collect(); let scans = docs.iter().map(|d| (1..=d.pages.len()).filter(|i| d.pages[i - 1].scan).collect()).collect(); let lib = Library::new(&docs); let first = (0..nums.len()).map(|d| lib.all.iter().position(|p| p.doc == d).unwrap_or(lib.all.len())).collect(); let tongue = tongue(&lib.all.iter().take(6).map(|p| &p.text[..]).collect::<Vec<_>>().join(" ")); Shelf { lib, nums, first, again: 2, gate: true, alone: true, tongue, tables, scans, sheets } }
    /// A question that is a calculation over a table is not for the model: it is made here, on the cells. Gives what an
    /// answer gives, `text` and `doc`, or nothing when the question is not one, or not one that was understood to the last word.
    pub fn figure(&self, msgs: &[Value]) -> Option<Value> {
        let q = msgs.last()?["content"].as_str()?; if self.tables.is_empty() { return None } let old: Option<Plan> = msgs.iter().rev().nth(1).and_then(|m| serde_json::from_value(m["plan"].clone()).ok()); let more = old.and_then(|o| asked::again(&self.tables, &o, q));
        let plan = match more { Some(p) => p, None => match asked(&self.tables, q) {
            Asked::Plan(p, left) if left.is_empty() => p,
            Asked::Which(w, names) if self.sheets.iter().all(|s| *s) => { let n = names.iter().map(|n| format!("\u{201c}{n}\u{201d}")).collect::<Vec<_>>(); let text = format!("{} {}. Which one do you mean?", if w.is_empty() { "I could work on".into() } else if w == "sheet" { "Several sheets fit:".to_string() } else { format!("\u{201c}{w}\u{201d} could be") }, match &n[..] { [a @ .., b] => format!("{} or {b}", a.join(", ")), _ => String::new() }); return Some(json!({"text": text, "doc": {"given": [], "src": "", "from": [], "which": {"q": q, "names": names}}})) }
            // a model shown a few rows of a long table would make a number up: what was not understood is said instead
            Asked::Plan(p, left) if self.sheets.iter().all(|s| *s) && self.tables[p.table].rows.len() > 60 && p.op != Op::Look && left.len() < 3 && !left.iter().any(|w| ["explain", "mean", "means", "describe", "why", "summary", "summarize", "summarise", "tell"].contains(&&w[..])) => { let t = &self.tables[p.table]; let w = left.iter().map(|w| format!("\u{201c}{w}\u{201d}")).collect::<Vec<_>>().join(" and ");
                let text = if left.iter().all(|w| asked::absent(&self.tables, w)) { format!("{w} {} nowhere in this table, so I did not calculate anything.", if left.len() > 1 { "are" } else { "is" }) } else { format!("I did not understand {w} in this question, so I did not calculate anything.") }; let names: Vec<&str> = t.cols.iter().map(|c| &c.name[..]).filter(|n| !n.is_empty()).take(14).collect();
                return Some(json!({"text": format!("{text} Its columns are: {}{}.", names.join(", "), if t.cols.len() > names.len() { "\u{2026}" } else { "" }), "doc": {"given": [], "src": "", "from": []}})) }
            _ => return None } };
        // in a text with tables here and there, only a calculation that names a column is taken for one
        let d = self.tables[plan.table].doc; let one = plan.op == Op::Look && plan.col.is_some() && !plan.tests.is_empty() && self.tables[plan.table].rows.iter().enumerate().filter(|(r, _)| plan.tests.iter().all(|x| x.holds(&self.tables[plan.table], *r))).count() == 1; if !self.sheets[d] && (plan.op == Op::Look && !one || plan.col.is_none() && plan.tests.is_empty()) { return None }
        match reckon::reckon(&self.tables, &plan) {
            Ok(t) => { let eye = self.eye(d, std::iter::once(self.tables[plan.table].page)); let place = if self.lib.names.len() > 1 || !self.sheets[d] { format!(", in {}{}", self.lib.names[d], if self.lib.units[d] == Unit::Page { format!(", page {}", self.tables[plan.table].page) } else { String::new() }) } else if self.lib.units[d] == Unit::Sheet && self.tables.iter().filter(|x| x.doc == d).count() > 1 && !self.tables[plan.table].name.is_empty() { format!(", in \u{201c}{}\u{201d}", self.tables[plan.table].name) } else { String::new() };
                let mut c = serde_json::to_value(&t).unwrap_or_default(); c["plan"] = json!(plan); if let Some(o) = c.as_object_mut() { o.remove("text"); o.remove("line"); } Some(json!({"text": t.text, "doc": {"given": [], "src": format!("{}{place}{eye}", t.line), "from": [], "calc": c}})) }
            Err(e) if self.sheets[d] => Some(json!({"text": e, "doc": {"given": [], "src": "", "from": []}})), Err(_) => None,
        }
    }
    fn at(&self, r: Ref) -> Option<usize> { let d = self.nums.iter().position(|n| *n == r.0)?; let i = self.first[d] + r.1 as usize; self.lib.all.get(i).filter(|p| p.doc == d).map(|_| i) }
    fn name_of(&self, i: usize) -> Ref { let d = self.lib.all[i].doc; (self.nums[d], (i - self.first[d]) as u32) }
    fn ids(&self, v: &[Ref]) -> Vec<usize> { v.iter().filter_map(|r| self.at(*r)).collect() }
    pub fn refs(&self, v: &[usize]) -> Vec<Ref> { v.iter().map(|i| self.name_of(*i)).collect() }
    /// "lease.pdf", "lease.pdf and notes.md", "these 3 documents".
    fn names(&self) -> String { match &self.lib.names[..] { [a] => a.clone(), [a, b] => format!("{a} and {b}"), v => format!("these {} documents", v.len()) } }

    /// A question as the model hears it, after the passages that go with it. What is asked of it is said in the language of the
    /// question, so that it answers in it, and depends on how much of the question the passages speak of: a small model that
    /// is always told it may find nothing finds nothing, and one that is never told makes something up.
    fn words(&self, given: &[usize], q: &str, said: &str) -> String {
        if given.is_empty() { return said.into() } let at = |l: Option<&str>| SAY.iter().find(|s| Some(s.0) == l).unwrap_or(&SAY[0]); let l = at(tongue(q)); let cover = self.lib.cover(q, given); let no = self.lib.absent(q);
        let how = if !self.gate { l.3.to_string() } else if about_all(q) || about_numbers(q) { l.2.replace(l.6[0], if at_length(q) { "" } else { l.6[1] }) } else if cover >= 0.6 { l.2.into() } else if cover >= 0.3 { l.3.into() } else { l.4.into() }; let hint = if no.is_empty() || !self.gate || about_all(q) || about_numbers(q) { String::new() } else { format!(" {}", l.5.replace("{}", &no.iter().map(|w| format!("\u{201c}{w}\u{201d}")).collect::<Vec<_>>().join(", "))) };
        format!("{}\n\n{}\n\n{how}{hint}\n\n{said}", at(self.tongue).1.replace("{}", &self.names()), self.lib.lay(given, about_all(q) && given.len() < self.lib.all.len()))
    }
    /// Every turn as the model hears it.
    pub fn say(&self, ts: &[Turn]) -> Vec<Value> {
        let Some(i) = ts.iter().rposition(|t| t.user && !t.given.is_empty()).filter(|_| self.alone) else { return self.whole_talk(ts) }; let q = &ts[i]; let mut said = q.text.clone(); let short = |t: &str, n: usize| t.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(n).collect::<String>();
        if let [.., a, b] = &ts[..i] { if a.user && !b.user && leans(&q.text) && !about_all(&q.text) && !about_numbers(&q.text) { said = format!("{}\n{}\n\n{said}", short(&a.text, 200), short(&b.text, 400)) } }
        let mut v = vec![json!({"role": "user", "content": self.words(&self.ids(&q.given), &q.text, &said)})]; v.extend(self.whole_talk(&ts[i + 1..])); v // "shorter", "in French": the answer they speak of comes with them
    }
    fn whole_talk(&self, ts: &[Turn]) -> Vec<Value> { ts.iter().map(|t| json!({"role": if t.user { "user" } else { "assistant" }, "content": if t.user { self.words(&self.ids(&t.given), &t.text, &t.text) } else { t.text.clone() }})).collect() }
    /// Choose what goes with the last question. `ts`: the turns the conversation still holds. It says whether the model now
    /// has all of the documents, and when it was asked about the whole and has not, how much of it.
    pub fn choose(&self, ts: &mut [Turn], room: Room, size: &dyn Fn(&str) -> usize) -> (bool, Option<f32>) {
        let Some((last, old)) = ts.split_last_mut() else { return (false, None) }; let have: HashSet<usize> = old.iter().flat_map(|t| self.ids(&t.given)).collect(); let before = old.iter().rev().find(|t| t.user).map_or("", |t| &t.text[..]); last.given.clear(); let some = if about_all(&last.text) || about_numbers(&last.text) { room.whole } else { room.some }; // a question about all of it is worth a longer look
        if !old.is_empty() && !have.is_empty() && about_answer(&last.text) { return (have.len() == self.lib.all.len(), None) }
        if self.alone { // everything was read already: it still is, and only the question is new
            let whole = old.iter().rev().find(|t| t.user && !t.given.is_empty()).map_or(false, |t| t.given.len() == self.lib.all.len()); let none = HashSet::new(); let room = if whole { Room { whole: usize::MAX, ..room } } else { room }; let mut g = self.lib.give(&last.text, before, &none, room.whole, size); if !g.all { g = self.lib.give(&last.text, before, &none, some, size) } last.given = self.refs(&g.new); return (g.all, g.part)
        }
        let mut g = if have.len() == self.lib.all.len() { Given { new: vec![], all: true, part: None } } else { self.lib.give(&last.text, before, &have, room.whole, size) }; if !g.all { g = self.lib.give(&last.text, before, &have, some, size) }
        if self.again > 0 && !have.is_empty() && !about_all(&last.text) { let best = self.lib.best(&last.text, before); let top = best.first().map_or(0.0, |b| b.1); let more: Vec<usize> = best.iter().take(self.again).filter(|b| b.1 > top * 0.5 && have.contains(&b.0) && !g.new.contains(&b.0)).map(|b| b.0).collect(); g.new.extend(more); g.new.sort_unstable() }
        last.given = self.refs(&g.new); (g.all, g.part)
    }
    /// Lay out a whole conversation. `tokens` counts what the model would read; past `cap` the oldest turns are left out,
    /// many at once: every time some are, what is left has to be read again.
    pub fn ready(&self, msgs: &[Value], from: usize, mut room: Room, cap: usize, size: &dyn Fn(&str) -> usize, tokens: &dyn Fn(&[Value]) -> usize) -> Ready {
        let mut ts = turns(msgs); let n = ts.len(); let mut from = if ts.get(from).map_or(false, |t| t.user) { from } else { 0 };
        loop {
            let (all, part) = self.choose(&mut ts[from..], room, size); let said = self.say(&ts[from..]); let next = |from: usize| (from + 1..n).find(|i| ts[*i].user); if tokens(&said) <= cap { return Ready { said, from, turns: ts[from..].to_vec(), all, part } }
            match next(from) { Some(i) => { from = i; while let Some(i) = next(from) { if tokens(&self.say(&ts[from..n - 1])) <= cap / 3 { break } from = i } } None if room.some > 100 => { room.some /= 2; room.whole = room.some } None => return Ready { said, from, turns: ts[from..].to_vec(), all, part } }
        }
    }
    /// Where an answer comes from, in a line for people, and the passages behind it.
    pub fn source(&self, ts: &[Turn], answer: &str, part: Option<f32>) -> (String, Vec<Ref>, Vec<String>) {
        let Some(q) = ts.iter().rev().find(|t| t.user) else { return Default::default() }; let mut all: Vec<usize> = if self.alone && !q.given.is_empty() { self.ids(&q.given) } else { ts.iter().flat_map(|t| self.ids(&t.given)).collect() }; all.sort_unstable(); all.dedup(); if all.is_empty() { return Default::default() }
        if let Some(p) = part.filter(|p| *p < 0.97) { let much = match p { p if p < 0.08 => "a small part".into(), p if p < 0.29 => format!("about a {}", if p < 0.14 { "tenth" } else if p < 0.22 { "fifth" } else { "quarter" }), p if p < 0.42 => "about a third".into(), p if p < 0.6 => "about half".into(), _ => "most".to_string() }; return (format!("It read {much} of {}, from start to end", self.names()), self.refs(&all), vec![]) }
        let bad = self.lib.made_up(answer, &ts.iter().filter(|t| t.user).map(|t| &t.text[..]).collect::<Vec<_>>().join(" "), &all); let new = self.ids(&q.given);
        if denies(answer) { let near = if all.len() == self.lib.all.len() { return (format!("It read all of {}", self.names()), self.refs(&all), vec![]) } else if new.is_empty() { all } else { new }; return (format!("It looked in {}", self.places(&near)), self.refs(&near), bad) }
        if about_all(&q.text) && all.len() == self.lib.all.len() { return (format!("It read all of {}", self.names()), self.refs(&all), bad) }
        // a word of the question that the document never uses: whatever the answer says of it did not come from there
        let no = self.lib.absent(&q.text); let no = if no.is_empty() || about_all(&q.text) || about_numbers(&q.text) { String::new() } else { let w: Vec<String> = no.iter().map(|w| format!("\u{201c}{w}\u{201d}")).collect(); format!(". It never says {}", w.join(" or ")) };
        let r: Vec<usize> = self.lib.rests_on(answer, &q.text, &all).into_iter().map(|x| x.0).collect(); if r.is_empty() { return (if no.is_empty() { no } else { format!("It looked in {}{no}", self.places(&all)) }, self.refs(&all), bad) } (format!("From {}{no}", self.places(&r)), self.refs(&r), bad)
    }
    /// What was read on a picture is said to be: a scan can be misread.
    fn eye(&self, d: usize, mut pages: impl Iterator<Item = usize>) -> &'static str { if self.scans[d].is_empty() { "" } else if self.lib.units[d] != Unit::Page { ", read from the picture" } else if pages.all(|p| self.scans[d].contains(&p)) { ", read from a scan" } else { "" } }
    /// "lease.pdf, pages 3 and 7".
    fn places(&self, v: &[usize]) -> String {
        let mut v = v.to_vec(); v.sort_unstable(); let mut by: Vec<(usize, Vec<usize>)> = vec![]; for i in v { let d = self.lib.all[i].doc; match by.last_mut() { Some(l) if l.0 == d => l.1.push(i), _ => by.push((d, vec![i])) } }
        let and = |v: Vec<String>| match &v[..] { [] => String::new(), [a] => a.clone(), [a @ .., b] => format!("{} and {b}", a.join(", ")) };
        by.into_iter().map(|(d, v)| { use crate::Unit::*; let ps = v.iter().map(|i| &self.lib.all[*i]); let l = match self.lib.units[d] {
            Page | Slide => { let mut n: Vec<usize> = ps.flat_map(|p| p.page..=p.last).collect(); n.dedup(); let w = if self.lib.units[d] == Page { "page" } else { "slide" }; let mut o: Vec<String> = vec![]; let mut i = 0; while i < n.len() { let s = i; while i + 1 < n.len() && n[i + 1] == n[i] + 1 { i += 1 } if i > s + 1 { o.push(format!("{} to {}", n[s], n[i])) } else { o.extend(n[s..=i].iter().map(|x| x.to_string())) } i += 1 } format!("{w}{} {}", if n.len() > 1 { "s" } else { "" }, and(o)) }
            Sheet | None => { let mut n: Vec<String> = ps.map(|p| if self.lib.units[d] == Sheet { p.head.clone() } else { p.head.rsplit(", ").next().unwrap_or("").to_string() }).filter(|h| !h.is_empty() && h.chars().count() < 70).map(|h| format!("\u{201c}{h}\u{201d}")).collect(); n.dedup(); and(n) } };
            let eye = self.eye(d, v.iter().flat_map(|i| self.lib.all[*i].page..=self.lib.all[*i].last)); if l.is_empty() { format!("{}{eye}", self.lib.names[d]) } else { format!("{}, {l}{eye}", self.lib.names[d]) } }).collect::<Vec<_>>().join("; ")
    }
    /// Passages as people read them: where each one is, its text, and the words of the answer in it.
    pub fn show(&self, v: &[Ref], answer: &str, question: &str) -> Vec<Value> {
        let ids = self.ids(v); let leads = about_all(question) && ids.len() < self.lib.all.len(); let marks: HashMap<usize, Vec<(usize, usize)>> = self.lib.marks(answer, question, &ids).into_iter().collect();
        ids.iter().map(|i| { let p = &self.lib.all[*i]; let t = if leads { lead(&p.text) } else { &p.text[..] }; let mut o: Vec<Value> = vec![]; let mut s = 0; for (a, b) in marks.get(i).into_iter().flatten().filter(|m| m.1 <= t.len()) { if *a > s { o.push(json!([t[s..*a], 0])) } o.push(json!([t[*a..*b], 1])); s = *b } if s < t.len() { o.push(json!([t[s..], 0])) } let place = self.lib.place(*i); json!({"name": self.lib.names[p.doc], "place": place, "head": if place == p.head || place.starts_with("sheet") { "" } else { &p.head[..] }, "text": o}) }).collect()
    }
}
/// "And when do I get it back?", "why?": it makes no sense without what was said before it.
pub fn leans(q: &str) -> bool { const L: &str = " it its they them their this that these those he she him her his one ones there then and also instead why else same other cela ca ce c il elle ils elles le la les lui leur leurs celui celle y en et aussi alors pourquoi autre meme eso esto ello lo los las el ella y tambien entonces porque otro es das dies er sie ihn ihm ihr und auch dann warum anderer dort "; let w = fold(q); let useful = w.iter().filter(|w| !dull(w)).count(); useful < 2 || w.len() < 12 && (w.first().map_or(false, |w| [" and ", " et ", " y ", " und ", " e "].contains(&&format!(" {w} ")[..])) || useful < 4 && w.iter().skip(1).any(|w| L.contains(&format!(" {w} ")) && !["le", "la", "les", "lo", "los", "las", "el", "es", "das", "il", "y", "en", "e", "et", "and", "und", "there", "ce", "c", "that", "this", "one"].contains(&&w[..]))) }
/// "In detail", "all the dates": a few lines would not do.
fn at_length(q: &str) -> bool { fold(q).iter().any(|w| " all every each full complete long detail details detailed paragraph paragraphs page pages chapter chapters tous toutes complet complete long detaille detaillee paragraphes chapitre chapitres todo todos todas completo detalle detallado parrafos paginas capitulos alle allen jede ausfuhrlich detailliert absatze seiten kapitel tutti tutte dettagliato paragrafi pagine capitoli detalhado capitulos ".contains(&format!(" {w} "))) }
/// "Shorter", "in French please", "thanks": it is about the answer, there is nothing to look for.
pub fn about_answer(q: &str) -> bool {
    let w = fold(q); if w.is_empty() || w.len() > 9 { return w.is_empty() } const T: &str = " shorter longer simpler translate rewrite rephrase reformulate again thanks thank thx bullets plus court courte longue traduis traduire traduit reformule reecris merci simple simplement corto traduce traducelo gracias kurzer ubersetze danke english french spanish german italian francais anglais espagnol allemand ingles frances aleman englisch franzosisch deutsch spanisch ok okay great perfect parfait super "; const L: &str = " it this that answer in into as to make say please s il te vous plait en ca le la reponse more words lines sentence phrases lignes mots with avec y por favor bitte auf und noch encore very much beaucoup ";
    let hit = w.iter().any(|w| T.contains(&format!(" {w} "))); hit && w.iter().all(|w| T.contains(&format!(" {w} ")) || L.contains(&format!(" {w} ")) || dull(w) || w.bytes().all(|c| c.is_ascii_digit()))
}
/// The answer says that the document does not say it.
pub fn denies(a: &str) -> bool {
    let s: String = a.chars().take(260).collect::<String>().to_lowercase().replace('’', "'").replace('*', ""); if s.contains("there is no ") && s.contains("mentioned") { return true } const N: [&str; 62] = ["nunca fala", "does not answer", "not hold the answer", "never speaks", "never mentions", "ne le dit pas", "ne le précise pas", "ne parle jamais", "ne contient peut-être pas", "no lo dice", "nunca habla", "no contiene", "es nicht sagt", "steht nicht", "spricht nie", "non lo dice", "non parla mai", "não o diz", "does not say", "doesn't say", "does not mention", "doesn't mention", "does not specify", "doesn't specify", "does not provide", "does not state", "does not contain", "does not include", "does not give", "not mentioned", "not specified", "not stated", "not provided", "not in the document", "not in the text", "no information", "no mention", "do not say", "do not mention", "cannot find", "could not find", "ne dit pas", "ne mentionne pas", "ne précise pas", "ne contient pas", "ne parle pas", "ne fournit pas", "ne donne pas", "n'indique pas", "pas mentionné", "pas indiqué", "pas précisé", "pas dans le document", "aucune information", "aucune mention", "no dice", "no menciona", "no especifica", "no indica", "sagt nicht", "nicht erwähnt", "keine information"]; N.iter().any(|x| s.contains(x))
}
