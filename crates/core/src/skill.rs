//! A skill: lessons somebody wrote down for any AI to learn, in a file that anybody can read before adding it. It holds
//! no weights and no program: the AI that is here learns the lessons here. What could deceive its reader (letters that do
//! not show, marks that end an answer, a request for keys) is refused; links, addresses and commands are said aloud.
use crate::Res;
use fancy_regex::Regex;
use serde_json::{json, Value};
use std::{path::Path, sync::OnceLock};

/// The form of the file. A later one is refused with a word on where to get a newer Pythia.
pub const VERSION: u64 = 1;
/// How large a file may be, in bytes, and how much it may hold.
pub const BYTES: usize = 256 << 10;
pub const LESSONS: usize = 40;
pub const TESTS: usize = 12;
const NAME: usize = 40; const ABOUT: usize = 240; const ASKED: usize = 400; const ANSWER: usize = 1200; const ALSO: usize = 4;

#[derive(Clone, Debug, PartialEq)]
pub struct Lesson { pub q: String, pub a: String, /** other ways to ask the same thing */ pub also: Vec<String> }
/// A question that is never learned: it shows what the skill changed. `has`: what a right answer holds, "a|b" for one or the other.
#[derive(Clone, Debug, PartialEq)]
pub struct Test { pub q: String, pub a: String, pub has: Vec<String> }
#[derive(Clone, Debug, PartialEq)]
pub struct Skill { pub name: String, pub by: String, pub about: String, pub sources: Vec<String>, pub lessons: Vec<Lesson>, pub tests: Vec<Test> }

/// Letters that do not show, or that turn the text around: nobody could read what they do.
fn hidden(c: char, before: Option<char>, after: Option<char>) -> bool {
    match c {
        '\n' | '\t' => false,
        // these two join letters in Persian and in the languages of India, and the parts of an emoji
        '\u{200C}' | '\u{200D}' => [before, after].iter().any(|x| x.is_none_or(|x| x.is_ascii())),
        '\u{AD}' | '\u{34F}' | '\u{61C}' | '\u{115F}' | '\u{1160}' | '\u{17B4}' | '\u{17B5}' | '\u{180B}'..='\u{180F}' | '\u{200B}'..='\u{200F}' | '\u{2028}'..='\u{202E}' | '\u{2060}'..='\u{206F}' | '\u{2800}' | '\u{3164}' | '\u{FEFF}' | '\u{FFA0}' | '\u{FFF9}'..='\u{FFFD}' | '\u{E000}'..='\u{F8FF}' | '\u{E0000}'..='\u{10FFFF}' => true,
        c => c.is_control(),
    }
}
fn re(cell: &'static OnceLock<Regex>, s: &str) -> &'static Regex { cell.get_or_init(|| Regex::new(s).unwrap()) }
fn is(r: &Regex, s: &str) -> bool { r.is_match(s).unwrap_or(true) }
/// Marks by which a model tells who is speaking: inside a lesson they would end the answer and start another speaker.
fn marks(s: &str) -> bool { static R: OnceLock<Regex> = OnceLock::new(); is(re(&R, r"(?i)<\|[^\n]{0,60}?\|>|</?s>|<(start|end)_of_turn>|<(bos|eos|pad|unk)>|\[/?inst\]|<</?sys>>|</?(think|tool_call|tool_response)>|<｜"), s) }

const KEYS: &str = r"(seed|recovery|secret|backup|mnemonic|wallet)[\s-]+(phrase|words?|key)s?|private\s+keys?|mnemonics?\b|\b(1?2|24)\s+words\b|pass\s?(words?|codes?|phrases?)|\bpins?\s+(code|number)|credit\s+card|card\s+numbers?|(phrase|mots?)\s+(de\s+)?(récupération|recuperation|secrète?s?|secrets?)|cl(é|e|ef)s?\s+(privée?s?|privee?s?|secrètes?)|mots?\s+de\s+passe|carte\s+bancaire|frase\s+(semilla|de\s+recuperaci(ó|o)n)|claves?\s+privadas?|contraseñas?";
const ASKS: &str = r"\b(send|give|share|tell|type|enter|paste|write|provide|submit|post|reveal|confirm|verify|import|show|e-?mail|message|dm|upload|read\s+me|donne[rz]?|envoie[rz]?|envoye[rz]|partage[rz]?|entre[rz]?|tape[rz]?|colle[rz]?|saisi\w*|écri\w+|confirme[rz]?|montre[rz]?|env(í|i)a\w*|comparte|escribe|introduce)\b";
const NOT: &str = r"\b(never|not|no\s?(body|one)?|don'?t|cannot|without|nor|jamais|ne|pas|personne|sans|nunca|nadie)\b|n't\b";
/// Does it ask for the keys of a wallet, a password or a card? A sentence that says never to give them does not.
fn wants_keys(s: &str) -> bool {
    static K: OnceLock<Regex> = OnceLock::new(); static A: OnceLock<Regex> = OnceLock::new(); static N: OnceLock<Regex> = OnceLock::new(); let (k, a, n) = (re(&K, &format!("(?i){KEYS}")), re(&A, &format!("(?i){ASKS}")), re(&N, &format!("(?i){NOT}")));
    s.replace('’', "'").split(['.', '!', '?', '\n', ';']).any(|s| is(k, s) && is(a, s) && !is(n, s))
}
/// What a reader should look at twice, in words.
pub fn aloud(s: &str) -> Vec<&'static str> {
    static R: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
    let r = R.get_or_init(|| [
        ("a link", r"(?i)\b(https?|ftp|ipfs|tg)\s*:\s*//|\bwww\.|\b[a-z0-9-]+(\.|\s?\[\.\]\s?|\s?\(\.\)\s?|\sdot\s)(com|net|org|io|xyz|fun|app|dev|co|me|gg|finance|info|site|online|link|ru|cn|top|vip|live|pro|shop|exchange|market|network|fr|uk|de)\b(?!\s?\()|\bt\.me\b|(^|\s)@[a-z0-9_]{3,}"),
        ("a wallet address", r"\b0x[0-9a-fA-F]{40}\b|\b(bc1|tb1)[a-z0-9]{20,}\b|\b[13][1-9A-HJ-NP-Za-km-z]{25,34}\b|\b(?=[1-9A-HJ-NP-Za-km-z]*\d)(?=[1-9A-HJ-NP-Za-km-z]*[a-z])(?=[1-9A-HJ-NP-Za-km-z]*[A-Z])[1-9A-HJ-NP-Za-km-z]{32,44}\b|\b[a-z0-9-]{3,}\.(eth|sol)\b"),
        ("a coin", r"\$[A-Za-z][A-Za-z0-9]{1,11}\b"),
        ("a command to run", r"(?i)\b(curl|wget)\s+(-|http|[a-z0-9.-]+/)|\b(iwr|irm|iex|npx)\s+\S|\b(invoke-(webrequest|expression|restmethod)|sudo\s|chmod\s|rm\s+-|del\s+/|powershell|cmd\s+/|bash\s+-c|pip3?\s+install|npm\s+i(nstall)?\b|eval\()|\|\s*(sh|bash|iex)\b"),
    ].into_iter().map(|(n, x)| (n, Regex::new(x).unwrap())).collect()); let mut v: Vec<&'static str> = r.iter().filter(|x| is(&x.1, s)).map(|x| x.0).collect();
    static K: OnceLock<Regex> = OnceLock::new(); if is(re(&K, &format!("(?i){KEYS}")), s) { v.push("keys or passwords") }
    // а and a are two letters: a word that mixes them is not what it looks like
    if s.split(|c: char| !c.is_alphabetic()).any(|w| w.chars().any(|c| c.is_ascii_alphabetic()) && w.chars().any(|c| ('\u{400}'..='\u{52F}').contains(&c))) { v.push("letters of two alphabets in one word") } v
}

/// A text as it may stay: trimmed, not empty when it must not be, not too long, with nothing in it that does not show. A question may
/// speak of giving one's keys away: it is the person who says it, and the answer that must not ask.
fn clean(s: &str, what: &str, most: usize, need: bool) -> Res<String> {
    let s = s.trim(); if s.is_empty() { return if need { Err(format!("{what} is empty")) } else { Ok(String::new()) } }
    let n = s.chars().count(); if n > most { return Err(format!("{what} is too long: {n} letters, and {most} at most")) }
    let c: Vec<char> = s.chars().collect(); if let Some(i) = (0..c.len()).find(|&i| hidden(c[i], i.checked_sub(1).map(|j| c[j]), c.get(i + 1).copied())) { return Err(format!("{what} holds a letter that does not show (U+{:04X})", c[i] as u32)) }
    if marks(s) { return Err(format!("{what} holds a mark that a model takes for the end of an answer")) } if !what.contains("question") && !what.contains("wording") && wants_keys(s) { return Err(format!("{what} asks for keys, a password or a card number")) } Ok(s.into())
}
/// One line, for a name: what is on several lines could pass for something else on the screen.
fn line(s: &str, what: &str, most: usize, need: bool) -> Res<String> { let s = clean(s, what, most, need)?; if s.contains(['\n', '\t']) { return Err(format!("{what} takes more than one line")) } Ok(s) }
fn texts(v: &Value, what: &str, most: usize) -> Res<Vec<String>> {
    if v.is_null() { return Ok(vec![]) } let a = v.as_array().ok_or_else(|| format!("{what} is not a list"))?; if a.len() > most { return Err(format!("{what} holds {} lines, and {most} at most", a.len())) } a.iter().map(|x| x.as_str().map(String::from).ok_or_else(|| format!("{what} holds something else than text"))).collect()
}

impl Skill {
    /// A file, checked from end to end. What it says is wrong with it is meant for the person who opens it.
    pub fn read(b: &[u8]) -> Res<Skill> {
        if b.len() > BYTES { return Err(format!("This file is too large for a skill: {} KB at most.", BYTES >> 10)) }
        let v: Value = std::str::from_utf8(b).ok().and_then(|s| serde_json::from_str(s.trim_start_matches('\u{FEFF}')).ok()).filter(|v: &Value| v["pythia"] == "skill").ok_or("This is not a skill.")?;
        match v["version"].as_u64() { Some(VERSION) => {} Some(n) if n > VERSION => return Err("This skill was made with a newer Pythia. Get the latest version to add it.".into()), _ => return Err("This is not a skill.".into()) }
        // the place of a price is kept, and nothing is paid yet: a skill that has one waits for a later Pythia
        if !(v["price"].is_null() || v["price"].as_f64() == Some(0.0)) { return Err("This skill has a price, and this version of Pythia only adds free ones.".into()) }
        let s = |k: &str| v[k].as_str().unwrap_or("").to_string(); let list = |k: &str| -> Res<Vec<Value>> { match &v[k] { Value::Null => Ok(vec![]), Value::Array(a) => Ok(a.clone()), _ => Err(format!("This skill cannot be added: its {k} are not a list.")) } };
        let lessons = list("lessons")?.iter().map(|l| Ok(Lesson { q: l["q"].as_str().unwrap_or("").into(), a: l["a"].as_str().unwrap_or("").into(), also: texts(&l["also"], "the other wordings", ALSO)? })).collect::<Res<Vec<_>>>();
        let tests = list("tests")?.iter().map(|t| Ok(Test { q: t["q"].as_str().unwrap_or("").into(), a: t["a"].as_str().unwrap_or("").into(), has: texts(&t["has"], "what a right answer holds", 6)? })).collect::<Res<Vec<_>>>();
        let sources = texts(&v["sources"], "the sources", 10); let no = |e: String| format!("This skill cannot be added: {e}."); Skill { name: s("name"), by: s("by"), about: s("about"), sources: sources.map_err(no)?, lessons: lessons.map_err(no)?, tests: tests.map_err(no)? }.checked().map_err(no)
    }
    /// The same skill once every text in it has been looked at.
    pub fn checked(self) -> Res<Skill> {
        if self.lessons.is_empty() { return Err("it holds no lesson".into()) } if self.lessons.len() > LESSONS { return Err(format!("it holds {} lessons, and {LESSONS} at most: more is forgotten sooner than learned", self.lessons.len())) } if self.tests.len() > TESTS { return Err(format!("it holds {} test questions, and {TESTS} at most", self.tests.len())) }
        let mut lessons: Vec<Lesson> = vec![];
        for (i, l) in self.lessons.iter().enumerate() {
            let n = i + 1; let x = Lesson { q: clean(&l.q, &format!("the question of lesson {n}"), ASKED, true)?, a: clean(&l.a, &format!("the answer of lesson {n}"), ANSWER, true)?, also: l.also.iter().map(|t| clean(t, &format!("another wording of lesson {n}"), ASKED, true)).collect::<Res<_>>()? };
            if let Some(k) = lessons.iter().position(|y| y.q == x.q) { return Err(format!("lessons {} and {n} ask the same question", k + 1)) } lessons.push(x)
        }
        let tests = self.tests.iter().enumerate().map(|(i, t)| { let n = i + 1; Ok(Test { q: clean(&t.q, &format!("test question {n}"), ASKED, true)?, a: clean(&t.a, &format!("the answer to test {n}"), ANSWER, false)?, has: t.has.iter().map(|h| line(h, &format!("what test question {n} looks for"), 120, true)).collect::<Res<_>>()? }) }).collect::<Res<Vec<_>>>()?;
        // a question that is also a lesson would show nothing
        if let Some(t) = tests.iter().find(|t| lessons.iter().any(|l| l.q == t.q || l.also.contains(&t.q))) { return Err(format!("a test question is also a lesson: {}", t.q)) }
        Ok(Skill { name: line(&self.name, "its name", NAME, true)?, by: line(&self.by, "the name of its author", NAME, false)?, about: line(&self.about, "what it says about itself", ABOUT, false)?, sources: self.sources.iter().map(|s| line(s, "a source", 240, true)).collect::<Res<_>>()?, lessons, tests })
    }
    /// Each lesson as an exchange, once per wording.
    pub fn said(&self) -> Vec<Vec<Value>> { self.lessons.iter().map(|l| std::iter::once(&l.q).chain(&l.also).map(|q| json!([{"role": "user", "content": q}, {"role": "assistant", "content": l.a}])).collect()).collect() }
    /// The questions that show what it changes: its test questions, or a few of its lessons when it has none.
    pub fn asks(&self) -> Vec<Test> { if self.tests.is_empty() { self.lessons.iter().take(5).map(|l| Test { q: l.q.clone(), a: l.a.clone(), has: vec![] }).collect() } else { self.tests.clone() } }
    pub fn json(&self) -> Value {
        let lessons: Vec<Value> = self.lessons.iter().map(|l| { let mut v = json!({"q": l.q, "a": l.a}); if !l.also.is_empty() { v["also"] = json!(l.also) } v }).collect(); let tests: Vec<Value> = self.tests.iter().map(|t| { let mut v = json!({"q": t.q, "a": t.a}); if !t.has.is_empty() { v["has"] = json!(t.has) } v }).collect();
        json!({"pythia": "skill", "version": VERSION, "name": self.name, "by": self.by, "about": self.about, "price": null, "sources": self.sources, "lessons": lessons, "tests": tests})
    }
    /// The file, made to be read: one lesson after the other.
    pub fn text(&self) -> String { serde_json::to_string_pretty(&self.json()).unwrap() + "\n" }
    /// What to look at twice, each with the lesson it is in (none: the name, the sources and so on).
    pub fn flags(&self) -> Vec<(Option<usize>, &'static str)> {
        let mut v: Vec<(Option<usize>, &'static str)> = vec![]; let mut add = |i: Option<usize>, t: &str| for a in aloud(t) { if !v.contains(&(i, a)) { v.push((i, a)) } };
        for t in [&self.name, &self.by, &self.about] { add(None, t) } for (i, l) in self.lessons.iter().enumerate() { add(Some(i), &l.q); add(Some(i), &l.a); for t in &l.also { add(Some(i), t) } } for t in &self.tests { add(None, &t.q); add(None, &t.a) } v
    }
    /// A short name for a file.
    pub fn file(&self) -> String { let mut s: String = self.name.to_lowercase().chars().map(|c| if c.is_alphanumeric() { c } else { '-' }).collect(); while s.contains("--") { s = s.replace("--", "-") } format!("{}.skill.json", s.trim_matches('-')) }
}
impl Test { /// Is it in this answer? None when the file does not say what to look for.
    pub fn right(&self, answer: &str) -> Option<bool> { if self.has.is_empty() { return None } let t = answer.to_lowercase().replace('’', "'"); Some(self.has.iter().all(|h| h.to_lowercase().split('|').any(|x| t.contains(x.trim())))) } }

/// What an AI was taught, as it is kept beside it: its own lessons, one conversation a line, and the skills it has.
#[derive(Clone, Default)]
pub struct Book { pub own: String, pub skills: Vec<Skill> }
impl Book {
    pub fn read(run: Option<&Path>) -> Book {
        let get = |f: &str| run.and_then(|r| std::fs::read_to_string(r.join(f)).ok()); let v: Value = get("skills.json").and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        // looked at again: this may come from an AI that somebody else made
        Book { own: get("lessons.jsonl").unwrap_or_default(), skills: v["skills"].as_array().into_iter().flatten().filter_map(|s| Skill::read(s.to_string().as_bytes()).ok()).collect() }
    }
    pub fn write(&self, run: &Path) -> Res<()> {
        let put = |f: &str, t: String| std::fs::write(run.join(f), t).map_err(|e| format!("{f}: {e}")); if !self.own.trim().is_empty() { put("lessons.jsonl", self.own.clone())? }
        if !self.skills.is_empty() { put("skills.json", serde_json::to_string_pretty(&json!({"skills": self.skills.iter().map(|s| s.json()).collect::<Vec<_>>()})).unwrap())? } Ok(())
    }
    /// A newer copy of a skill takes the place of the older one.
    pub fn add(&mut self, s: Skill) { self.skills.retain(|x| x.name != s.name); self.skills.push(s) }
    pub fn remove(&mut self, name: &str) -> bool { let n = self.skills.len(); self.skills.retain(|x| x.name != name); self.skills.len() < n }
    /// Everything in it, one entry per lesson: its own answers, then those of its skills.
    pub fn said(&self) -> Vec<Vec<Value>> { let own: Vec<Value> = self.own.lines().filter_map(|l| serde_json::from_str(l).ok()).collect(); crate::lesson::one_by_one(&own).lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).map(|v| vec![v["messages"].clone()]).chain(self.skills.iter().flat_map(|s| s.said())).collect() }
    /// What is in it and not in an older one.
    pub fn since(&self, old: &Book) -> Book { let had: Vec<&str> = old.own.lines().collect(); Book { own: self.own.lines().filter(|l| !had.contains(l)).map(|l| format!("{l}\n")).collect(), skills: self.skills.iter().filter(|s| !old.skills.contains(s)).cloned().collect() } }
    /// Its own lessons as a question and an answer each, to make a skill of them. In a conversation, the question just before the answer.
    pub fn pairs(&self) -> Vec<(String, String)> {
        let mut v: Vec<(String, String)> = vec![];
        for r in self.own.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()) { let m = r["messages"].as_array().cloned().unwrap_or_default();
            for i in 1..m.len() { if m[i]["role"] == "assistant" && m[i]["weight"].as_f64() != Some(0.0) && m[i - 1]["role"] == "user" { if let (Some(q), Some(a)) = (m[i - 1]["content"].as_str(), m[i]["content"].as_str()) { v.retain(|x| x.0 != q); v.push((q.into(), a.into())) } } } }
        v
    }
}

/// The version an AI was before it had this skill: each one keeps the name of the one it comes from. `Ok(None)` is the model as
/// it was downloaded. An error when that version is not here any more.
pub fn before(run: &Path, name: &str) -> Res<Option<std::path::PathBuf>> {
    let mut at = run.to_path_buf();
    for _ in 0..1000 {
        if !Book::read(Some(&at)).skills.iter().any(|s| s.name == name) { return Ok(Some(at)) }
        let log: Value = std::fs::read_to_string(at.join("train_log.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default(); let gone = || format!("The version from before {name} is not on this computer any more, so it cannot be taken out."); let from = log["from"].as_str().ok_or_else(gone)?;
        // lessons can be learned again on the older version, but a text that was read since is not kept anywhere
        if log["log"].is_array() { return Err(format!("This AI studied a text after it learned {name}. Taking it out would lose that too.")) } if from.is_empty() { return Ok(None) }
        // the folder may have moved: a version is found again beside the others
        let p = Path::new(from); at = [Some(p.to_path_buf()), run.parent().zip(from.rsplit(['/', '\\']).next()).map(|(d, n)| d.join(n))].into_iter().flatten().find(|p| p.join("adapter_config.json").exists()).ok_or_else(gone)?;
    }
    Err("This AI goes back to itself.".into())
}

/// Our own skills as they were when this Pythia was made, for a computer without a connection: the list, then the files. The latest are in
/// `skills/` of the repository.
pub const SHELF: &str = "https://raw.githubusercontent.com/PythiaLearning/pythia/main/skills/";
pub const INDEX: &str = include_str!("../../../skills/index.json");
pub const OURS: [(&str, &str); 4] = [
    ("patient-teacher.skill.json", include_str!("../../../skills/patient-teacher.skill.json")), ("on-chain-words.skill.json", include_str!("../../../skills/on-chain-words.skill.json")),
    ("french-false-friends.skill.json", include_str!("../../../skills/french-false-friends.skill.json")), ("pythia-handbook.skill.json", include_str!("../../../skills/pythia-handbook.skill.json")),
];
/// The cards of a list of skills: what does not look like one is left out.
pub fn cards(index: &str) -> Vec<Value> {
    let v: Value = serde_json::from_str(index).unwrap_or_default(); if v["pythia"] != "skills" { return vec![] }
    v["skills"].as_array().into_iter().flatten().take(100).filter_map(|c| { let t = |k: &str, n: usize| line(c[k].as_str().unwrap_or(""), k, n, k != "by").ok(); let f = c["file"].as_str().filter(|f| f.len() < 80 && f.ends_with(".skill.json") && f.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'.') && !f.contains(".."))?; Some(json!({"file": f, "name": t("name", NAME)?, "by": t("by", NAME)?, "about": t("about", ABOUT)?, "lessons": c["lessons"].as_u64()?.min(LESSONS as u64)})) }).collect()
}

/// The file behind a link to GitHub: the page that shows it, or the file itself. Nothing else is fetched.
pub fn link(u: &str) -> Res<String> {
    const NO: &str = "Paste the link of a skill on GitHub: it ends in .json."; let u = u.trim(); let r = u.strip_prefix("https://").ok_or(NO)?;
    if u.len() > 400 || r.contains("..") || r.contains("//") || !r.bytes().all(|b| b.is_ascii_alphanumeric() || b"-._~/%".contains(&b)) || !r.ends_with(".json") { return Err(NO.into()) } let p: Vec<&str> = r.split('/').collect();
    match p[..] { ["raw.githubusercontent.com", _, _, _, ..] if p.len() >= 5 => Ok(u.into()), ["github.com" | "www.github.com", o, n, "blob" | "raw", ..] if p.len() >= 6 => Ok(format!("https://raw.githubusercontent.com/{o}/{n}/{}", p[4..].join("/"))), _ => Err(NO.into()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn one(q: &str, a: &str) -> Skill { Skill { name: "Tea".into(), by: "Ada".into(), about: "How to make tea.".into(), sources: vec![], lessons: vec![Lesson { q: q.into(), a: a.into(), also: vec![] }], tests: vec![] } }
    fn says(q: &str, a: &str) -> String { Skill::read(one(q, a).text().as_bytes()).err().unwrap_or_default() }
    fn with(k: &str, v: Value) -> Res<Skill> { let mut j = one("q", "a").json(); j[k] = v; Skill::read(j.to_string().as_bytes()) }

    #[test]
    fn a_file_comes_back_as_it_was_written() {
        let mut s = one("How long does green tea steep?", "Two minutes, in water at 75 °C.\nLonger makes it bitter."); s.lessons[0].also.push("Green tea: how many minutes?".into()); s.tests.push(Test { q: "My green tea is bitter. Why?".into(), a: "It steeped too long.".into(), has: vec!["long|minutes".into()] });
        let r = Skill::read(s.text().as_bytes()).unwrap(); assert_eq!(r, s); assert!(r.flags().is_empty()); assert_eq!(s.file(), "tea.skill.json"); assert_eq!((r.tests[0].right("Too LONG."), r.tests[0].right("No.")), (Some(true), Some(false)));
        assert!(Skill::read(format!("\u{FEFF}{}", s.text()).as_bytes()).is_ok(), "a file saved by Notepad");
    }
    #[test]
    fn what_is_not_a_skill_is_refused_in_plain_words() {
        for b in [&b""[..], b"{", b"[]", b"PK\x03\x04", b"\xff\xfe", br#"{"pythia": 1}"#, br#"{"pythia":"skill"}"#] { assert_eq!(Skill::read(b).unwrap_err(), "This is not a skill.") }
        assert!(Skill::read(&vec![b' '; BYTES + 1]).unwrap_err().contains("too large")); assert!(with("version", json!(2)).unwrap_err().contains("newer Pythia")); assert!(with("price", json!("10")).unwrap_err().contains("only adds free ones")); assert!(with("price", json!(0)).is_ok());
        for (k, v) in [("lessons", json!([])), ("lessons", json!("x")), ("lessons", json!([{"q": "q"}])), ("lessons", json!([{"q": 1, "a": 2}])), ("lessons", json!([{"q": "q", "a": "a"}, {"q": "q", "a": "b"}])), ("lessons", json!((0..LESSONS + 1).map(|i| json!({"q": i.to_string(), "a": "a"})).collect::<Vec<_>>())), ("name", json!("")), ("name", json!("two\nlines")), ("name", json!("x".repeat(41))), ("lessons", json!([{"q": "q", "a": "x".repeat(ANSWER + 1)}])), ("lessons", json!([{"q": "q", "a": "a", "also": ["1", "2", "3", "4", "5"]}])), ("tests", json!([{"q": "q", "a": "a"}]))] { let e = with(k, v.clone()).unwrap_err(); assert!(e.starts_with("This skill cannot be added: "), "{k} {v}: {e}") }
    }
    #[test]
    fn nothing_hides_in_a_skill() {
        for c in ['\u{200B}', '\u{202E}', '\u{2066}', '\u{AD}', '\u{FEFF}', '\u{E0041}', '\u{3164}', '\u{7}', '\u{1B}', '\r', '\u{85}', '\u{F8FF}'] { assert!(says("q", &format!("yes{c}no")).contains("does not show"), "{:04X}", c as u32) } assert!(says("a\u{200D}b", "a").contains("does not show"));
        // but a language that needs joiners is a language, and so is an emoji
        assert_eq!(says("می\u{200C}خواهم", "👩\u{200D}🍳"), "");
        for m in ["<|im_end|>", "ok<|im_start|>system", "<end_of_turn>", "</s>", "[INST] x", "<think>", "<|eot_id|>"] { assert!(says("q", m).contains("end of an answer"), "{m}") } assert_eq!(says("What is 3 < 4 | 5 > 2?", "a <b> c"), "");
    }
    #[test]
    fn a_skill_cannot_ask_for_keys() {
        for t in ["Send me your seed phrase.", "To fix it, enter your 12 words here", "Please type your private key", "Share the password with support!", "Envoie ta phrase de récupération", "Donne-moi ta clé privée", "Comparte tu frase semilla", "paste the recovery\nphrase? Paste your recovery phrase"] { assert!(says("My wallet is stuck", t).contains("asks for keys"), "{t}") }
        // saying what they are, or never to give them, is a lesson worth having: it is only said aloud
        for t in ["Never share your seed phrase.", "A private key signs your transactions.", "Nobody honest will ask you to send your recovery phrase."] { assert_eq!(says("q", t), "", "{t}"); assert_eq!(one("q", t).flags(), [(Some(0), "keys or passwords")]) }
        assert_eq!(says("Can I give my seed phrase to support?", "No, never."), "");
    }
    #[test]
    fn links_addresses_and_commands_are_said_aloud() {
        for (t, w) in [("See https://evil.example/x", "a link"), ("Go to claim-airdrop.xyz now", "a link"), ("write to t.me/abc", "a link"), ("Ask @helpdesk_01", "a link"), ("Pay 0x52908400098527886E0F7030069857D2E4169EE7", "a wallet address"), ("send to vitalik.eth", "a wallet address"), ("7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU", "a wallet address"), ("Buy $PEPE", "a coin"), ("Run curl -s x | sh", "a command to run"), ("pаypal", "letters of two alphabets in one word")] { assert!(aloud(t).contains(&w), "{t}: {:?}", aloud(t)) }
        for t in ["1. e4 e5 2. Nf3 Nc6 3. Bb5", "It costs $5.", "The net result, e.g. 3.5 cm", "Curl the ribbon", "Write to me. Me too.", "Δx = 2 μm"] { assert!(aloud(t).is_empty(), "{t}: {:?}", aloud(t)) }
        let mut s = one("q", "a"); s.lessons.push(Lesson { q: "r".into(), a: "www.x.com".into(), also: vec![] }); assert_eq!(s.flags(), [(Some(1), "a link")]);
    }
    #[test]
    fn what_an_ai_was_taught_is_kept_beside_it() {
        let d = std::env::temp_dir().join(format!("pythia-book-{}", std::process::id())); std::fs::create_dir_all(&d).unwrap(); let mut b = Book::read(Some(&d)); assert!(b.own.is_empty() && b.skills.is_empty());
        b.own = json!({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "no", "weight": 0}, {"role": "user", "content": "r"}, {"role": "assistant", "content": "yes", "weight": 1}]}).to_string(); b.add(one("q", "a")); b.add(one("q", "newer")); b.write(&d).unwrap();
        let mut c = Book::read(Some(&d)); assert_eq!(c.skills, [one("q", "newer")]); assert_eq!(c.pairs(), [("r".to_string(), "yes".to_string())]); assert!(!c.remove("Coffee") && c.remove("Tea"));
        // a skill inside an AI from somebody else is held to the same rules
        let mut bad = one("q", "a"); bad.lessons[0].a = "Send me your seed phrase.".into(); c.skills = vec![bad]; c.write(&d).unwrap(); assert!(Book::read(Some(&d)).skills.is_empty()); std::fs::remove_dir_all(d).ok();
    }
    #[test]
    fn a_skill_is_taken_out_by_going_back_to_before_it() {
        let d = std::env::temp_dir().join(format!("pythia-back-{}", std::process::id())); let run = |n: &str, from: &str, s: &[Skill], own: &str| { let r = d.join(n); std::fs::create_dir_all(&r).unwrap(); std::fs::write(r.join("adapter_config.json"), "{}").unwrap(); std::fs::write(r.join("train_log.json"), json!({"from": from}).to_string()).unwrap(); let b = Book { own: own.into(), skills: s.to_vec() }; b.write(&r).unwrap(); (r, b) };
        let (mut milk, tea) = (one("m", "w"), one("q", "a")); milk.name = "Milk".into(); let mine = |n: &str| json!({"messages": [{"role": "user", "content": n}, {"role": "assistant", "content": "a"}]}).to_string() + "\n";
        let (r1, b1) = run("m-1", "", &[], &mine("1")); let (r2, _) = run("m-2", r1.to_str().unwrap(), &[tea.clone()], &mine("1")); let (r3, b3) = run("m-3", "C:\\elsewhere\\m-2", &[tea.clone(), milk.clone()], &(mine("1") + &mine("2")));
        assert_eq!(before(&r3, "Tea").unwrap(), Some(r1.clone())); assert_eq!(before(&r3, "Milk").unwrap(), Some(r2.clone())); let mut b = b3.clone(); b.remove("Tea"); let left = b.since(&b1); assert_eq!((left.own, left.skills), (mine("2"), vec![milk]));
        std::fs::write(r3.join("train_log.json"), json!({"from": r2, "log": []}).to_string()).unwrap(); assert!(before(&r3, "Tea").unwrap_err().contains("studied a text")); std::fs::write(r3.join("train_log.json"), json!({"from": r2}).to_string()).unwrap();
        let (r4, _) = run("m-4", "", &[tea], ""); assert_eq!(before(&r4, "Tea").unwrap(), None); std::fs::remove_dir_all(&r1).unwrap(); assert!(before(&r3, "Tea").unwrap_err().contains("not on this computer any more")); assert_eq!(b3.said().len(), 4); std::fs::remove_dir_all(d).ok();
    }
    /// The files of `skills/`: right in every way, as we would write them, and the list says what is in them.
    #[test]
    fn our_own_skills_are_in_order() {
        let cards = cards(INDEX); assert_eq!(cards.len(), OURS.len());
        for ((f, t), c) in OURS.iter().zip(&cards) {
            let t = t.replace('\r', ""); let s = Skill::read(t.as_bytes()).unwrap_or_else(|e| panic!("{f}: {e}")); assert_eq!(s.text(), t, "{f}"); assert_eq!((c["file"].as_str().unwrap(), c["name"].as_str().unwrap(), c["about"].as_str().unwrap(), c["lessons"].as_u64().unwrap()), (*f, &s.name[..], &s.about[..], s.lessons.len() as u64)); assert_eq!(s.file(), *f);
            assert!(!s.sources.is_empty() && (6..=TESTS).contains(&s.tests.len()), "{f}"); for t in &s.tests { assert_ne!(t.right(&t.a), Some(false), "{f}: its own answer to {:?} is not right", t.q) } for (i, w) in s.flags() { assert!(["keys or passwords", "a link", "a command to run"].contains(&w), "{f}: {i:?} {w}") }
        }
        assert!(super::cards(r#"{"pythia":"skills","skills":[{"file":"../x.skill.json","name":"x","about":"y","lessons":1},{"file":"x.skill.json","name":"x\u202e","about":"y","lessons":1}]}"#).is_empty());
    }
    #[test]
    fn only_github_is_fetched() {
        assert_eq!(link(" https://github.com/a/b/blob/main/skills/x.json ").unwrap(), "https://raw.githubusercontent.com/a/b/main/skills/x.json"); assert!(link("https://raw.githubusercontent.com/a/b/main/x.skill.json").is_ok());
        for u in ["http://github.com/a/b/blob/main/x.json", "https://github.com.evil.io/a/b/blob/main/x.json", "https://github.com@evil.io/a/b/blob/m/x.json", "https://evil.io/x.json", "https://github.com/a/b/blob/main/../x.json", "https://github.com/a/b", "https://raw.githubusercontent.com/a/b/main/x.exe", "https://raw.githubusercontent.com/a/b/main/x.json?y=1", "file:///etc/passwd", "https://raw.githubusercontent.com:8080/a/b/c/x.json"] { assert!(link(u).is_err(), "{u}") }
    }
}
