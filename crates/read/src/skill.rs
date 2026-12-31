//! Skills are read, not learned: the lessons that match a question are put before it, and the weights are not touched. A question
//! that no lesson matches reaches the model exactly as it would without any skill, so a skill takes nothing away.
use crate::find::{dull, fold, spans, stem, tongue, ASK};
use pythia_core::skill::{self, Book, Lesson, Skill};
use serde_json::{json, Value};
use std::{collections::{HashMap, HashSet}, path::{Path, PathBuf}, sync::{Arc, Mutex}};

/// Verbs and small words that say little of what is asked, beside those of `ASK`.
const VAGUE: &str = " work works working worked simply simple short sentence please help understand know does something somebody anybody everybody nobody one two different difference between stand stands word words also really just right today better want wants let lets able around there show sure ok example idea point purpose name called see try teach made make explain ";
/// Among those, what one does with a thing: "how do I make a sandwich" is not "what is a sandwich attack".
const ACTS: &str = " make makes made put take give keep bring fix ";
fn vague(w: &str) -> bool { let w = format!(" {w} "); ASK.contains(&w) || VAGUE.contains(&w) }

/// How well a lesson must match to be given, how well when the question names what the skill is about, and how well to be the answer itself.
/// Chosen on the questions of `tests/data/skills.json`, and counted on those under `last`, which were written afterwards.
const ENOUGH: f32 = 0.5; const NAMED: f32 = 0.4; const SURE: f32 = 0.6;
/// Words that say a question is about another Pythia than the program: the oracle of Delphi, the generator of particle physics.
const OTHER: &str = " delphi greece greek oracle apollo ancient temple myth mythology priestess physics particle particles collision collisions cern monte carlo ";

/// A lesson that was found for a question.
#[derive(Clone, Copy, Debug, PartialEq)] pub struct Found { pub skill: usize, pub lesson: usize, pub score: f32 }
/// How a question and a lesson go together: how much of the question the lesson speaks of, how much of one of its wordings the
/// question holds, and how close it is to what all the wordings have in common.
#[derive(Clone, Copy, Debug, Default)] pub struct Fit { pub cover: f32, pub worded: f32, pub heart: f32, /** what is left of it for what speaks against it */ pub but: f32, /** the question names what the whole skill is about */ pub named: bool, /** the lesson is all that is asked */ pub all: bool, /** something is asked that the lesson does not say: its history, the best one, a translation */ pub further: bool }
impl Fit { pub fn score(&self) -> f32 { (0.25 * self.cover + 0.3 * self.worded + 0.45 * self.heart) * self.but } }

/// The small words every sentence has. "Document" and "file" are among them where a document is read, and mean something here.
fn small(w: &str) -> bool { dull(w) && !["document", "documents", "file", "files", "text", "pdf", "page", "pages"].contains(&w) }
/// What asks for more than the lesson, however common the word: "the best DEX" is not "what is a DEX".
const MORE: &str = " best better worst good bad first last new old example examples number numbers cost costs price long many amount total name names reason reasons type types kind kinds write wrote written explain find buy make made create created build invent invented history risk risks advantage advantages disadvantage disadvantages pros cons choose compare translate summarize rewrite draft list code ";
/// A word that counts: its stem, how it is written without capitals, whether it has several, and whether it is a name in the middle of a sentence.
struct Word { stem: String, word: String, capital: bool, name: bool }
/// The words that count in a text, each once.
fn words(t: &str) -> Vec<Word> { let mut o: Vec<Word> = vec![]; for (a, b, w) in spans(t) { let s = stem(&w); if !small(&w) && !o.iter().any(|x| x.stem == s) { let up = t[a..b].chars().filter(|c| c.is_uppercase()).count(); let start = t[..a].trim_end().is_empty() || t[..a].trim_end().ends_with(['.', '!', '?', ':']); o.push(Word { stem: s.into(), capital: up > 1, name: up > 0 && !start, word: w }) } } o }
struct One { asked: Vec<Vec<Word>>, /** the wordings with their small words too: "what can I export" is not "how do I export" */ plain: Vec<Vec<String>>, said: HashSet<String>, heart: HashMap<String, f32>, long: f32, /** how many of its wordings name what the skill is about */ named: f32 }
/// One skill, its words counted once. Each is counted on its own: what is found in one does not depend on the others.
struct Index { all: Vec<One>, seen: HashMap<String, f32>, /** words in the questions of nearly half of the lessons: "Pythia" in the handbook of Pythia */ about: HashSet<String>, stems: HashSet<String> }
impl Index {
    fn new(lessons: &[Lesson]) -> Index {
        let n = lessons.len(); let mut all: Vec<One> = lessons.iter().map(|l| One { asked: std::iter::once(&l.q).chain(&l.also).map(|t| words(t)).collect(), plain: std::iter::once(&l.q).chain(&l.also).map(|t| fold(t)).collect(), said: words(&l.a).into_iter().map(|w| w.stem).collect(), heart: HashMap::new(), long: 0.0, named: 0.0 }).collect();
        let (mut seen, mut asked, mut form): (HashMap<String, f32>, HashMap<String, usize>, HashMap<String, String>) = Default::default();
        for l in &all { let q: HashSet<&String> = l.asked.iter().flatten().map(|w| &w.word).collect(); for w in q { *asked.entry(w.clone()).or_default() += 1 } let q: HashSet<&String> = l.asked.iter().flatten().map(|w| &w.stem).chain(&l.said).collect(); for w in q { *seen.entry(w.clone()).or_default() += 1.0 } for w in l.asked.iter().flatten() { form.insert(w.word.clone(), w.stem.clone()); } }
        let about: HashSet<String> = asked.into_iter().filter(|(w, k)| n >= 5 && k * 5 >= n * 2 && !vague(w)).map(|x| x.0).collect(); let stems = about.iter().filter_map(|w| form.get(w).cloned()).collect(); let mut x = Index { all: vec![], seen, about, stems };
        for l in &mut all {
            for t in &l.asked { for w in t { *l.heart.entry(w.stem.clone()).or_default() += x.weight(w, n) / l.asked.len() as f32 } l.named += t.iter().any(|w| x.about.contains(&w.word)) as u8 as f32 / l.asked.len() as f32 } l.long = l.heart.values().map(|v| v * v).sum::<f32>().sqrt().max(1e-6)
        } x.all = all; x
    }
    /// From 0 to 1: the rarer in the skill, the more a word says, and one that is nowhere in it says most.
    fn weight(&self, w: &Word, n: usize) -> f32 { let (n, k) = (n as f32, self.seen.get(&w.stem).copied().unwrap_or(0.0)); (1.0 + (n - k + 0.5) / (k + 0.5)).ln() / (1.0 + (n + 0.5) / 0.5).ln() * if vague(&w.word) { 0.25 } else { 1.0 } }
    fn fits(&self, q: &[Word], all: &[String], yes_no: bool) -> Vec<Fit> {
        let n = self.all.len(); let w: Vec<f32> = q.iter().map(|x| self.weight(x, n)).collect(); let named = q.iter().any(|x| self.about.contains(&x.word)); let extra = if named { 1.5 } else { 0.0 }; let sum = (w.iter().sum::<f32>() + extra).max(1e-6); let long = w.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        let plain = |x: &Word| if vague(&x.word) { 0.3 } else { 1.0 };
        self.all.iter().map(|l| {
            let has = |x: &Word| l.heart.contains_key(&x.stem); let cover = (extra + q.iter().zip(&w).map(|(x, w)| w * if has(x) { 1.0 } else if l.said.contains(&x.stem) { 0.8 } else { 0.0 }).sum::<f32>()) / sum;
            let worded = l.asked.iter().map(|t| {
                // a wording that only names the subject, "What is Pythia?", is held by any question about it
                let bare = t.iter().all(|x| vague(&x.word) || self.stems.contains(&x.stem)); let rest = q.iter().filter(|x| !vague(&x.word)).count().max(1) as f32;
                t.iter().filter(|x| q.iter().any(|y| y.stem == x.stem && (y.word == x.word || !self.stems.contains(&x.stem)))).map(plain).sum::<f32>() / t.iter().map(plain).sum::<f32>().max(1e-6) * if bare { t.iter().filter(|x| !vague(&x.word)).count() as f32 / rest } else { 1.0 }
            }).fold(0.0, |a, b| f32::max(a, b.min(1.0)));
            // one word in common says little when the question has another that the lesson never uses: "a bridge loan" is no bridge, and nobody
            // makes a sandwich attack for lunch. Letters that stand for words, like DAO, mean one thing
            let known = |x: &Word| has(x) || l.said.contains(&x.stem); let real: Vec<&Word> = q.iter().filter(|x| !vague(&x.word)).collect(); let mut same = real.iter().filter(|x| known(x));
            let two = match (same.next(), same.next()) { (Some(x), None) => !x.capital && q.iter().any(|x| !known(x) && (!vague(&x.word) || ACTS.contains(&format!(" {} ", x.word)))), _ => false };
            // a word the lesson never uses asks for more than it says. A question that wants yes or no is different: the lesson is a better answer
            // than the "yes" a small model gives to everything, as long as it is about nothing else, "is Uniswap a DEX"
            let more: Vec<&Word> = q.iter().filter(|x| !known(x) && !self.about.contains(&x.word) && (!vague(&x.word) || MORE.contains(&format!(" {} ", x.word)))).collect(); let whole = more.is_empty() || yes_no && more.len() <= 2 && !more.iter().any(|x| x.name);
            let but = if two && !named { 0.65 } else { 1.0 } * if named { 1.0 } else { 1.0 - 0.5 * l.named };
            // "Who are you?" is made of small words only: it is found when it is asked as it is written
            if q.is_empty() && l.plain.iter().any(|t| t == all) { return Fit { cover: 1.0, worded: 1.0, heart: 1.0, but: 1.0, named, all: true, further: false } }
            if l.asked.iter().any(|t| t.len() == q.len() && !t.is_empty() && t.iter().all(|x| q.iter().any(|y| y.word == x.word))) { let but = if l.plain.iter().any(|t| t == all) { 1.0 } else { 0.99 }; return Fit { cover: 1.0, worded: 1.0, heart: 1.0, but, named, all: true, further: false } }
            Fit { cover, worded, heart: q.iter().zip(&w).map(|(x, w)| w * l.heart.get(&x.stem).unwrap_or(&0.0)).sum::<f32>() / long / l.long, but, named, all: whole, further: more.iter().any(|x| x.name || MORE.contains(&format!(" {} ", x.word))) }
        }).collect()
    }
}
/// What a question gets from the skills: the conversation as the model hears it, and the lessons that are in it.
pub struct Laid { pub said: Vec<Value>, pub used: Vec<Found>, /** the lesson is the answer, word for word: a small model asked to repeat it changes it, and says yes to what it forbids */ pub word: Option<String> }
/// The skills of an AI.
pub struct Deck { pub skills: Vec<Skill>, at: Vec<Index>, /** the answers this AI was taught in its chats: they are in its weights, and come before any skill */ own: Option<Index> }
impl Deck {
    pub fn new(skills: Vec<Skill>) -> Deck { Deck::beside(skills, vec![]) }
    /// `taught`: the questions and answers of its own lessons.
    pub fn beside(skills: Vec<Skill>, taught: Vec<(String, String)>) -> Deck { let own = (!taught.is_empty()).then(|| Index::new(&taught.into_iter().map(|(q, a)| Lesson { q, a, also: vec![] }).collect::<Vec<_>>())); Deck { at: skills.iter().map(|s| Index::new(&s.lessons)).collect(), skills, own } }
    /// Those kept in the folder of an AI, read again when the file changes. None when it has none.
    pub fn open(ai: &Path) -> Option<Arc<Deck>> { Deck::only(ai, None) }
    /// The same for a visitor, who gets the skills that were shared and no other.
    pub fn lent(ai: &Path, names: &[String]) -> Option<Arc<Deck>> { if names.is_empty() { None } else { Deck::only(ai, Some(names)) } }
    fn only(ai: &Path, names: Option<&[String]>) -> Option<Arc<Deck>> {
        type Seen = Option<(PathBuf, std::time::SystemTime, u64, Option<Vec<String>>, Arc<Deck>)>; static LAST: Mutex<Seen> = Mutex::new(None); let f = ai.join(Book::FILE);
        // one's own AI always has the handbook of Pythia, so that it answers about Pythia from it and not from memory; a visitor gets what was shared
        let (t, len) = match f.metadata() { Ok(m) => (m.modified().ok()?, m.len()), Err(_) if names.is_none() => (std::time::UNIX_EPOCH, 0), Err(_) => return None };
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner()); if let Some((p, u, n, k, d)) = &*last { if *p == f && *u == t && *n == len && k.as_deref() == names { return Some(d.clone()) } }
        let mut b = if len > 0 { Book::read(ai) } else { Book::default() }; match names { Some(n) => b = b.only(n), None => if let Some(h) = handbook() { if !b.skills.iter().any(|s| s.name == h.name) { b.skills.push(h) } } }
        if b.skills.is_empty() { return None } let d = Arc::new(Deck::beside(b.skills, skill::pairs(&std::fs::read_to_string(ai.join("lessons.jsonl")).unwrap_or_default()))); *last = Some((f, t, len, names.map(<[String]>::to_vec), d.clone())); Some(d)
    }
    fn lesson(&self, f: &Found) -> &Lesson { &self.skills[f.skill].lessons[f.lesson] }
    /// Every lesson beside a question, the best first.
    pub fn look(&self, q: &str) -> Vec<(Found, Fit)> {
        let (yes_no, all) = (wants_yes_or_no(q), fold(q)); let q = words(q); let mut o: Vec<(Found, Fit)> = self.at.iter().enumerate().flat_map(|(k, x)| x.fits(&q, &all, yes_no).into_iter().enumerate().map(move |(i, f)| (Found { skill: k, lesson: i, score: f.score() }, f))).collect(); o.sort_by(|a, b| b.0.score.total_cmp(&a.0.score)); o
    }
    /// The lessons that match a question, one, or up to three when they are close, and how the first one fits. None is the usual case.
    pub fn find(&self, q: &str) -> Option<(Vec<Found>, Fit)> {
        let l = self.look(q); let (top, fit) = *l.first()?; if top.score < if fit.named { NAMED } else { ENOUGH } { return None }
        if self.own.as_ref().is_some_and(|x| x.fits(&words(q), &fold(q), wants_yes_or_no(q)).iter().any(|f| f.score() >= top.score)) { return None }
        Some((l.iter().take(3).map(|x| x.0).filter(|f| f.skill == top.skill && f.score >= top.score * if fit.named { 0.5 } else { 0.7 }).collect(), Fit { all: fit.all && (top.score >= SURE || wants_yes_or_no(q) && top.score >= ENOUGH), ..fit }))
    }
    /// A question can ask for several things, "what is a DEX, and how is porosity measured?": each one is looked for on its own, in all
    /// the skills, and the lessons are put together. True when every part is exactly what a lesson says.
    pub fn each(&self, q: &str) -> Option<(Vec<Found>, bool)> {
        let p = parts(q); if !(2..=5).contains(&p.len()) { return None } let one = self.find(q).map(|x| x.1); if one.is_some_and(|f| f.heart > 0.999) { return None } let mut used: Vec<Found> = vec![]; let (mut n, mut whole) = (0, true);
        for t in &p { match self.find(t) { Some((l, f)) if !used.contains(&l[0]) => { n += 1; whole &= f.all && !f.further; for x in l.iter().take(if f.all { 1 } else { 2 }) { if !used.contains(x) { used.push(*x) } } } Some(_) => {} None => whole = false } }
        (n > 1 && (whole || !one.is_some_and(|f| f.all))).then(|| { used.truncate(5); (used, whole) })
    }
    /// What the last question of a conversation needs: the lesson itself when that is what is asked, or the lessons that match it when it is
    /// asked in other words or goes further. None when the model should hear the conversation as it is, which is nearly always. What went with
    /// an earlier question is not said again: its answer is in the conversation. `own`: the answer has to be in the words of the model, because
    /// it was told how to answer, or was asked for another answer.
    pub fn lay(&self, msgs: &[Value], own: bool) -> Option<Laid> { self.lay_for(msgs, own, false) }
    /// The same for a model of under a billion weights, `small`: told that the notes do not answer a question about Pythia, Qwen2.5 0.5B made
    /// up a founder and a year all the same. It gets the sentence itself.
    pub fn lay_for(&self, msgs: &[Value], own: bool, small: bool) -> Option<Laid> {
        let (last, old) = msgs.split_last()?; if last["role"] != "user" { return None } let q = last["content"].as_str()?; let many = self.each(q); let (used, all, further) = match many { Some((u, whole)) => (u, whole, false), None => match self.find(q) { Some((u, f)) => (u, f.all, f.further), None => return self.unknown(old, q, small) } }; let split = used.len() > 1 && self.each(q).is_some();
        let l = self.lesson(&used[0]); let same = match (tongue(q), tongue(&l.a)) { (Some(a), Some(b)) => a == b, _ => true }; let notes = |f: &dyn Fn(&Lesson) -> String| used.iter().map(|x| f(self.lesson(x))).collect::<String>();
        let text = if further { format!("You know this:\n{}\n{q}", notes(&|l| format!("- {} {}\n", l.q, l.a))) } else { format!("Notes from {}:\n\n{}Answer the question below with what the notes say{}.\n\n{q}", names(&self.skill_names(&used)), notes(&|l| format!("{}\n{}\n\n", l.q, l.a)), if split { ", every part of it" } else { "" }) };
        let mut said = old.to_vec(); said.push(json!({"role": "user", "content": text})); Some(Laid { said, word: (all && same && !own).then(|| if split { used.iter().map(|x| &self.lesson(x).a[..]).collect::<Vec<_>>().join("\n\n") } else { l.a.clone() }), used })
    }
    /// A question that names what a skill is about, "Pythia", and that no lesson answers: the model is not left to guess. It gets the lessons
    /// nearest to it, and is told to say that they do not say, rather than make something up. "Who was the Pythia of Delphi" is not about the program.
    fn unknown(&self, old: &[Value], q: &str, small: bool) -> Option<Laid> {
        let w = words(q); if w.iter().any(|x| OTHER.contains(&format!(" {} ", x.word))) { return None }
        // an answer this AI was taught in its chats is in its weights: it is not "unknown", the model says it (a user taught one, and got "I don't know")
        if self.own.as_ref().is_some_and(|x| x.fits(&w, &fold(q), wants_yes_or_no(q)).iter().any(|f| f.score() >= ENOUGH)) { return None }
        let k = self.at.iter().position(|x| w.iter().any(|y| x.about.contains(&y.word)))?; let n = self.skills[k].name.clone();
        let used: Vec<Found> = self.look(q).into_iter().filter(|x| x.0.skill == k).take(4).map(|x| x.0).collect(); if used.is_empty() { return None }
        let notes: String = used.iter().map(|f| { let l = self.lesson(f); format!("{}\n{}\n\n", l.q, l.a) }).collect();
        let text = format!("Notes from {n}:\n\n{notes}These notes are all that is known here. If they answer the question below, answer with what they say. If they do not, say in one sentence that {n} does not say, and do not guess.\n\n{q}");
        let word = small.then(|| format!("I don't know: {n} does not say, and I will not guess."));
        let mut said = old.to_vec(); said.push(json!({"role": "user", "content": text})); Some(Laid { said, used, word })
    }
    fn skill_names(&self, f: &[Found]) -> Vec<String> { let mut o: Vec<String> = vec![]; for x in f { let n = &self.skills[x.skill].name; if !o.contains(n) { o.push(n.clone()) } } o }
    /// The lesson an answer rests on, and the others when there are several, for a line under it: nothing when the model did not use what it was given.
    pub fn source(&self, given: &[Found], question: &str, answer: &str) -> Value {
        let Some(top) = given.first() else { return Value::Null }; let row = |f: &Found| { let l = self.lesson(f); json!({"name": self.skills[f.skill].name, "lesson": {"n": f.lesson, "q": l.q, "a": l.a}}) }; let all = |v: &[&Found]| { let mut o = row(v[0]); if v.len() > 1 { o["also"] = v[1..].iter().map(|f| row(f)).collect() } o }; if self.lesson(top).a == answer { return row(top) } let many = self.each(question).is_some(); if many && given.iter().all(|f| answer.contains(&self.lesson(f).a[..])) { return all(&given.iter().collect::<Vec<_>>()) }
        let stems = |t: &str| words(t).into_iter().filter(|w| !vague(&w.word)).map(|w| w.stem).collect::<HashSet<_>>(); let (q, a) = (stems(question), stems(answer));
        let used = |f: &Found| { let l = stems(&self.lesson(f).a); let new: Vec<&String> = l.iter().filter(|w| !q.contains(*w)).collect(); new.iter().filter(|w| a.contains(**w)).count() as f32 / new.len().max(1) as f32 };
        let mut v: Vec<(f32, &Found)> = given.iter().map(|f| (used(f), f)).filter(|x| x.0 >= 0.25).collect(); v.sort_by(|a, b| b.0.total_cmp(&a.0)); if v.is_empty() { Value::Null } else { all(&v.iter().take(if many { 5 } else { 1 }).map(|x| x.1).collect::<Vec<_>>()) }
    }
    /// "From the skill On-chain words", in the terminal with the question of the lesson.
    pub fn line(source: &Value) -> String { let l: Vec<&Value> = std::iter::once(source).chain(source["also"].as_array().into_iter().flatten()).collect(); let mut n: Vec<String> = vec![]; for s in &l { let x = s["name"].as_str().unwrap_or("").to_string(); if !n.contains(&x) { n.push(x) } } format!("From the skill{} {}: {}", if n.len() > 1 { "s" } else { "" }, names(&n), l.iter().filter_map(|s| s["lesson"]["q"].as_str()).collect::<Vec<_>>().join(" ")) }
}
/// The handbook of Pythia, as it ships in the program.
fn handbook() -> Option<Skill> { skill::OURS.iter().find(|o| o.0.starts_with("pythia-handbook")).and_then(|o| Skill::read(o.1.replace('\r', "").as_bytes()).ok()) }
fn names(n: &[String]) -> String { match n { [] => String::new(), [a] => a.clone(), [a @ .., b] => format!("{} and {b}", a.join(", ")) } }
/// The things a question asks for, when there are several. "And" also stands inside one: whoever calls looks at the whole first.
fn parts(q: &str) -> Vec<String> {
    let mut t = format!(" {q} "); for j in [", and ", " and also ", " as well as ", " and then ", " along with ", " versus ", " vs. ", " vs ", " and ", " then ", ", "] { t = t.replace(j, "\n") } t.split(['.', '?', '!', ';', '\n']).map(str::trim).filter(|p| words(p).iter().any(|w| !vague(&w.word))).map(String::from).collect()
}
/// "Can I give my seed phrase to support?", in one of its sentences.
fn wants_yes_or_no(q: &str) -> bool { q.split(['.', '!', '?', ':', '\n']).filter_map(|s| fold(s).into_iter().next()).any(|w| ["can", "could", "do", "does", "did", "should", "will", "would", "is", "are", "was", "were", "must", "may", "has", "have"].contains(&&w[..])) }
