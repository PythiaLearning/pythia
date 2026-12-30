//! Finds the passages that answer a question, by their words alone: no other model, nothing to download, a few
//! milliseconds for a long book. Words count more the rarer they are in the document (BM25), with their endings
//! taken off, their accents too, and small pieces of words beside them for typing mistakes and long German words.
use crate::{Doc, Unit};
use std::collections::{HashMap, HashSet};
use unicode_normalization::UnicodeNormalization;

/// A few paragraphs that go together, with the title they stand under and the pages they are on (0: it has none).
#[derive(Clone, Debug)] pub struct Passage { pub doc: usize, pub page: usize, pub last: usize, pub head: String, pub text: String, /** it goes on from the one before, in the middle of a paragraph or a table */ pub on: bool }

/// Words in a passage: enough to answer from, and few enough to give several.
const SOME: usize = 110;
const FULL: usize = 170;

// ---------- cutting ----------
fn count(t: &str) -> usize { let w = t.split_whitespace().count(); let wide = t.chars().filter(|c| cjk(*c)).count(); w + wide / 2 }
/// Chinese, Japanese and Thai do not put spaces between words.
fn cjk(c: char) -> bool { matches!(c, '\u{0e00}'..='\u{0eff}' | '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '\u{f900}'..='\u{faff}') }
/// Pieces of a long paragraph, cut between sentences, or between lines, or where it must be.
fn sentences(t: &str) -> Vec<&str> {
    let mut o = vec![]; let mut s = 0; let b: Vec<(usize, char)> = t.char_indices().collect(); let mut words = 0;
    for i in 0..b.len() { let (p, c) = b[i]; let next = b.get(i + 1).map_or(' ', |x| x.1); words += (c.is_whitespace() && !next.is_whitespace()) as usize; let e = p + c.len_utf8();
        let end = matches!(c, '。' | '！' | '？') || matches!(c, '.' | '!' | '?' | '…') && next.is_whitespace() && b.get(i + 2).map_or(true, |x| !x.1.is_lowercase()) && !t[s..p].ends_with(|c: char| c.is_uppercase()) || c == '\n' || words >= FULL && c.is_whitespace() || e - s > 3000; if end && e > s { o.push(&t[s..e]); s = e; words = 0 } }
    if s < t.len() { o.push(&t[s..]) } o
}
struct Cutter { out: Vec<Passage>, cur: Option<Passage>, n: usize, doc: usize, heads: Vec<(u8, String)>, /** a title with nothing under it yet */ due: bool }
impl Cutter {
    fn close(&mut self) { self.out.extend(self.cur.take()); self.n = 0 }
    fn put(&mut self, t: &str, at: usize, on: bool) {
        let w = count(t); if self.n > 0 && (self.n + w > FULL || self.n >= SOME) { self.close() }
        match &mut self.cur {
            Some(c) => { if let (true, Some(h)) = (self.due, self.heads.last()) { c.text.push_str("\n\n"); c.text += &h.1 } c.text.push('\n'); c.text += t.trim_end(); c.last = at }
            None => self.cur = Some(Passage { doc: self.doc, page: at, last: at, head: self.heads.iter().map(|h| h.1.as_str()).collect::<Vec<_>>().join(", "), text: t.trim_end().into(), on }),
        }
        self.due = false; self.n += w
    }
    fn title(&mut self, h: u8, t: &str, at: usize) {
        if self.due && self.heads.last().map_or(false, |l| l.0 >= h) { let l = self.heads.pop().unwrap(); self.due = false; self.put(&l.1, at, false) } if self.n >= SOME / 3 { self.close() }
        while self.heads.last().map_or(false, |l| l.0 >= h) { self.heads.pop(); } if self.heads.len() > 2 { self.heads.remove(1); } self.heads.push((h, t.into())); self.due = true
    }
}
/// A document as passages, in its order.
pub fn passages(d: &Doc, doc: usize) -> Vec<Passage> {
    let mut c = Cutter { out: vec![], cur: None, n: 0, doc, heads: vec![], due: false }; let mut at = 0;
    for (i, p) in d.pages.iter().enumerate() {
        if d.unit != Unit::None { at = i + 1 } if d.unit == Unit::Sheet { c.close(); c.heads = vec![(1, p.name.clone())]; c.due = false } else if d.unit == Unit::Slide && c.n > SOME / 2 { c.close() }
        for b in &p.blocks {
            if b.head > 0 { c.title(b.head, &b.text, at) } else if count(&b.text) <= FULL { c.put(&b.text, at, false) }
            // a table keeps the names of its columns, a paragraph is cut between two sentences
            else if b.table { let mut ls = b.text.lines(); let first = ls.next().unwrap_or(""); let mut t = first.to_string(); let mut w = count(first); for l in ls { let k = count(l); if w + k > FULL { c.put(&t, at, false); c.close(); t = first.into(); w = count(first) } t.push('\n'); t += l; w += k } c.put(&t, at, false); c.close() }
            else { let (mut t, mut w, mut on) = (String::new(), 0, false); for s in sentences(&b.text) { let k = count(s); if w > 0 && w + k > FULL - 20 { c.put(&t, at, on); c.close(); on = true; t.clear(); w = 0 } t += s; w += k } if !t.trim().is_empty() { c.put(&t, at, on) } }
        }
    }
    if c.due { let l = c.heads.pop().unwrap(); c.due = false; c.put(&l.1, at, false) } c.close(); c.out.retain(|p| !p.text.trim().is_empty()); c.out
}

// ---------- words ----------
/// The words of a text in one form: no capitals, no accents, numbers without the signs that group them.
pub fn fold(t: &str) -> Vec<String> { spans(t).into_iter().map(|s| s.2).collect() }
/// The same with where each one stands in the text.
pub fn spans(t: &str) -> Vec<(usize, usize, String)> {
    let mut o: Vec<(usize, usize, String)> = vec![]; let cs: Vec<(usize, char)> = t.char_indices().collect(); let at = |i: usize| cs.get(i).map_or(t.len(), |c| c.0); let mut i = 0;
    while i < cs.len() {
        let c = cs[i].1; if !c.is_alphanumeric() { i += 1; continue } let s = i;
        if cjk(c) { while i < cs.len() && cjk(cs[i].1) { i += 1 } if i - s == 1 { o.push((at(s), at(i), c.into())) } for k in s..i.saturating_sub(1) { o.push((at(k), at(k + 2), t[at(k)..at(k + 2)].into())) } continue }
        if c.is_ascii_digit() { // 1,340 and 1 340 and 1.340,50
            let mut w = String::new(); while i < cs.len() { let c = cs[i].1; let d = |k: usize| cs.get(i + k).map_or(false, |x| x.1.is_ascii_digit()); if c.is_ascii_digit() { w.push(c) } else if matches!(c, ',' | '.' | ' ' | '\'' | '\u{a0}' | '\u{202f}') && d(1) && d(2) && d(3) && !d(4) && i - s <= 11 && w.len() - w.rfind('.').map_or(0, |p| p + 1) <= 3 + 3 * (w.len() > 3) as usize * 3 && !(c == ' ' && w.len() > 3 && i - s == w.len()) { } else if matches!(c, ',' | '.') && d(1) { w.push('.') } else if c.is_alphanumeric() && !cjk(c) { w.extend(c.to_lowercase()) } else { break } i += 1 }
            o.push((at(s), at(i), w)); continue
        }
        while i < cs.len() && (cs[i].1.is_alphanumeric() && !cjk(cs[i].1) || matches!(cs[i].1 as u32, 0x300..=0x36f)) { i += 1 } o.push((at(s), at(i), bare(&t[at(s)..at(i)])))
    }
    o
}
fn bare(w: &str) -> String { if w.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit()) { return w.into() } let mut o = String::new(); for c in w.nfd() { match c { '\u{300}'..='\u{36f}' => {} 'ß' => o += "ss", 'œ' | 'Œ' => o += "oe", 'æ' | 'Æ' => o += "ae", 'ø' | 'Ø' => o.push('o'), 'ł' | 'Ł' => o.push('l'), c => o.extend(c.to_lowercase()) } } o }

/// The word without its ending, in the languages of western Europe at once. Being wrong now and then costs little: a word
/// found as it was written always counts more.
pub fn stem(w: &str) -> &str { ending(plain_form(w)) }
/// "I lost my keys" is answered under "losing keys": the English verbs, and a few names, that change inside.
fn plain_form(w: &str) -> &str {
    const ODD: &str = "lose lost,leave left,pay paid,keep kept,sell sold,buy bought,send sent,hold held,give gave given,take took taken,find found,begin began begun,write wrote written,speak spoke spoken,break broke broken,choose chose chosen,flee fled,lead led,meet met,build built,win won,fight fought,teach taught,catch caught,think thought,bring brought,seek sought,grow grew grown,know knew known,draw drew drawn,fall fell fallen,rise rose risen,drive drove driven,eat ate eaten,see saw seen,sing sang sung,spend spent,lend lent,feel felt,hear heard,run ran,sit sat,stand stood,understand understood,strike struck stricken,shoot shot,wear wore worn,tear tore torn,swear swore sworn,steal stole stolen,freeze froze frozen,forget forgot forgotten,hide hid hidden,ride rode ridden,sleep slept,sweep swept,throw threw thrown,fly flew flown,blow blew blown,swim swam swum,sink sank sunk,drink drank drunk,shrink shrank shrunk,lay laid,feed fed,breed bred,bind bound,grind ground,deal dealt,leap leapt,learn learnt,burn burnt,become became,come came,go went gone,tell told,man men,woman women,child children,foot feet,tooth teeth,mouse mice";
    static M: std::sync::OnceLock<HashMap<&str, &str>> = std::sync::OnceLock::new(); M.get_or_init(|| ODD.split(',').flat_map(|l| { let mut i = l.split(' '); let b = i.next().unwrap(); i.map(move |x| (x, b)) }).collect()).get(w).copied().unwrap_or(w)
}
fn ending(w: &str) -> &str {
    const LONG: [&str; 46] = ["issements", "issement", "ization", "isation", "ations", "ation", "itions", "ition", "ements", "ement", "ments", "ment", "ungen", "ables", "able", "ibles", "ible", "keiten", "keit", "heiten", "heit", "aciones", "acion", "iciones", "icion", "amente", "mente", "idades", "idad", "iendo", "ando", "ance", "ence", "ness", "eurs", "euse", "elles", "elle", "ques", "que", "ives", "ive", "ions", "ung", "ion", "ing"];
    const SHORT: [&str; 37] = ["ees", "ers", "ier", "ent", "ant", "eur", "els", "aux", "ados", "ado", "ada", "ido", "ida", "est", "ed", "er", "es", "ez", "en", "em", "ly", "al", "el", "if", "ic", "ar", "ir", "as", "os", "ee", "s", "x", "e", "a", "o", "i", "y"];
    if !w.is_ascii() || w.len() < 4 || w.as_bytes()[0].is_ascii_digit() { return w } let mut r = w; if w.len() > 4 && w.ends_with('s') && !w.ends_with("ss") { r = &w[..w.len() - 1] } for (l, n) in [(&LONG[..], 3), (&SHORT[..], 3)] { if let Some(x) = l.iter().find_map(|s| r.strip_suffix(s).filter(|x| x.len() >= n + (l.len() == SHORT.len() && s.len() > 2) as usize)) { r = x; if x.len() > 4 && l.len() == SHORT.len() { if let Some(y) = ["e", "s", "i"].iter().find_map(|s| x.strip_suffix(s)) { r = y } } } }
    let b = r.as_bytes(); if b.len() > 3 && b[b.len() - 1] == b[b.len() - 2] && !matches!(b[b.len() - 1], b's' | b'e' | b'o') { r = &r[..r.len() - 1] } r
}
/// The words every sentence has, which say nothing of what is asked, and tell the language it is asked in.
const DULL: [(&str, &str); 7] = [
    ("", "document documents file files text pdf page pages"),
    ("English", "a about after all also am an and any are as at be been before but by can could did do does for from had has have he her him his how i if in into is it its just like many me more most much my no not of on or our out over per please she should so some such t s tell than that the their them then there these they this those to under up us was we were what when where which who whom whose why will with would you your say says said mean means give explain"),
    ("French", "au aux avec ce ces cet cette ceci cela c d dans de des du elle elles en est et etait eu fait faire faut il ils j je l la le les leur leurs lui m ma mais me mes mon n ne nos notre nous on ont ou par pas peut peux plus pour puis qu quand que quel quelle quelles quels qui quoi sa sans se ses si son sont sous sur ta te tes toi ton tu un une vos votre vous y a ai as combien comment pourquoi dois dit selon fichier texte"),
    ("Spanish", "al algo como con cual cuales cuando cuanto cuanta cuantos cuantas de del desde donde el ella ellos en entre era es esa ese eso esta estan este esto fue ha han hay la las lo los mas mi muy no nos o para pero por porque puede puedo que quien quienes se ser si sin sobre son su sus tiene un una uno y ya"),
    ("German", "aber als am an auch auf aus bei bin bis das dass dem den der des die diese dieser dieses doch du ein eine einem einen einer eines er es fur hat haben ich ihr ihre im in ist kann konnen man mein mit muss nach nicht noch nur oder sein seine sich sie sind so uber um und uns unter von vom vor wann war waren warum was welche welcher welches wenn wer werden wie wieviel wird wo wurde wurden zu zum zur"),
    ("Italian", "che chi ci come cosa cui da dal dalla dei del della delle di dove e gli ha ho il io in la lo ma mi nel nella non per perche piu puo quale quali quando quanto questa questo se si sono su sua suo un una"),
    ("Portuguese", "a as ao aos com como da das de do dos e ele ela em essa esse esta este eu foi isso mais mas meu na nas no nos nao o os ou onde para pela pelo por posso qual quais quando quanto quantos que quem sao se sem ser seu sua um uma"),
];
pub(crate) fn dull(w: &str) -> bool { static D: std::sync::OnceLock<HashSet<&str>> = std::sync::OnceLock::new(); D.get_or_init(|| DULL.iter().flat_map(|l| l.1.split_ascii_whitespace()).collect()).contains(w) }
/// Words that anybody uses to ask, and that a document has no reason to use.
pub(crate) const ASK: &str = " get gets got go goes going come comes back call called calls find know need needs want use used make makes made put take takes lose lost happen happens happened allowed long much way thing things keep bring look like happens cost costs exactly really soon early late later today still ever even first last new old good bad best possible important allowed mentioned about happen total number numbers amount name names person people someone anyone everything something anything question questions answer answers information details type types kind kinds sort sorts term terms besides according example examples approach reason reasons talk talks write written wrote author title avoir aller venir trouver savoir besoin utiliser prendre donner mettre passe passer arrive arrive-t-il droit coute chose choses nom noms personne montant nombre total question reponse sorte sortes genre terme termes exemple raison raisons parle ecrit auteur titre dernier premier nouveau important hacer tener poder venir encontrar saber necesito usar cosa cosas nombre persona numero total pregunta machen bekommen brauche finden wissen nehmen geben name person zahl frage passiert kostet ";
/// The language of a sentence, from its small words. None when they do not say.
pub fn tongue(t: &str) -> Option<&'static str> {
    let w = fold(&t.chars().take(4000).collect::<String>()); let mut n: Vec<(usize, &str)> = DULL[1..].iter().map(|(l, d)| { let d: HashSet<&str> = d.split_ascii_whitespace().collect(); (w.iter().filter(|w| d.contains(&w[..])).count(), *l) }).collect(); n.sort_by_key(|x| std::cmp::Reverse(x.0)); let low = t.to_lowercase();
    if n[0].0 == n[1].0 || n[0].0 * 10 < n[1].0 * 11 { for (l, cs) in [("French", "çœêèùàî"), ("Spanish", "ñ¿¡"), ("German", "ßäöü"), ("Portuguese", "ãõ")] { if low.contains(|c| cs.contains(c)) && n.iter().any(|x| x.1 == l && x.0 >= n[0].0.saturating_sub(1)) { return Some(l) } } } if n[0].0 == 0 || n[0].0 == n[1].0 { None } else { Some(n[0].1) }
}
fn pieces(w: &str) -> impl Iterator<Item = String> + '_ { let c: Vec<char> = if w.chars().count() > 4 { format!("_{w}").chars().collect() } else { vec![] }; (0..c.len().saturating_sub(4)).map(move |i| c[i..i + 5].iter().collect()) }

/// An index, a table of contents, the page of a title: names and numbers of pages, without a sentence.
fn worth(t: &str) -> f32 {
    let l: Vec<&str> = t.lines().map(str::trim).filter(|l| !l.is_empty()).collect(); let digit = |c: char| c.is_ascii_digit(); let turn = |l: &&&str| !l.contains(" | ") && l.ends_with(digit) && l.split(' ').count() > 1 && !l.contains(['£', '$', '€', '%', ':']) || l.matches(", ").count() > 0 && l.split(", ").skip(1).filter(|x| x.starts_with(digit)).count() * 2 >= l.matches(", ").count() && l.ends_with(|c: char| digit(c) || c == 'n');
    if l.len() > 3 && l.iter().filter(turn).count() * 2 > l.len() { 0.35 } else if !t.contains(" | ") && l.len() > 3 && !t.contains(". ") && !t.trim_end().ends_with('.') && t.split_whitespace().count() < l.len() * 6 { 0.7 } else { 1.0 }
}

// ---------- scores ----------
#[derive(Clone, Copy, Debug)] pub struct Taste { pub k: f32, pub b: f32, pub head: f32, pub exact: f32, pub piece: f32, pub near: f32, pub dull: f32, pub before: f32 }
impl Default for Taste { fn default() -> Taste { Taste { k: 1.2, b: 0.4, head: 0.7, exact: 0.4, piece: 0.25, near: 0.5, dull: 0.08, before: 0.35 } } }
/// Everything that was opened, cut and counted.
pub struct Library { pub names: Vec<String>, pub units: Vec<Unit>, pub all: Vec<Passage>, /** for each word: the passages it is in, and how much */ words: HashMap<String, Vec<(u32, f32)>>, long: Vec<f32>, mean: f32, /** less than one for an index or a table of contents: it has all the words and says nothing */ worth: Vec<f32>, order: Vec<Vec<u32>>, ids: HashMap<String, u32>, pub taste: Taste }
impl Library {
    pub fn new(docs: &[Doc]) -> Library { Library::with(docs, Taste::default()) }
    pub fn with(docs: &[Doc], taste: Taste) -> Library {
        let mut l = Library { names: docs.iter().map(|d| d.name.clone()).collect(), units: docs.iter().map(|d| d.unit).collect(), all: vec![], words: HashMap::new(), long: vec![], mean: 1.0, worth: vec![], order: vec![], ids: HashMap::new(), taste }; for (i, d) in docs.iter().enumerate() { l.all.extend(passages(d, i)) }
        for i in 0..l.all.len() {
            let mut n: HashMap<String, f32> = HashMap::new(); let mut long = 0.0; let mut order = vec![]; let p = &l.all[i];
            for (t, w) in [(&p.text, 1.0), (&p.head, taste.head)] { for x in fold(t) { if w == 1.0 { long += 1.0 } let s = stem(&x).to_string(); if w == 1.0 { let k = l.ids.len() as u32; order.push(*l.ids.entry(s.clone()).or_insert(k)) } for g in pieces(&x) { *n.entry(format!("~{g}")).or_default() += w } *n.entry(format!("={x}")).or_default() += w; *n.entry(s).or_default() += w } }
            for (w, c) in n { l.words.entry(w).or_default().push((i as u32, c)) } l.long.push(long); l.order.push(order);
        }
        l.worth = l.all.iter().map(|p| worth(&p.text)).collect(); l.mean = (l.long.iter().sum::<f32>() / l.long.len().max(1) as f32).max(1.0); l
    }
    /// How well each passage answers `question`. The question before it helps a little: "and how much?" is about the same thing.
    pub fn score(&self, question: &str, before: &str) -> Vec<f32> {
        let mut s = vec![0f32; self.all.len()]; let n = self.all.len() as f32; let t = self.taste; let q = fold(question); let mut done: HashSet<String> = HashSet::new();
        let mut add = |w: String, by: f32, s: &mut Vec<f32>| { if by == 0.0 || !done.insert(w.clone()) { return } if let Some(v) = self.words.get(&w) { let idf = (1.0 + (n - v.len() as f32 + 0.5) / (v.len() as f32 + 0.5)).ln(); for (i, c) in v { let i = *i as usize; s[i] += by * idf * c * (t.k + 1.0) / (c + t.k * (1.0 - t.b + t.b * self.long[i] / self.mean)) } } };
        let useful = q.iter().filter(|w| !dull(w)).count(); let b = fold(before); let by2 = if useful == 0 { 1.0 } else if useful < 3 { t.before * 2.0 } else { t.before * 0.5 };
        for (w, by) in q.iter().map(|w| (w, 1.0)).chain(b.iter().map(|w| (w, by2))) { let by = if dull(w) { by * t.dull } else { by }; add(stem(w).into(), by, &mut s); add(format!("={w}"), by * t.exact, &mut s); let g: Vec<String> = pieces(w).collect(); let k = g.len().max(1) as f32; if !dull(w) { for g in g { add(format!("~{g}"), by * t.piece * 2.0 / k.max(2.0), &mut s) } } }
        // words that follow each other in the question and in the passage
        let ids: Vec<Option<u32>> = q.iter().map(|w| if dull(w) { None } else { self.ids.get(stem(w)).copied() }).collect(); let mut pairs: Vec<(u32, u32)> = vec![]; let mut last = None; for i in ids.into_iter().flatten() { if let Some(l) = last { pairs.push((l, i)) } last = Some(i) }
        if t.near > 0.0 && !pairs.is_empty() { for (i, o) in self.order.iter().enumerate() { if s[i] == 0.0 { continue } for (a, b) in &pairs { let hit = o.iter().enumerate().any(|(k, x)| x == a && o[k + 1..o.len().min(k + 5)].contains(b)); if hit { s[i] += t.near } } } }
        for (s, w) in s.iter_mut().zip(&self.worth) { *s *= w } s
    }
    /// The words of a question that are nowhere in the documents, as they were written: nobody has to guess that a lease does
    /// not speak of a swimming pool. Nothing when the question is in another language than the documents.
    pub fn absent(&self, question: &str) -> Vec<String> {
        let ws: Vec<(usize, usize, String)> = spans(question).into_iter().filter(|w| !dull(&w.2) && !ASK.contains(&format!(" {} ", w.2)) && (w.2.len() > 2 || w.2.starts_with(|c: char| c.is_ascii_digit()))).collect(); let told = |w: &str| { if self.words.contains_key(stem(w)) || self.words.contains_key(&format!("={w}")) { return true } let g: Vec<String> = pieces(w).collect(); let hit = g.iter().filter(|g| self.words.contains_key(&format!("~{g}"))).count(); !g.is_empty() && hit * 10 >= g.len() * 6 };
        let no: Vec<&(usize, usize, String)> = ws.iter().filter(|w| !told(&w.2)).collect(); if no.is_empty() { return vec![] } let here: String = self.all.iter().take(6).map(|p| &p.text[..]).collect::<Vec<_>>().join(" "); if let (Some(a), Some(b)) = (tongue(question), tongue(&here)) { if a != b { return vec![] } }
        // words side by side make one: "swimming pool"
        let mut o: Vec<(usize, usize)> = vec![]; for w in no { match o.last_mut() { Some(l) if question[l.1..w.0].chars().all(|c| c == ' ' || c == '-') => l.1 = w.1, _ => o.push((w.0, w.1)) } } o.into_iter().map(|(a, b)| question[a..b].to_string()).collect()
    }
    /// In how many passages a word is.
    pub(crate) fn seen(&self, stem: &str) -> usize { self.words.get(stem).map_or(0, |v| v.len()) }
    /// How much of what is asked is said in one of these passages, from 0 to 1: the rarer a word, the more it counts, and one
    /// that is nowhere in the document counts most.
    pub fn cover(&self, question: &str, among: &[usize]) -> f32 {
        let n = self.all.len() as f32; let mut ws: Vec<String> = fold(question).into_iter().filter(|w| !dull(w)).collect(); ws.sort(); ws.dedup(); if ws.is_empty() { return 1.0 }
        let list = |w: &str| self.words.get(stem(w)).or_else(|| self.words.get(&format!("={w}"))); let idf = |k: f32| (1.0 + (n - k + 0.5) / (k + 0.5)).ln(); let w: Vec<f32> = ws.iter().map(|w| idf(list(w).map_or(0.0, |v| v.len() as f32))).collect();
        among.iter().map(|i| ws.iter().zip(&w).filter(|(q, _)| list(q).map_or(false, |v| v.binary_search_by_key(&(*i as u32), |x| x.0).is_ok())).map(|x| x.1).sum::<f32>()).fold(0.0, f32::max) / w.iter().sum::<f32>().max(0.001)
    }
    /// The passages from the best to the worst, without those that have nothing in common with the question.
    pub fn best(&self, question: &str, before: &str) -> Vec<(usize, f32)> { let s = self.score(question, before); let mut v: Vec<(usize, f32)> = s.into_iter().enumerate().filter(|x| x.1 > 0.0).collect(); v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))); v }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn languages() {
        for (t, l) in [("When can I leave?", "English"), ("Quand puis-je partir ?", "French"), ("Quel est le montant du loyer ?", "French"), ("¿Cuándo puedo irme?", "Spanish"), ("Wann kann ich ausziehen?", "German"), ("Quanto devo pagare per l'affitto e quando?", "Italian"), ("Quando posso sair e quanto tenho de pagar?", "Portuguese"), ("Y a-t-il un balcon ?", "French")] { assert_eq!(tongue(t), Some(l), "{t}") }
        assert_eq!(tongue("BSkyB 2007"), None);
    }
}
