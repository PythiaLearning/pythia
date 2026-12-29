//! What the model is given of the documents, and where its answer comes from. A small model on a small computer reads a
//! few hundred words in ten seconds: it gets the whole document when there is room, and the right passages when there is not.
use crate::{find::{dull, fold, spans, stem, Library}, Unit};
use std::collections::{HashMap, HashSet};

/// What to do with a question.
#[derive(Clone, Debug, Default, PartialEq)] pub struct Given { /** the passages to put before the question, in the order of the document: those the conversation does not hold yet */ pub new: Vec<usize>, /** the model has all of it */ pub all: bool, /** asked for the whole and given a part: how much of it, from 0 to 1 */ pub part: Option<f32> }

/// "Sum it up", "de quoi ça parle", "worum geht es": the question is about all of it, and no passage answers it.
pub fn about_all(q: &str) -> bool {
    let w = fold(q); let t = w.join(" "); let n = w.len(); let has = |v: &[&str]| v.iter().any(|x| if x.contains(' ') { format!(" {t} ").contains(&format!(" {x} ")) } else { w.iter().any(|w| w == x) }); let starts = |v: &[&str]| w.iter().any(|w| v.iter().any(|x| w.starts_with(x)));
    n <= 24 && (starts(&["summar", "resum", "synthes", "zusammenfass", "riassu", "sintesi", "sintetiz"]) && !starts(&["resumpt"]) || has(&["tldr", "tl dr", "overview", "sum it up", "sum up", "sum this up", "sum them up", "main points", "key points", "main ideas", "key ideas", "takeaways", "in short", "in a nutshell", "points cles", "points principaux", "grandes lignes", "idees principales", "de quoi parle", "de quoi ca parle", "de quoi s agit", "de quoi traite", "puntos principales", "puntos clave", "de que trata", "de que habla", "de que va", "worum geht", "wovon handelt", "uberblick", "wichtigsten punkte", "fass zusammen", "di cosa parla", "punti principali", "do que trata", "pontos principais"]))
        || n <= 14 && has(&["about"]) && has(&["what is this", "what is it", "what s this", "what s it", "what is the document", "what is this document", "what is the file", "what is this file", "what is the text", "what is this text", "what is the book", "what is this book", "what is the report", "what is this report", "what are they", "what does it talk", "what does this talk", "tell me"]) && !has(&["about the", "about a", "about my"])
        || n <= 14 && ["", " in it", " here", " in this", " in this document", " dans ce document", " en este documento", " in diesem dokument"].iter().any(|e| t.strip_suffix(e).map_or(false, |t| ["pay attention to", "watch out for", "look out for", "be careful about", "be careful with", "need to know", "should i know", "keep in mind", "faire attention", "dois je savoir", "faut il savoir", "faut savoir", "retenir", "prestar atencion", "tener en cuenta", "debo saber", "achten", "beachten", "muss ich wissen", "fare attenzione", "devo sapere", "prestar atencao", "devo saber"].iter().any(|x| t.ends_with(x))))
        || n <= 7 && has(&["what is this", "what is it", "what does it say", "what does this say", "c est quoi", "que dit ce", "que dice este", "was steht drin"]) && w.iter().filter(|w| !dull(w)).count() <= 1
}

/// "List the important dates and amounts": the passages to give are those with the most numbers, whatever their words.
pub fn about_numbers(q: &str) -> bool {
    const N: &str = " date dates deadline deadlines amount amounts figure figures number numbers price prices cost costs sum sums montant montants somme sommes chiffre chiffres prix echeance echeances delai delais fecha fechas importe importes cifra cifras precio precios plazo plazos datum daten termin termine betrag betrage zahl zahlen frist fristen preise data scadenze importi cifre prezzi datas prazos valores "; const L: &str = " list lists important key main all every find show there which most liste lister principaux principales importantes importants cles toutes tous lista todas todos wichtig wichtigen wichtigsten alle nenne elenca tutte principali ";
    let w: Vec<String> = fold(q).into_iter().filter(|w| !dull(w)).collect(); let has = |l: &str, w: &str| l.contains(&format!(" {w} ")); w.iter().any(|x| has(N, x)) && w.iter().all(|x| has(N, x) || has(L, x)) && w.len() < 9
}
/// How much of a passage is what was asked for: "£1,340" and "1 April 2025" count, "two months" less, the number of a house hardly.
fn figures(t: &str, q: &str) -> f32 {
    const MONTH: &str = " january february march april may june july august september october november december janvier fevrier mars avril mai juin juillet aout septembre octobre novembre decembre enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre januar februar marz juni juli oktober dezember gennaio febbraio aprile maggio giugno luglio settembre ottobre dicembre janeiro fevereiro marco maio junho julho setembro outubro novembro dezembro jan feb mar apr jun jul aug sep sept oct nov dec ";
    const LONG: &str = " day days week weeks month months year years jour jours semaine semaines mois an ans annee annees dia dias semana semanas mes meses ano anos tag tage tagen woche wochen monat monate monaten jahr jahre jahren giorno giorni settimana settimane mese mesi anno anni "; const COIN: &str = " eur euro euros usd dollar dollars gbp pound pounds chf franc francs franken peso pesos reais "; const SIGN: [char; 6] = ['$', '€', '£', '¥', '₹', '₩'];
    const WHEN: &str = " date dates deadline deadlines echeance echeances delai delais fecha fechas plazo plazos datum daten termin termine frist fristen data datas scadenze prazos "; const MUCH: &str = " amount amounts price prices cost costs sum sums montant montants somme sommes prix importe importes precio precios betrag betrage preise importi prezzi valores ";
    let is = |l: &str, w: Option<&(usize, usize, String)>| w.map_or(false, |w| l.contains(&format!(" {} ", w.2))); let digit = |w: Option<&(usize, usize, String)>| w.map_or(false, |w| w.2.starts_with(|c: char| c.is_ascii_digit())); let asked = spans(q); let (when, much) = (asked.iter().any(|w| is(WHEN, Some(w))), asked.iter().any(|w| is(MUCH, Some(w)))); let (when, much) = (if when || !much { 1.0 } else { 0.2 }, if much || !when { 1.0 } else { 0.2 });
    let w = spans(t); let mut seen: HashSet<(&str, &str)> = HashSet::new(); let mut sum = 0.0;
    for (i, (a, b, x)) in w.iter().enumerate() {
        let (me, old, next) = (w.get(i), if i > 0 { w.get(i - 1) } else { None }, w.get(i + 1)); let n = digit(me); let cut = |k: &(usize, usize, String)| t[k.1..].chars().next().filter(|c| matches!(c, '/' | '-'));
        let s = if n && (t[..*a].trim_end().ends_with(SIGN) || t[*b..].trim_start().starts_with(SIGN) || is(COIN, old) || is(COIN, next)) { 3.0 * much } else if is(MONTH, me) && (digit(old) || digit(next)) || n && (x.matches('.').count() == 2 || cut(&w[i]).is_some() && digit(next) && next.map(cut) == Some(cut(&w[i])) && digit(w.get(i + 2))) { 3.0 * when }
            else if (n || !number_words(x).is_empty()) && (is(LONG, next) || is(LONG, w.get(i + 2))) { 0.7 * when } else if n && (t[*b..].trim_start().starts_with('%') || x.rsplit_once('.').map_or(false, |d| d.1.len() == 2)) { 1.5 * much } else if n { 0.1 } else { 0.0 };
        if s > 0.0 && seen.insert((&t[*a..*b], next.map_or("", |k| &k.2[..]))) { sum += s }
    }
    sum / (w.len() as f32 + 40.0)
}
/// The first sentences of a passage, about forty words.
pub(crate) fn lead(t: &str) -> &str {
    let (mut words, mut gap) = (0, true); for (i, c) in t.char_indices() { if c.is_whitespace() { gap = true; if words >= 25 && t[..i].ends_with(['.', '!', '?', ':', ';']) || words >= 50 || words >= 12 && c == '\n' && t[i + 1..].contains('\n') && t[..i].len() > 200 { return &t[..i] } } else if gap { gap = false; words += 1 } } t
}

impl Library {
    /// The name of a place: "page 3", "slide 2", "sheet Budget", or the title it is under.
    pub fn place(&self, i: usize) -> String {
        let p = &self.all[i]; let two = |w: &str| if p.last > p.page { format!("{w}s {} to {}", p.page, p.last) } else { format!("{w} {}", p.page) };
        match self.units[p.doc] { Unit::Page => two("page"), Unit::Slide => two("slide"), Unit::Sheet => format!("sheet {}", p.head), Unit::None => p.head.rsplit(", ").next().unwrap_or("").to_string() }
    }
    /// Passages as the model reads them, each under the name of its file, its page and its title. `leads`: only how each begins.
    pub fn lay(&self, ids: &[usize], leads: bool) -> String {
        let mut o = String::new(); let mut last: Option<usize> = None;
        for &i in ids {
            let p = &self.all[i]; let q = last.map(|l| &self.all[l]); let next = last.map_or(false, |l| l + 1 == i);
            if q.map_or(true, |q| q.doc != p.doc) { if !o.is_empty() { o.push('\n') } o += &format!("{}\n", self.names[p.doc]) }
            let same = q.map_or(false, |q| next && q.doc == p.doc && q.last == p.page && q.head == p.head); if !same || !p.on {
                let page = if q.map_or(false, |q| next && q.doc == p.doc && q.last == p.page) { String::new() } else { match self.units[p.doc] { Unit::Page | Unit::Slide => self.place(i), _ => String::new() } }; let head = if q.map_or(false, |q| next && q.doc == p.doc && q.head == p.head) { "" } else { &p.head[..] };
                let l = [&page[..], head].iter().filter(|x| !x.is_empty()).copied().collect::<Vec<_>>().join(", "); if !l.is_empty() { o += &format!("\n[{l}]\n") } else if !next { o += "\n[...]\n" } else { o.push('\n') }
            } if leads && lead(&p.text).len() < p.text.len() { o += lead(&p.text); o += " ..." } else { o += &p.text } o.push('\n'); last = Some(i)
        }
        o.trim().into()
    }
    /// What to give for `question`. `have`: the passages the conversation still holds. `room`: how much may be read now, in
    /// the units of `size`.
    pub fn give(&self, question: &str, before: &str, have: &HashSet<usize>, room: usize, size: &dyn Fn(&str) -> usize) -> Given {
        let n = self.all.len(); let cost: Vec<usize> = (0..n).map(|i| size(&self.all[i].text) + size(&self.all[i].head) + 12).collect(); let left: Vec<usize> = (0..n).filter(|i| !have.contains(i)).collect();
        if left.iter().map(|i| cost[*i]).sum::<usize>() <= room { return Given { new: left, all: true, part: None } } let mut free = room; let mut new: Vec<usize> = vec![];
        if about_all(question) {
            // the beginning of a passage in each stretch of it, evenly, and the one that says the most there: more of them than whole ones
            let cost: Vec<usize> = (0..n).map(|i| size(lead(&self.all[i].text)) + size(&self.all[i].head) + 12).collect(); let mean = cost.iter().sum::<usize>() / n; let k = (room / mean.max(1)).clamp(1, n); let heavy = self.weights();
            for z in 0..k { let (a, b) = (z * n / k, ((z + 1) * n / k).max(z * n / k + 1)); let pick = if z == 0 { 0 } else { (a..b).rev().max_by(|x, y| heavy[*x].total_cmp(&heavy[*y])).unwrap() }; if cost[pick] <= free { free -= cost[pick]; new.push(pick) } }
            let read = new.iter().map(|i| lead(&self.all[*i].text).len()).sum::<usize>() as f32 / self.all.iter().map(|p| p.text.len()).sum::<usize>().max(1) as f32; return Given { new, all: false, part: Some(read.min(1.0)) }
        }
        let best = if about_numbers(question) { let mut v: Vec<(usize, f32)> = self.all.iter().enumerate().map(|(i, p)| (i, figures(&p.text, question))).filter(|x| x.1 > 0.0).collect(); v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))); v } else { self.best(question, before) }; let top = best.first().map_or(0.0, |b| b.1);
        for (i, s) in best { if have.contains(&i) || s < top * 0.12 { continue } if cost[i] > free { if new.is_empty() { new.push(i) } if about_numbers(question) { continue } break } free -= cost[i]; new.push(i) }
        // nothing in common with the question: the beginning is the best guess
        if new.is_empty() && have.is_empty() { for i in 0..n { if cost[i] > free { break } free -= cost[i]; new.push(i) } if new.is_empty() { new.push(0) } } new.sort_unstable(); Given { new, all: false, part: None }
    }
    /// How much each passage says of what the whole document talks about.
    fn weights(&self) -> Vec<f32> {
        let mut df: HashMap<String, f32> = HashMap::new(); let ws: Vec<HashSet<String>> = self.all.iter().map(|p| fold(&p.text).iter().filter(|w| !dull(w) && w.len() > 2).map(|w| stem(w).to_string()).collect()).collect(); for w in ws.iter().flatten() { *df.entry(w.clone()).or_default() += 1.0 } let n = self.all.len() as f32;
        ws.iter().map(|w| w.iter().map(|w| { let d = df[w]; if d < 2.0 { 0.0 } else { (n / d).ln().max(0.0) * d.sqrt() } }).sum::<f32>() / (w.len() as f32 + 20.0)).map(|x| (x * 1000.0).round()).collect() // the sums come in any order: rounded, they are the same every time
    }
    /// The words of an answer, and of its question, in each of the passages of `from`: how much they weigh, and where they are.
    fn weigh(&self, answer: &str, question: &str, from: &[usize]) -> Vec<(f32, usize, Vec<(usize, usize)>)> {
        let q: HashSet<String> = fold(question).iter().map(|w| stem(w).to_string()).collect(); let n = from.len() as f32; let mut a: HashMap<String, f32> = HashMap::new(); let plain = |w: &str| !dull(w) && (w.len() > 2 || w.starts_with(|c: char| c.is_ascii_digit()) || !w.is_ascii());
        for w in fold(answer) { if plain(&w) { let s = stem(&w).to_string(); let by = if w.starts_with(|c: char| c.is_ascii_digit()) { 2.0 } else if q.contains(&s) { 0.35 } else { 1.0 }; a.insert(s, by); } for x in number_words(&w) { a.entry(stem(x).into()).or_insert(1.0); } } for w in &q { if plain(w) { a.entry(w.clone()).or_insert(0.15); } }
        let at: Vec<Vec<(usize, usize, String)>> = from.iter().map(|i| spans(&self.all[*i].text).into_iter().map(|(s, e, w)| (s, e, stem(&w).to_string())).filter(|x| a.contains_key(&x.2)).collect()).collect(); let mut df: HashMap<&str, f32> = HashMap::new(); for v in &at { for w in v.iter().map(|x| &x.2[..]).collect::<HashSet<_>>() { *df.entry(w).or_default() += 1.0 } }
        from.iter().zip(&at).map(|(i, v)| { let ws: HashSet<&str> = v.iter().map(|x| &x.2[..]).collect(); let s = (ws.iter().map(|w| a[*w] * (1.0 + n / df[w]).ln()).sum::<f32>() * 1000.0).round(); (s, *i, v.iter().filter(|x| a[&x.2] >= 0.3 && (x.2.starts_with(|c: char| c.is_ascii_digit()) || !self.common(&x.2))).map(|x| (x.0, x.1)).collect()) }).collect()
    }
    /// A word that is everywhere in the document, like "tenant" in a lease: marking it would show nothing.
    fn common(&self, stem: &str) -> bool { self.all.len() > 5 && self.seen(stem) * 5 > self.all.len() * 2 }
    /// Which of the passages in `from` an answer rests on, the best first.
    pub fn rests_on(&self, answer: &str, question: &str, from: &[usize]) -> Vec<(usize, Vec<(usize, usize)>)> {
        let mut o = self.weigh(answer, question, from); o.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))); let top = o.first().map_or(0.0, |x| x.0); o.into_iter().take_while(|x| x.0 > 0.0 && x.0 >= top * 0.55).take(3).map(|x| (x.1, x.2)).collect()
    }
    /// The words to mark in each passage: from byte to byte.
    pub fn marks(&self, answer: &str, question: &str, from: &[usize]) -> Vec<(usize, Vec<(usize, usize)>)> {
        // "ten working days after the end": one mark, not five with holes between them
        self.weigh(answer, question, from).into_iter().map(|(_, i, v)| { let t = &self.all[i].text; let mut o: Vec<(usize, usize)> = vec![]; for (a, b) in v { match o.last_mut() { Some(l) if { let gap = &t[l.1..a]; gap.len() < 16 && !gap.contains(['.', '\n', ';', ':', '|', '?', '!']) && spans(gap).iter().all(|w| dull(&w.2)) } => l.1 = b, _ => o.push((a, b)) } } (i, o) }).collect()
    }
    /// The numbers of an answer that are neither in what the model read nor in the question: it made them up, or worked them out.
    pub fn made_up(&self, answer: &str, question: &str, from: &[usize]) -> Vec<String> {
        let mut have: HashSet<String> = HashSet::new(); let mut add = |t: &str| for w in fold(t) { for x in number_words(&w) { have.insert((*x).into()); } if let Some((a, b)) = w.split_once('.') { have.insert(a.into()); have.insert(b.into()); } have.insert(w); }; add(question); for i in from { add(&self.all[*i].text); add(&self.all[*i].head); add(&self.place(*i)); add(&self.names[self.all[*i].doc]) }
        let mut o: Vec<String> = vec![]; for l in answer.lines() { let list = l.trim_start().split(' ').next().map_or(0, |w| if w.trim_end_matches(['.', ')', '*']).bytes().all(|c| c.is_ascii_digit() || c == b'*') && w.ends_with(['.', ')', '*']) { l.len() - l.trim_start().len() + w.len() } else { 0 });
            for (s, e, w) in spans(l) { if s < list || !w.bytes().next().map_or(false, |c| c.is_ascii_digit()) { continue } let d: String = w.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect(); if have.contains(&w) || have.contains(&d) || have.contains(d.trim_end_matches('0').trim_end_matches('.')) || have.iter().any(|h| h.starts_with(&d) && h[d.len()..].starts_with(|c: char| c.is_alphabetic())) || number_words(&w).iter().any(|x| have.contains(*x)) || d.len() == 1 && l[..s].to_lowercase().trim_end().ends_with("page") { continue } let t = l[s..e].to_string(); if !o.contains(&t) { o.push(t) } } } o
    }
}
/// "two" and "2" are the same thing said twice.
fn number_words(w: &str) -> &'static [&'static str] {
    const N: [&[&str]; 22] = [&["1", "one", "un", "une", "uno", "ein", "eine", "einen", "einem", "first", "premier"], &["2", "two", "deux", "dos", "zwei", "second"], &["3", "three", "trois", "tres", "drei", "third"], &["4", "four", "quatre", "cuatro", "vier"], &["5", "five", "cinq", "cinco", "funf"], &["6", "six", "seis", "sechs"], &["7", "seven", "sept", "siete", "sieben"], &["8", "eight", "huit", "ocho", "acht"], &["9", "nine", "neuf", "nueve", "neun"], &["10", "ten", "dix", "diez", "zehn"], &["11", "eleven", "onze", "once", "elf"], &["12", "twelve", "douze", "doce", "zwolf"], &["14", "fourteen", "quatorze", "catorce", "vierzehn"], &["15", "fifteen", "quinze", "quince"], &["20", "twenty", "vingt", "veinte", "zwanzig"], &["30", "thirty", "trente", "treinta", "dreissig"], &["40", "forty", "quarante", "cuarenta"], &["50", "fifty", "cinquante", "cincuenta"], &["60", "sixty", "soixante", "sesenta"], &["90", "ninety", "noventa", "neunzig"], &["100", "hundred", "cent", "cien", "hundert"], &["1000", "thousand", "mille", "mil", "tausend"]];
    N.iter().find(|n| n.contains(&w)).copied().unwrap_or(&[])
}
