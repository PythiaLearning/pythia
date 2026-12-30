//! Numbers asked of a table. A small model adds up wrong, so it is never asked to: a question like "average depth of the
//! wells in sandstone" becomes a calculation over the columns, it is made here on the cells themselves, and it comes back
//! with a line that says what was calculated and the rows it was made of. A word of the question that fits nothing in the
//! table is said, never skipped: a condition that is left out in silence gives a wrong number that looks right.
use crate::{find::{fold, stem}, Doc, Unit};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

// ---------- cells ----------
#[derive(Clone, Copy, Debug, PartialEq)] pub enum Kind { Number, Date, Text }
#[derive(Clone, Debug)] pub struct Col { pub name: String, pub unit: String, pub kind: Kind, /** the words of its name, without their endings */ words: Vec<String>, /** what an abbreviation stands for */ long: Vec<String>, /** the most digits after the point in it */ pub(crate) fine: usize, /** the digits that most of its cells have */ usual: usize, /** a number that is a name: a year, an identifier */ pub(crate) label: bool }
#[derive(Clone, Debug)] pub struct Table { pub doc: usize, pub page: usize, /** its sheet, or the title it stands under */ pub name: String, /** its file */ pub file: String, pub cols: Vec<Col>, pub rows: Vec<Vec<String>>, nums: Vec<Vec<Option<f64>>>, /** rows that add up the others, left out */ pub sums: usize, /** 1 March or 3 January? nothing says it */ loose: bool, /** its file was too large to be read to the end */ cut: bool, /** the words of its cells, column by column */ said: std::sync::OnceLock<Vec<HashSet<String>>> }

/// A cell with nothing in it, however people write it. -999.25 is how the logs of a well say it.
fn blank(c: &str) -> bool { let c = c.trim(); c.is_empty() || c.chars().all(|c| matches!(c, '-' | '–' | '—' | '.' | '?' | '*')) || ["n/a", "na", "n.a.", "nan", "null", "none", "nil", "nd", "n.d.", "tbd", "#n/a", "#div/0!", "#value!", "#ref!", "-999", "-999.25", "-999.0", "-999.00", "-9999", "-9999.0", "-99999"].contains(&&*c.to_lowercase()) }
/// "$1,340.50", "142.6 m", "(300)", "12%": the number, its unit, the digits after the point. `comma`: 0,5 is a half.
fn number(c: &str, comma: bool) -> Option<(f64, String, usize)> {
    let mut t = c.trim().replace(['\u{a0}', '\u{202f}', '\u{2009}'], " ").replace(['−', '–'], "-"); let mut sign = 1.0; let mut unit = String::new();
    if t.starts_with('(') && t.ends_with(')') { t = t[1..t.len() - 1].trim().into(); sign = -1.0 } for s in ["$", "€", "£", "¥"] { if let Some(r) = t.strip_prefix(s).or_else(|| t.strip_suffix(s)).or_else(|| t.strip_prefix(&format!("-{s}")).map(|r| { sign = -1.0; r })) { unit = s.into(); t = r.trim().into(); break } }
    // "7.51?" was hard to read on a scan
    if let Some(r) = t.strip_suffix('?').filter(|r| r.ends_with(|c: char| c.is_ascii_digit())) { t = r.into() }
    // "e5,260" is estimated, "r5,260" was revised
    if let Some(r) = t.strip_prefix(['e', 'r']) { if r.starts_with(|c: char| c.is_ascii_digit()) && r.bytes().filter(u8::is_ascii_digit).count() > 2 && r.bytes().all(|c| c.is_ascii_digit() || c == b',' || c == b'.') { t = r.into() } }
    let e = t.char_indices().find(|(i, c)| !(c.is_ascii_digit() || matches!(c, '.' | ',' | '\'') || *i == 0 && matches!(c, '+' | '-') || *c == ' ' && t[i + 1..].len() >= 3 && t.as_bytes()[i + 1..].iter().take(3).all(u8::is_ascii_digit) && !t.as_bytes().get(i + 4).is_some_and(u8::is_ascii_digit) || matches!(c, 'e' | 'E') && *i > 0 && t[i + 1..].trim_start_matches(['+', '-']).starts_with(|c: char| c.is_ascii_digit()) || matches!(c, '+' | '-') && t[..*i].ends_with(['e', 'E']))).map_or(t.len(), |x| x.0);
    let (n, u) = (t[..e].trim(), t[e..].trim()); if !n.contains(|c: char| c.is_ascii_digit()) { return None } if !u.is_empty() { if u.chars().count() > 8 || u.contains(' ') || u.starts_with(|c: char| c.is_ascii_digit()) || matches!(u.chars().next(), Some('-' | '/' | ':' | ',' | '.')) || !unit.is_empty() { return None } unit = u.into() }
    let n = n.replace([' ', '\''], ""); let n = if comma { n.replace('.', "").replace(',', ".") } else { let ok = n.split(',').skip(1).all(|g| g.split('.').next().map_or(0, str::len) == 3); if !ok { return None } let n = if n.contains(',') && n.find(',') == Some(4) && n.is_ascii() { &n[1..] } else { &n[..] }; n.replace(',', "") }; // "7204,000" is 204,000 with the mark of its note 7
    let fine = n.split(['e', 'E']).next().and_then(|m| m.split_once('.')).map_or(0, |x| x.1.len()); n.parse::<f64>().ok().filter(|x| x.is_finite()).map(|x| (sign * x, unit, fine))
}
const MONTHS: [&str; 12] = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"];
fn month(w: &str) -> Option<u32> { let w = w.trim_end_matches('.').to_lowercase(); (w.len() >= 3).then(|| MONTHS.iter().position(|m| *m == w || m[..3] == *w || w == "sept" && *m == "september").map(|i| i as u32 + 1)).flatten() }
/// Days since 1970, for comparing.
fn days(y: i64, m: u32, d: u32) -> f64 { let (y2, m2) = if m <= 2 { (y - 1, m + 9) } else { (y, m - 3) }; let (era, yoe) = (y2.div_euclid(400), y2.rem_euclid(400)); (era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + (153 * m2 as i64 + 2) / 5 + d as i64 - 1 - 719468) as f64 }
fn year_of(z: f64) -> i64 { when(z).0 }
fn when(z: f64) -> (i64, u32) { let z = z as i64 + 719468; let era = z.div_euclid(146097); let doe = z.rem_euclid(146097); let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365; let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); let m = (5 * doy + 2) / 153; (yoe + era * 400 + (m >= 10) as i64, if m < 10 { m + 3 } else { m - 9 } as u32) }
/// A date, as days. `day_first`: 3/4 is the third of April.
fn date(c: &str, day_first: bool) -> Option<f64> {
    let t = c.trim().trim_end_matches('Z'); let t = t.split(['T']).next().unwrap_or(t); let p: Vec<&str> = t.split([' ', '/', '-', ',', '.']).filter(|x| !x.is_empty()).collect(); if p.len() < 3 || p.len() > 5 { return None } if p.len() > 3 && !p[3].contains(':') { return None }
    let n = |s: &str| if s.len() <= 4 && s.bytes().all(|c| c.is_ascii_digit()) { s.parse::<u32>().ok() } else { None }; let d1 = |s: &str| n(s.trim_end_matches("st").trim_end_matches("nd").trim_end_matches("rd").trim_end_matches("th"));
    let (y, m, d) = if p[0].len() == 4 { (n(p[0])?, n(p[1]).or_else(|| month(p[1]))?, n(p[2])?) } else if let Some(m) = month(p[1]) { (n(p[2])?, m, d1(p[0])?) } else if let Some(m) = month(p[0]) { (n(p[2])?, m, d1(p[1])?) } else { let (a, b) = (n(p[0])?, n(p[1])?); if day_first { (n(p[2])?, b, a) } else { (n(p[2])?, a, b) } };
    let y = if y < 100 { if y < 50 { 2000 + y } else { 1900 + y } } else { y }; (1..=12).contains(&m).then_some(())?; (1..=31).contains(&d).then_some(())?; (1000..=2200).contains(&y).then(|| days(y as i64, m, d))
}
const UNITS: &str = " m ft feet meters metres km mi cm mm in % pct percent ppm ppb mg/l ug/l g/cc g/cm3 kg/m3 kg g t mg lb md mdarcy darcy api us/ft ohm.m ohmm gapi mv psi mpa kpa bar pa °c °f c f k s ms h hr min l l/s m3 m3/d m3/s bbl bbl/d stb scf mcf usd eur $ € £ deg ° m/s ma ka ga yr years w/m-k pu v/v frac fraction ph us/cm ntu wt% mol% ";
/// "Depth (m)" is a depth, in metres.
fn named(n: &str) -> (String, String) {
    let n = n.split_whitespace().collect::<Vec<_>>().join(" "); for (a, b) in [('(', ')'), ('[', ']')] { if let (Some(i), true) = (n.rfind(a), n.ends_with(b)) { let u = n[i + 1..n.len() - 1].trim(); if i > 0 && u.chars().count() <= 10 && (u.chars().count() <= 3 || UNITS.contains(&format!(" {} ", u.to_lowercase()))) { return (n.clone(), u.into()) } } }
    if let Some((_, u)) = n.rsplit_once([',', '_', ' ']) { if UNITS.contains(&format!(" {} ", u.to_lowercase())) && !["in", "s", "c", "k", "f", "h", "l", "t", "g", "min", "years", "a"].contains(&&*u.to_lowercase()) { return (n.clone(), u.into()) } } (n, String::new())
}
fn plain(w: &str) -> String { stem(w).to_string() }
fn words(t: &str) -> Vec<String> { fold(&split_case(t)).iter().map(|w| plain(noted(w))).collect() }
/// "Reserves4" and "2024e" are "Reserves" with its note 4, and 2024, estimated.
fn noted(w: &str) -> &str { let year = w.len() == 5 && w.is_ascii() && a_year(&w[..4]) && w.ends_with(|c: char| c.is_ascii_lowercase()); if year { return &w[..4] } let b = w.trim_end_matches(|c: char| c.is_ascii_digit() || matches!(c, '¹' | '²' | '³' | '⁴' | '⁵' | '⁶' | '⁷' | '⁸' | '⁹' | '⁰')); if b.len() + 2 >= w.len() && b.chars().count() > 4 && b.chars().all(char::is_alphabetic) || w.ends_with(['¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹', '⁰']) { b } else { w } }
pub(crate) fn a_year(w: &str) -> bool { w.len() == 4 && w.bytes().all(|c| c.is_ascii_digit()) && ["17", "18", "19", "20", "21"].iter().any(|y| w.starts_with(y)) }
/// Names that a well log, a catalogue of earthquakes or a sheet of samples writes short.
const SHORT: &str = "nst:number of stations,lat:latitude,lon:longitude,long:longitude,lng:longitude,elev:elevation,alt:altitude,temp:temperature,qty:quantity,amt:amount,por:porosity,poro:porosity,phi:porosity,phit:total porosity,phie:effective porosity,perm:permeability,gr:gamma ray,rhob:bulk density,nphi:neutron porosity,sw:water saturation,vsh:shale volume,md:measured depth,tvd:true vertical depth,td:total depth,rop:rate of penetration,wob:weight on bit,dtw:depth to water,wl:water level,tds:total dissolved solids,ec:electrical conductivity,cond:conductivity,do:dissolved oxygen,conc:concentration,pop:population,toc:total organic carbon,lith:lithology,litho:lithology,fm:formation,strat:stratigraphy,dob:date of birth,yr:year";
fn short_of(ws: &[String]) -> Vec<String> { let [w] = ws else { return vec![] }; SHORT.split(',').filter_map(|x| x.split_once(':')).find(|x| x.0 == w).map_or(vec![], |x| words(x.1).into_iter().filter(|w| !crate::find::dull(w) && w != "numb").collect()) }
/// "TotalDepth_m" is made of three words.
fn split_case(t: &str) -> String { let c: Vec<char> = t.chars().collect(); let mut o = String::new(); for i in 0..c.len() { if c[i] == '_' { o.push(' '); continue } if i > 0 && c[i].is_uppercase() && c[i - 1].is_lowercase() { o.push(' ') } o.push(c[i]) } o }
/// What a row that adds up the others is called.
fn sums(c: &str) -> bool { let w = fold(c); !w.is_empty() && w.len() <= 4 && w.iter().any(|w| ["total", "totals", "subtotal", "sum", "average", "avg", "mean", "median", "minimum", "maximum", "min", "max", "overall"].contains(&&w[..])) && w.iter().all(|w| " total totals subtotal sub sum grand average avg mean median minimum maximum min max overall all of the count world rounded ".contains(&format!(" {w} "))) }

pub(crate) fn a_month(w: &str) -> Option<u32> { month(w) }
pub(crate) fn a_date(c: &str) -> Option<f64> { date(c, false) }
impl Col {
    pub(crate) fn words(&self) -> &[String] { &self.words }
    pub(crate) fn long(&self) -> &[String] { &self.long }
    /// Its name without its unit.
    pub fn bare(&self) -> String { if self.unit.is_empty() { return self.name.clone() } self.name.trim_end_matches([')', ']']).strip_suffix(&self.unit[..]).map_or(self.name.clone(), |t| t.trim_end_matches(['(', '[', '_', ',', ' ']).to_string()) }
}
impl Table {
    pub fn read(doc: usize, page: usize, name: &str, text: &str) -> Option<Table> {
        let raw: Vec<Vec<String>> = text.lines().map(|l| l.split('|').map(|c| c.split_whitespace().collect::<Vec<_>>().join(" ")).collect()).collect(); if raw.len() < 3 { return None }
        let full = |r: &Vec<String>| r.iter().filter(|c| !blank(c)).count(); let mut n: Vec<usize> = raw.iter().map(full).collect(); n.sort_unstable(); let mode = n[n.len() * 3 / 4]; if mode < 2 { return None }
        // the row that names the columns: words, about as many as there are columns, over rows that are not all words
        let wordy = |c: &String| !blank(c) && number(c, false).is_none() && date(c, false).is_none(); let h = (0..raw.len().min(12) - 1).find(|&h| { let r = &raw[h]; let k = full(r); k >= 2 && k * 10 >= mode * 7 && r.iter().filter(|c| wordy(c) || a_year(noted(c))).count() == k && (r.iter().filter(|c| wordy(c)).count() * 2 >= k || k > 2 && r.iter().filter(|c| a_year(noted(c))).count() + 1 >= k && !r.first().is_some_and(|c| a_year(noted(c)))) })?;
        let names: Vec<String> = raw[h].clone(); let wide = names.len().max(raw[h + 1..].iter().map(Vec::len).max().unwrap_or(0)).min(200); let mut from = h + 1; let mut under: Vec<String> = vec![];
        // the units, on a row of their own
        if let Some(r) = raw.get(h + 1) { let k = full(r); if k > 0 && raw.len() > h + 3 && r.iter().filter(|c| !blank(c)).all(|c| UNITS.contains(&format!(" {} ", c.trim_matches(['(', ')', '[', ']']).to_lowercase()))) { under = r.iter().map(|c| if blank(c) { String::new() } else { c.trim_matches(['(', ')', '[', ']']).into() }).collect(); from = h + 2 } }
        let mut rows: Vec<Vec<String>> = raw[from..].iter().filter(|r| full(r) > 0 && **r != names).map(|r| { let mut r = r.clone(); r.resize(wide, String::new()); r }).collect(); let was = rows.len(); rows.retain(|r| !r.iter().find(|c| !blank(c)).is_some_and(|c| sums(c))); let left = was - rows.len(); if rows.is_empty() { return None }
        let mut cols = vec![]; let mut nums: Vec<Vec<Option<f64>>> = vec![vec![None; wide]; rows.len()]; let mut loose = false;
        for c in 0..wide {
            let cells: Vec<&str> = rows.iter().map(|r| &r[c][..]).filter(|c| !blank(c)).collect(); let (title, mut unit) = named(names.get(c).map_or("", |s| s)); let title = if title.is_empty() { format!("column {}", c + 1) } else { title }; if unit.is_empty() { unit = under.get(c).cloned().unwrap_or_default() }
            let comma = cells.iter().any(|c| c.split_once(',').is_some_and(|(a, b)| a.trim_start_matches('-').bytes().all(|c| c.is_ascii_digit()) && !a.is_empty() && { let d = b.bytes().take_while(|c| c.is_ascii_digit()).count(); d > 0 && d != 3 && !b[d..].contains(',') })) && !cells.iter().any(|c| c.contains('.') && c.rfind('.') > c.rfind(','));
            let got: Vec<(f64, String, usize)> = cells.iter().filter_map(|c| number(c, comma)).collect(); let us: HashSet<&str> = got.iter().map(|g| &g.1[..]).filter(|u| !u.is_empty()).collect(); let mut kind = Kind::Text;
            if !cells.is_empty() && got.len() * 10 >= cells.len() * 8 && us.len() < 2 { kind = Kind::Number; if let Some(u) = us.iter().next() { if unit.is_empty() { unit = u.to_string() } } for (r, row) in rows.iter().enumerate() { if !blank(&row[c]) { nums[r][c] = number(&row[c], comma).map(|x| x.0) } } }
            else if !cells.is_empty() { let part = |i: usize| cells.iter().filter_map(|c| c.split(['/', '.', '-']).nth(i)?.parse::<u32>().ok()).max().unwrap_or(0); let written = cells.iter().all(|c| c.split(['/', '.', '-', ' ']).next().map_or(0, str::len) == 4 || c.contains(char::is_alphabetic)); let day_first = !written && part(0) > 12; let ds = cells.iter().filter(|c| date(c, day_first).is_some()).count(); if ds * 10 >= cells.len() * 8 { kind = Kind::Date; loose |= !written && part(0) <= 12 && part(1) <= 12; for (r, row) in rows.iter().enumerate() { nums[r][c] = date(&row[c], day_first) } } }
            let bare = if unit.is_empty() { title.clone() } else { title.trim_end_matches([')', ']']).strip_suffix(&unit[..]).map_or(title.clone(), |t| t.trim_end_matches(['(', '[', '_', ',', ' ']).to_string()) }; let ws = words(&bare); let all: Vec<f64> = nums.iter().filter_map(|r| r[c]).collect(); let whole = kind == Kind::Number && unit.is_empty() && all.iter().all(|x| x.fract() == 0.0);
            let label = whole && (ws.iter().any(|w| ["id", "no", "nr", "code", "year", "number", "index", "zip", "phone", "row"].iter().any(|x| plain(x) == *w)) || all.iter().all(|x| (1500.0..2200.0).contains(x)) || all.len() > 3 && (all.iter().enumerate().all(|(i, x)| *x == all[0] + i as f64) || c == 0 && all.len() == rows.len() && all.iter().map(|x| *x as i64).collect::<HashSet<_>>().len() == all.len()));
            cols.push(Col { name: title, unit, kind, long: short_of(&ws), words: ws, fine: got.iter().map(|g| g.2).max().unwrap_or(0).min(6), usual: { let mut v: Vec<usize> = got.iter().map(|g| g.2).collect(); v.sort_unstable(); v.get(v.len() * 3 / 4).copied().unwrap_or(0).min(6) }, label })
        }
        // the columns at the end that have neither a name nor a cell
        while cols.last().is_some_and(|c| c.name.starts_with("column ")) && rows.iter().all(|r| blank(&r[cols.len() - 1])) { cols.pop(); } for r in &mut rows { r.truncate(cols.len()) } if cols.len() < 2 { return None }
        Some(Table { doc, page, name: name.into(), file: String::new(), cols, rows, nums, sums: left, loose, cut: false, said: Default::default() })
    }
    /// The column that says what a row is: the first one of words with a different one on almost each row, or of names.
    /// Every word that a column of text holds.
    pub(crate) fn vocabulary(&self) -> &[HashSet<String>] { self.said.get_or_init(|| (0..self.cols.len()).map(|c| if self.cols[c].kind == Kind::Text { let mut seen = HashSet::new(); self.rows.iter().filter(|r| seen.insert(&r[c][..])).flat_map(|r| words(&r[c])).collect() } else { HashSet::new() }).collect()) }
    pub(crate) fn label(&self) -> usize {
        let l = self.own_label(); if self.cols[l].words != ["id"] { return l }
        // a code tells a machine which row it is: a place or a name tells a person
        let n = self.rows.len(); (0..self.cols.len()).filter(|c| *c != l && self.cols[*c].kind == Kind::Text && self.cols[*c].words.iter().any(|w| ["name", "place", "title", "location", "site", "station", "description"].iter().any(|x| plain(x) == *w))).find(|c| self.rows.iter().map(|r| r[*c].to_lowercase()).collect::<HashSet<_>>().len() * 2 >= n).unwrap_or(l)
    }
    fn own_label(&self) -> usize {
        let n = self.rows.len(); let many = |c: usize| self.rows.iter().map(|r| r[c].to_lowercase()).filter(|x| !blank(x)).collect::<HashSet<_>>().len(); let spelt = |c: &usize| self.cols[*c].kind == Kind::Text && self.rows.iter().filter(|r| r[*c].chars().filter(|x| x.is_alphabetic()).count() >= 2).count() * 10 >= n * 7; let all = 0..self.cols.len();
        all.clone().filter(spelt).find(|c| many(*c) * 10 >= n * 9).or_else(|| all.clone().find(|c| self.cols[*c].label && many(*c) == n && !self.cols[*c].words.iter().any(|w| w == "year"))).or_else(|| all.clone().filter(spelt).max_by_key(|c| (many(*c), usize::MAX - c))).or_else(|| all.clone().find(|c| self.cols[*c].kind == Kind::Text)).unwrap_or(0)
    }
}
/// Every table of the documents.
pub fn tables(docs: &[Doc]) -> Vec<Table> {
    let mut o = vec![]; for (d, doc) in docs.iter().enumerate() { let mut head = String::new(); for (p, page) in doc.pages.iter().enumerate() { if doc.unit == Unit::Sheet { head = page.name.clone() } for b in &page.blocks { if b.head > 0 { head = b.text.clone() } else if b.table && (matches!(doc.unit, Unit::Sheet | Unit::None) && !page.scan || { let mut n = b.text.lines().map(|l| l.matches('|').count()); let k = n.next(); n.all(|x| Some(x) == k) }) { o.extend(Table::read(d, p + 1, &head, &b.text)) } } } }
    for t in &mut o { t.file = docs[t.doc].name.rsplit_once('.').map_or(&docs[t.doc].name[..], |x| x.0).into(); t.cut = docs[t.doc].note.contains("only its") }
    // a table that goes on over the page, with or without its names again
    let mut i = 1; while i < o.len() { if o[i].doc == o[i - 1].doc && o[i].page == o[i - 1].page + 1 && docs[o[i].doc].unit == Unit::Page && o[i].cols.iter().map(|c| &c.name).eq(o[i - 1].cols.iter().map(|c| &c.name)) { let t = o.remove(i); let p = &mut o[i - 1]; p.rows.extend(t.rows); p.nums.extend(t.nums); p.sums += t.sums } else { i += 1 } } o
}

// ---------- a calculation ----------
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)] #[serde(rename_all = "lowercase")]
pub enum Op { Count, /** how many different ones */ Kinds, Sum, Mean, Median, Max, Min, /** the largest less the smallest */ Range, Spread, /** which part of the rows, in percent */ Share, /** the cells themselves */ Look, /** one less the other */ Gap }
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)] #[serde(rename_all = "lowercase")]
pub enum Cmp { Is, Not, Has, Above, Below, From, To, /** a month, 2026-02, or 02 in any year */ In }
/// `any`: one of these cells, or beside a number that one alone.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)] pub struct Test { pub col: usize, pub cmp: Cmp, pub any: Vec<String> }
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)] pub struct Plan { pub table: usize, pub op: Op, #[serde(default)] pub col: Option<usize>, #[serde(default)] pub tests: Vec<Test>, /** once for each of these */ #[serde(default)] pub by: Option<usize>, /** by a date, for each: month, day, or else year */ #[serde(default, skip_serializing_if = "String::is_empty")] pub every: String, /** the first ones only: how many, and from the top */ #[serde(default)] pub top: Option<(usize, bool)>, /** the column that answers "which": else a row goes by its own name */ #[serde(default)] pub who: Option<usize> }
/// What a question becomes.
#[derive(Clone, Debug, PartialEq)] pub enum Asked { /** a calculation, and the words of the question that fit nothing */ Plan(Plan, Vec<String>), /** two columns fit: which one? the words that were not clear, and the names */ Which(String, Vec<String>), /** nothing to calculate */ No }
/// The result: the sentence, what was calculated, what to know about it, and the rows it was made of.
#[derive(Clone, Debug, Default, Serialize, Deserialize)] pub struct Told { pub text: String, pub line: String, #[serde(default)] pub note: String, pub head: Vec<String>, pub rows: Vec<Vec<String>>, /** the columns that count */ pub mark: Vec<usize>, pub used: usize, pub of: usize }

impl Test {
    pub(crate) fn holds(&self, t: &Table, r: usize) -> bool {
        let c = &t.rows[r][self.col]; let n = t.nums[r][self.col]; let v = |i: usize| self.any.get(i).and_then(|x| match t.cols[self.col].kind { Kind::Date => date(x, false), _ => number(x, false).map(|x| x.0) });
        let same = |x: &String| { if let (Some(a), Some((b, _, _))) = (n, number(x, false)) { if t.cols[self.col].kind == Kind::Number { return a == b } } if t.cols[self.col].kind == Kind::Date { if let (Some(d), Ok(y)) = (n, x.parse::<i64>()) { return year_of(d) == y } if let (Some(d), Some(x)) = (n, date(x, false)) { return d == x } } squash(c) == squash(x) };
        match self.cmp { Cmp::Is => self.any.iter().any(same), Cmp::Not => !blank(c) && !self.any.iter().any(same), Cmp::Has => self.any.iter().any(|x| holds_words(c, x)), Cmp::Above => n.zip(v(0)).is_some_and(|(a, b)| a > b), Cmp::Below => n.zip(v(0)).is_some_and(|(a, b)| a < b), Cmp::From => n.zip(v(0)).is_some_and(|(a, b)| a >= b), Cmp::To => n.zip(v(0)).is_some_and(|(a, b)| a <= b), Cmp::In => n.is_some_and(|d| { let (y, m) = when(d); self.any.iter().any(|x| match x.split_once('-') { Some((a, b)) => a.parse() == Ok(y) && b.parse() == Ok(m), None => x.parse() == Ok(m) }) }) }
    }
    fn says(&self, t: &Table) -> String { let q = |v: &[String]| { if self.cmp == Cmp::In { return v.iter().map(|x| { let (y, m) = x.split_once('-').unwrap_or(("", x)); let m = MONTHS[m.parse::<usize>().unwrap_or(1).clamp(1, 12) - 1]; format!("{}{} {y}", m[..1].to_uppercase(), &m[1..]).trim().to_string() }).collect::<Vec<_>>().join(" or ") } let v: Vec<String> = v.iter().map(|x| if t.cols[self.col].kind == Kind::Number { x.clone() } else { format!("\u{201c}{x}\u{201d}") }).collect(); match &v[..] { [a @ .., b] if !a.is_empty() => format!("{} or {b}", a.join(", ")), _ => v.join("") } }; let u = if t.cols[self.col].kind == Kind::Number && !t.cols[self.col].unit.is_empty() && !matches!(self.cmp, Cmp::Is | Cmp::Not) { spaced(&t.cols[self.col].unit) } else { String::new() }; format!("\u{201c}{}\u{201d} {} {}{u}", t.cols[self.col].name, match self.cmp { Cmp::Is => "is", Cmp::Not => "is not", Cmp::Has => "contains", Cmp::Above => "is over", Cmp::Below => "is under", Cmp::From => "is at least", Cmp::To => "is at most", Cmp::In => "is in" }, q(&self.any)) }
}
fn squash(s: &str) -> String { fold(s).join(" ") }
pub(crate) fn holds_words(c: &str, x: &str) -> bool { let (a, b) = (words(c), words(x)); !b.is_empty() && a.windows(b.len()).any(|w| w == b) }
fn spaced(u: &str) -> String { if u == "%" || u == "°" || u.is_empty() { u.into() } else { format!(" {u}") } }
fn plural(n: usize, w: &str) -> String { format!("{} {w}{}", grouped(n as f64, 0), if n == 1 { "" } else { "s" }) }
/// 12345.678 with `fine` digits after the point: 12,345.68. Zeros at the end say nothing.
fn grouped(x: f64, fine: usize) -> String {
    if x != 0.0 && (x.abs() >= 1e15 || x.abs() < 10f64.powi(-(fine as i32)) / 2.0) { return format!("{x:.3e}") } let s = format!("{:.fine$}", x.abs()); let (a, b) = s.split_once('.').unwrap_or((&s, "")); let b = b.trim_end_matches('0'); let mut o = String::new(); for (i, c) in a.chars().enumerate() { if i > 0 && (a.len() - i) % 3 == 0 { o.push(',') } o.push(c) }
    format!("{}{o}{}{b}", if x < 0.0 && s.bytes().any(|c| (b'1'..=b'9').contains(&c)) { "-" } else { "" }, if b.is_empty() { "" } else { "." })
}
/// A number with the unit of its column, as people write it.
fn shown(c: &Col, x: f64, more: usize) -> String { let f = if more > 0 { c.usual + more } else { c.fine }; let coin = ["$", "€", "£", "¥"].contains(&&c.unit[..]); if c.label { return format!("{x}") } if coin { format!("{}{}{}", if x < 0.0 { "-" } else { "" }, c.unit, { let s = grouped(x.abs(), if f > 0 { 2 } else { 0 }); match s.split_once('.').map(|d| d.1.len()) { Some(1) => s + "0", None if f > 0 => s + ".00", _ => s } }) } else { format!("{}{}", grouped(x, f), spaced(&c.unit)) } }

/// Make the calculation. An error is a sentence for people.
pub fn reckon(ts: &[Table], p: &Plan) -> Result<Told, String> {
    let t = ts.get(p.table).ok_or("This table is not there.")?; let kept: Vec<usize> = (0..t.rows.len()).filter(|r| p.tests.iter().all(|x| x.holds(t, *r))).collect(); let col = p.col.and_then(|c| t.cols.get(c).map(|x| (c, x))); let who = p.who.filter(|w| *w < t.cols.len()).unwrap_or_else(|| t.label()); let asked = p.who.is_some(); let q = |s: &str| format!("\u{201c}{s}\u{201d}");
    let place = p.tests.iter().map(|x| x.says(t)).collect::<Vec<_>>().join(" and "); let of = t.rows.len(); let mut notes: Vec<String> = vec![]; let mut used = kept.clone(); let num = |r: usize| col.and_then(|(c, _)| t.nums[r][c]);
    if kept.is_empty() && p.op != Op::Share && p.op != Op::Count { return Ok(Told { text: format!("No row of the table fits: {}.", if place.is_empty() { "it is empty".into() } else { place.clone() }), line: format!("Rows where {place}: none of {of}"), head: t.cols.iter().map(|c| c.name.clone()).collect(), of, ..Default::default() }) }
    let need = |what: &str| -> Result<(usize, &Col), String> { let (c, k) = col.ok_or(format!("Which column should I {what}?"))?; if k.kind == Kind::Number || k.kind == Kind::Date && ["compare"].contains(&what) { Ok((c, k)) } else { Err(format!("{} is not a column of numbers, so I cannot {what} it.", q(&k.name))) } };
    // the value of an operation over some rows, with the rows that count and the digits it deserves
    let value = |rows: &[usize]| -> Option<(f64, usize)> {
        let v: Vec<f64> = rows.iter().filter_map(|r| num(*r)).collect(); let n = v.len() as f64; if v.is_empty() && !matches!(p.op, Op::Count | Op::Kinds) { return None } let fine = col.map_or(0, |c| c.1.fine); let clean = |x: f64| { let k = 10f64.powi(fine as i32 + 2); if x.abs() < 1e12 { (x * k).round() / k } else { x } };
        let sorted = || { let mut s = v.clone(); s.sort_by(f64::total_cmp); s };
        Some(match p.op { Op::Count | Op::Share | Op::Look | Op::Gap => (rows.len() as f64, 0), Op::Kinds => (rows.iter().filter(|r| !blank(&t.rows[**r][p.col.unwrap_or(who)])).map(|r| squash(&t.rows[*r][p.col.unwrap_or(who)])).collect::<HashSet<_>>().len() as f64, 0), Op::Sum => (clean(v.iter().sum()), 0), Op::Mean => (v.iter().sum::<f64>() / n, 1), Op::Median => { let s = sorted(); (if s.len() % 2 == 1 { s[s.len() / 2] } else { (s[s.len() / 2 - 1] + s[s.len() / 2]) / 2.0 }, 1) }
            Op::Max => (v.iter().copied().fold(f64::MIN, f64::max), 0), Op::Min => (v.iter().copied().fold(f64::MAX, f64::min), 0), Op::Range => (clean(v.iter().copied().fold(f64::MIN, f64::max) - v.iter().copied().fold(f64::MAX, f64::min)), 0), Op::Spread => { let m = v.iter().sum::<f64>() / n; if v.len() < 2 { return None } ((v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0)).sqrt(), 1) } })
    };
    let name = |op: Op| match op { Op::Count => "Number of rows", Op::Kinds => "Different", Op::Sum => "Sum of", Op::Mean => "Average of", Op::Median => "Median of", Op::Max => "Largest", Op::Min => "Smallest", Op::Range => "Largest less smallest", Op::Spread => "Standard deviation of", Op::Share => "Share of the rows", Op::Look => "Cells of", Op::Gap => "Difference in" };
    let mut line = match (p.op, col) { (Op::Count | Op::Share, _) => name(p.op).to_string(), (_, Some((_, c))) => format!("{} {}", name(p.op), q(&c.name)), (Op::Look, None) => "Rows".into(), _ => format!("{} {}", name(p.op), q(&t.cols[who].name)) }; if !place.is_empty() { line += &format!(" where {place}") }
    let shape = |x: f64, more: usize| match p.op { Op::Count | Op::Kinds => grouped(x, 0), _ => col.map_or(grouped(x, more), |(_, c)| shown(c, x, more)) }; let cell = |r: usize, c: usize| if blank(&t.rows[r][c]) { "nothing".to_string() } else if t.cols[c].kind == Kind::Number && t.nums[r][c].is_some() { shown(&t.cols[c], t.nums[r][c].unwrap(), 0) } else { t.rows[r][c].clone() };
    if matches!(p.op, Op::Sum | Op::Mean | Op::Median | Op::Range | Op::Spread) { need(match p.op { Op::Sum => "add up", Op::Mean => "average", _ => "work on" })?; if col.unwrap().1.label { return Err(format!("{} holds names or years, not amounts, so I cannot {} it.", q(&col.unwrap().1.name), if p.op == Op::Sum { "add up" } else { "average" })) } }
    if matches!(p.op, Op::Max | Op::Min) && p.by.is_none() { need("compare")?; }

    // "45" is nobody, "Well no. 45" is a well
    let title = |r: usize| { let c = cell(r, who); if c.bytes().all(|b| b.is_ascii_digit()) && !t.cols[who].name.starts_with("column ") && !t.cols[who].words.iter().any(|w| w == "year") { format!("{} {c}", t.cols[who].name) } else { c } };
    let text = if let Some(by) = p.by {
        // one result for each value of a column
        let mut g: BTreeMap<String, (String, Vec<usize>)> = BTreeMap::new(); let mut none = 0; for r in &kept { let c = &t.rows[*r][by]; if blank(c) { none += 1; continue } let c = if t.cols[by].kind == Kind::Date { t.nums[*r][by].map_or(c.clone(), |d| { let (y, m) = when(d); match &p.every[..] { "month" => format!("{y}-{m:02}"), "day" => { let n = d as i64 - days(y, m, 1) as i64 + 1; format!("{y}-{m:02}-{n:02}") } _ => y.to_string() } }) } else { c.clone() }; g.entry(squash(&c)).or_insert_with(|| (c, vec![])).1.push(*r) } if none > 0 { notes.push(format!("{} without {} left out", plural(none, "row"), q(&t.cols[by].name))) }
        let mut v: Vec<(String, f64, usize, usize)> = g.values().filter_map(|(k, rows)| value(rows).map(|(x, m)| (k.clone(), if p.op == Op::Share { 100.0 * x / kept.len() as f64 } else { x }, m, rows.len()))).collect(); if v.is_empty() { return Err("There is nothing to calculate in these rows.".into()) }
        let time = t.cols[by].kind == Kind::Date; line += &if time { format!(", for each {} of {}", if p.every.is_empty() { "year" } else { &p.every }, q(&t.cols[by].name)) } else { format!(", for each {}", q(&t.cols[by].name)) }; let up = p.top.map_or(true, |x| x.1); v.sort_by(|a, b| if time && p.top.is_none() { std::cmp::Ordering::Equal } else if up { b.1.total_cmp(&a.1) } else { a.1.total_cmp(&b.1) }.then_with(|| a.0.cmp(&b.0))); let show = |x: &(String, f64, usize, usize)| if p.op == Op::Share { format!("{}%", grouped(x.1, 1)) } else { shape(x.1, x.2) };
        match p.top { Some((1, _)) => { let first = v[0].1; let ties: Vec<&(String, f64, usize, usize)> = v.iter().take_while(|x| x.1 == first).collect(); let rest: Vec<String> = v.iter().skip(ties.len()).take(3).map(|x| format!("{} {}", x.0, show(x))).collect(); if ties.len() == 1 { used = g[&squash(&ties[0].0)].1.clone() } format!("**{}**, with {}.{}", ties.iter().map(|x| &x.0[..]).collect::<Vec<_>>().join("** and **"), show(ties[0]), if rest.is_empty() { String::new() } else { format!(" Then {}.", rest.join(", ")) }) }
            top => { let n = top.map_or(30, |x| x.0).min(v.len()); let mut s = v[..n].iter().map(|x| format!("- {}: **{}**", x.0, show(x))).collect::<Vec<_>>().join("\n"); if n < v.len() && top.is_none() { s += &format!("\n\nand {} more.", v.len() - n) } s } }
    } else { match p.op {
        Op::Count => format!("**{}**{}.", grouped(kept.len() as f64, 0), if p.tests.is_empty() { " rows, one for each line of the table".into() } else { format!(" of {}", plural(of, "row")) }),
        Op::Share => format!("**{}%**: {} of {}.", grouped(100.0 * kept.len() as f64 / of as f64, 1), grouped(kept.len() as f64, 0), plural(of, "row")),
        Op::Kinds => { let c = p.col.unwrap_or(who); let mut seen: Vec<(String, usize)> = vec![]; let mut at: HashMap<String, usize> = HashMap::new(); for r in &kept { let x = &t.rows[*r][c]; if blank(x) { continue } let i = *at.entry(squash(x)).or_insert_with(|| { seen.push((x.clone(), 0)); seen.len() - 1 }); seen[i].1 += 1 } seen.sort_by(|a, b| b.1.cmp(&a.1)); let n = seen.len(); format!("**{}**{}{}", grouped(n as f64, 0), if n < kept.len() && !p.tests.is_empty() { format!(" different ones, in **{}** rows", grouped(kept.len() as f64, 0)) } else { String::new() }, if n > 0 && n <= 25 { format!(": {}.", seen.iter().map(|x| format!("{} ({})", x.0, x.1)).collect::<Vec<_>>().join(", ")) } else { " different ones.".into() }) }
        Op::Gap => { let (c, k) = need("compare")?; let two: Vec<usize> = kept.iter().copied().filter(|r| t.nums[*r][c].is_some()).collect(); let [a, b] = two[..] else { return Err(format!("I need exactly two rows with {} to compare, and {} fit.", q(&k.name), two.len())) }; let (x, y) = (t.nums[a][c].unwrap(), t.nums[b][c].unwrap()); let (hi, lo) = if x >= y { (a, b) } else { (b, a) }; let mark = p.tests.iter().find(|x| x.cmp == Cmp::Is).map_or(who, |x| x.col); if k.kind == Kind::Date { format!("**{} days**: {} has {}, and {} has {}.", grouped((x - y).abs(), 0), t.rows[a][mark], cell(a, c), t.rows[b][mark], cell(b, c)) } else { let d = (x - y).abs(); let d = shown(k, (d * 1e9).round() / 1e9, 0); format!("**{d}**: {} has {}, and {} has {}.", t.rows[hi][mark], cell(hi, c), t.rows[lo][mark], cell(lo, c)) } }
        Op::Max | Op::Min if col.is_some() => {
            let (c, k) = col.unwrap(); let up = p.op == Op::Max; let mut v: Vec<(f64, usize)> = kept.iter().filter_map(|r| Some((t.nums[*r][c]?, *r))).collect(); if v.is_empty() { return Err(format!("{} is empty in these rows.", q(&k.name))) } v.sort_by(|a, b| if up { b.0.total_cmp(&a.0) } else { a.0.total_cmp(&b.0) }.then(a.1.cmp(&b.1)));
            match p.top { Some((n, _)) if n > 1 => { line = format!("The {} {} of {}{}", n.min(v.len()), if up { "largest" } else { "smallest" }, q(&k.name), if place.is_empty() { String::new() } else { format!(" where {place}") }); used = v.iter().take(n).map(|x| x.1).collect(); if v.len() > n && v[n - 1].0 == v[n].0 { notes.push("others have the same value as the last one".into()) } used.iter().map(|r| if who == c { format!("- **{}**", cell(*r, c)) } else { format!("- {}: **{}**", t.rows[*r][who], cell(*r, c)) }).collect::<Vec<_>>().join("\n") }
                _ => { let ties: Vec<usize> = v.iter().take_while(|x| x.0 == v[0].0).map(|x| x.1).collect(); used = ties.clone(); let best = cell(ties[0], c); if who == c { format!("**{best}**.") } else if ties.len() == 1 { if asked { format!("**{}**, with {best}.", title(ties[0])) } else { format!("**{best}**: {}.", title(ties[0])) } } else { let names: Vec<&str> = ties.iter().take(8).map(|r| &t.rows[*r][who][..]).collect(); let more = ties.len() - names.len(); format!("{}, {} times: {}{}.", if asked { best } else { format!("**{best}**") }, ties.len(), if asked { format!("**{}**", names.join("**, **")) } else { names.join(", ") }, if more > 0 { format!(" and {more} more") } else { String::new() }) } } }
        }
        Op::Look | Op::Max | Op::Min if col.is_some_and(|(c, _)| kept.iter().all(|r| blank(&t.rows[*r][c]))) => return Err(format!("{} is empty in {}.", q(&col.unwrap().1.name), if kept.len() > 1 { "these rows" } else { "this row" })),
        Op::Look | Op::Max | Op::Min => match col {
            Some((c, _)) if kept.len() == 1 => format!("**{}**.", cell(kept[0], c)),
            Some((c, _)) => { let same: HashSet<String> = kept.iter().map(|r| squash(&t.rows[*r][c])).collect(); if same.len() == 1 { format!("**{}**, in all {} rows.", cell(kept[0], c), kept.len()) } else { let one = |r: &usize| if who == c || kept.iter().map(|r| &t.rows[*r][who]).collect::<HashSet<_>>().len() == 1 { format!("- **{}**", cell(*r, c)) } else { format!("- {}: **{}**", t.rows[*r][who], cell(*r, c)) }; let mut s = kept.iter().take(20).map(one).collect::<Vec<_>>().join("\n"); if kept.len() > 20 { s += &format!("\n\nand {} more rows.", kept.len() - 20) } s } }
            None if kept.len() == 1 => t.cols.iter().enumerate().filter(|(c, _)| !blank(&t.rows[kept[0]][*c])).map(|(c, k)| format!("- {}: **{}**", k.name, cell(kept[0], c))).collect::<Vec<_>>().join("\n"),
            None => { let l: Vec<String> = kept.iter().take(40).map(|r| t.rows[*r][who].clone()).collect(); format!("**{}**: {}{}.", plural(kept.len(), "row"), l.join(", "), if kept.len() > 40 { format!(" and {} more", kept.len() - 40) } else { String::new() }) }
        },
        _ => { let (x, m) = value(&kept).ok_or_else(|| format!("{} has no number in these rows.", q(&col.unwrap().1.name)))?; used = kept.iter().copied().filter(|r| num(*r).is_some()).collect(); format!("**{}**, over {}.", shape(x, m), plural(used.len(), "row")) }
    } };
    // what a careful person would want to know
    if let (Some((c, k)), false) = (col, matches!(p.op, Op::Count | Op::Share | Op::Kinds | Op::Look)) { let empty = kept.iter().filter(|r| blank(&t.rows[**r][c])).count(); let odd: Vec<&str> = kept.iter().filter(|r| !blank(&t.rows[**r][c]) && t.nums[**r][c].is_none()).map(|r| &t.rows[*r][c][..]).collect(); if empty > 0 { notes.push(format!("{} with no {} left out", plural(empty, "row"), q(&k.name))) } if !odd.is_empty() { notes.push(format!("{} that {} not a number left out: {}", plural(odd.len(), "cell"), if odd.len() == 1 { "is" } else { "are" }, odd.iter().take(3).map(|x| q(x)).collect::<Vec<_>>().join(", "))) } }
    if t.sums > 0 && !matches!(p.op, Op::Look) { notes.push(format!("{} of totals at the end left out", plural(t.sums, "row"))) } if t.loose && (col.is_some_and(|c| c.1.kind == Kind::Date) || p.tests.iter().any(|x| t.cols[x.col].kind == Kind::Date && x.cmp != Cmp::Is)) { notes.push("its dates are read as month, then day".into()) }
    for x in &p.tests { if x.cmp == Cmp::Is && t.cols[x.col].kind == Kind::Text { let mut near: Vec<String> = vec![]; for r in 0..t.rows.len() { let c = &t.rows[r][x.col]; if x.any.iter().any(|v| squash(v) != squash(c) && holds_words(c, v)) && !near.contains(c) && !x.any.contains(c) { near.push(c.clone()) } } if !near.is_empty() && !matches!(p.op, Op::Look | Op::Gap) { notes.push(format!("{} not counted", near.iter().take(3).map(|n| q(n)).collect::<Vec<_>>().join(", "))) } } }
    { let hard: Vec<&str> = used.iter().flat_map(|r| p.tests.iter().map(|x| x.col).chain(p.col).map(|c| &t.rows[*r][c][..])).filter(|c| c.len() > 2 && c.ends_with('?') && c.as_bytes()[c.len() - 2].is_ascii_digit()).collect(); if !hard.is_empty() { notes.push(format!("{} hard to read on the scan: {}", if hard.len() == 1 { "one number was".into() } else { format!("{} numbers were", hard.len()) }, hard.iter().take(4).copied().collect::<Vec<_>>().join(", "))) } }
    if t.cut { notes.insert(0, format!("the file is very large, and only its first {} were read", plural(of, "row"))) }
    if p.by.is_some() && col.is_some() && !matches!(p.op, Op::Count | Op::Share | Op::Kinds | Op::Look) { used.retain(|r| num(*r).is_some()) }
    line += &format!(": {} of {}", grouped(used.len() as f64, 0), plural(of, "row")); let mut mark: Vec<usize> = p.tests.iter().map(|x| x.col).chain(p.col).chain(p.by).collect(); mark.sort_unstable(); mark.dedup();
    let mut note = notes.join("; "); if let Some(c) = note.get(..1) { let c = c.to_uppercase(); note.replace_range(..1, &c); note.push('.') }
    Ok(Told { text, line, note, head: t.cols.iter().map(|c| c.name.clone()).collect(), rows: used.iter().take(200).map(|r| t.rows[*r].clone()).collect(), mark, used: used.len(), of })
}
