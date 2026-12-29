//! Finding, giving, and saying where it comes from, on a lease.
use pythia_read::{find::{Library, passages}, give::about_all, read, shelf::{about_answer, denies, Room, Shelf}, Doc};
use serde_json::json;
use std::collections::HashSet;
fn lease() -> Doc { read("lease.md", include_bytes!("../../../tests/data/lease.md").to_vec()).unwrap() }
/// The same with pages, twenty times over with other words, so that it does not fit anywhere.
fn long() -> Doc { let mut d = lease(); let one = d.pages[0].clone(); d.unit = pythia_read::Unit::Page; for i in 0..30 { let mut p = one.clone(); for b in &mut p.blocks { b.text = b.text.split(' ').enumerate().map(|(k, w)| if k % 3 == 0 { format!("{w}{}", ["ze", "mo", "ka"][i % 3]) } else { w.into() }).collect::<Vec<_>>().join(" "); } d.pages.push(p) } d.pages.rotate_right(7); d }
fn size(t: &str) -> usize { t.split_whitespace().count() * 4 / 3 }

#[test]
fn passages_keep_their_place() {
    let v = passages(&lease(), 0); assert!(v.len() > 8 && v.len() < 30, "{}", v.len()); assert!(v.iter().all(|p| p.text.split_whitespace().count() <= 190)); let p = v.iter().find(|p| p.text.contains("£1,545")).unwrap(); assert!(p.head.ends_with("4. Deposit"), "{}", p.head);
    let d = Doc { name: "t.csv".into(), ..read("t.csv", format!("Name,Price\n{}", (0..400).map(|i| format!("thing{i},{i}\n")).collect::<String>()).into_bytes()).unwrap() }; let v = passages(&d, 0); assert!(v.len() > 5 && v.iter().all(|p| p.text.starts_with("Name | Price\n")), "a table keeps the names of its columns");
}
#[test]
fn the_right_passage_first() {
    let l = Library::new(&[long()]); for (q, want) in [("How much is the deposit?", "£1,545"), ("deposits 1545", "£1,545"), ("May I keep a dog", "A dog may be kept"), ("Who supplies the electricity", "Brightwell"), ("When do repairs of the heating start?", "within 24 hours")] { let b = l.best(q, ""); assert!(b.iter().take(3).any(|(i, _)| l.all[*i].text.contains(want)), "{q}: {}", l.all[b[0].0].text) }
    // a question that leans on the one before it
    let b = l.best("and how much?", "What about the deposit?"); assert!(l.all[b[0].0].text.contains("eposit"));
}
#[test]
fn all_of_it_when_it_fits_and_a_spread_for_a_summary() {
    let l = Library::new(&[lease()]); let none = HashSet::new(); let g = l.give("When can I leave?", "", &none, 4000, &size); assert!(g.all && g.new.len() == l.all.len()); let t = l.lay(&g.new); assert!(t.starts_with("lease.md\n") && t.contains("[Residential Lease Agreement, 4. Deposit]"), "{t}");
    let g = l.give("When can I leave?", "", &none, 500, &size); assert!(!g.all && size(&l.lay(&g.new)) <= 520 && g.new.windows(2).all(|w| w[0] < w[1])); let more = l.give("When can I leave?", "", &g.new.iter().copied().collect(), 500, &size); assert!(more.new.iter().all(|i| !g.new.contains(i)), "nothing is given twice");
    let l = Library::new(&[long()]); let g = l.give("Sum it up in five lines", "", &none, 1500, &size); let p: Vec<usize> = g.new.iter().map(|i| l.all[*i].page).collect(); assert!(p[0] == 1 && *p.last().unwrap() >= 20, "{p:?}"); assert!(g.part.unwrap() < 0.3);
    for q in ["Sum it up", "What is it about?", "Résume ce document en 5 lignes", "De quoi ça parle ?", "Worum geht es?", "tl;dr", "What are the main points?"] { assert!(about_all(q), "{q}") } for q in ["What is the rent about to become?", "When can I leave?", "How much is it?", "Qui paie l'eau ?"] { assert!(!about_all(q), "{q}") }
}
#[test]
fn what_a_document_never_says() {
    let l = Library::new(&[lease()]); assert_eq!(l.absent("Is there a swimming pool?"), ["swimming pool"]); assert!(l.absent("How much is the deposit?").is_empty()); assert!(l.absent("When do I get my deposit back?").is_empty()); assert!(l.absent("Y a-t-il une piscine ?").is_empty(), "a question in another language says nothing");
}
#[test]
fn where_an_answer_comes_from() {
    let s = Shelf::of(vec![(3, long()), (5, read("notes.md", b"# Shopping\n\nBuy lemons on Friday.".to_vec()).unwrap())]); let mut t = pythia_read::shelf::turns(&[json!({"role": "user", "content": "How much is the deposit?"})]); let (all, _) = s.choose(&mut t, Room { some: 900, whole: 1000 }, &size); assert!(!all && t[0].given.iter().all(|g| g.0 == 3 || g.0 == 5));
    let (line, from, bad) = s.source(&t, "The deposit is £1,545, returned within ten working days.", None); assert_eq!(line, "From lease.md, page 8"); assert_eq!(from.len(), 1); assert!(bad.is_empty()); let v = s.show(&from, "It is £1,545.", "deposit"); assert!(v[0]["text"].as_array().unwrap().iter().any(|x| x[0] == "1,545" && x[1] == 1));
    let (_, _, bad) = s.source(&t, "The deposit is £1,999, back in 10 days.\n1. Ask", None); assert_eq!(bad, ["1,999"]); let (line, ..) = s.source(&t, "The document does not say it.", None); assert!(line.starts_with("It looked in lease.md, pages "), "{line}"); assert!(denies("Le document ne précise pas ce point.") && !denies("No. Dogs are not allowed."));
    for q in ["thanks", "in French please", "Make it shorter", "traduis en anglais"] { assert!(about_answer(q), "{q}") } for q in ["Who pays?", "How long is the lease?", "And the deposit?"] { assert!(!about_answer(q), "{q}") }
}
#[test]
fn a_long_talk_leaves_out_its_beginning() {
    let s = Shelf::of(vec![(1, long())]); let mut m = vec![]; let mut from = 0; let room = Room { some: 700, whole: 900 }; let count = |v: &[serde_json::Value]| v.iter().map(|m| size(m["content"].as_str().unwrap()) + 5).sum::<usize>(); let mut cuts = 0;
    for i in 0..14 { let q = ["How much is the deposit?", "Can I keep a dog?", "Who pays the water?", "When is the rent due?", "Is there parking?"][i % 5]; m.push(json!({"role": "user", "content": q})); let r = s.ready(&m, from, room, 3000, &size, &count); assert!(count(&r.said) <= 3000, "{}", count(&r.said)); cuts += (r.from != from) as usize; from = r.from; assert!(r.said.last().unwrap()["content"].as_str().unwrap().contains("?")); m.last_mut().unwrap()["given"] = json!(r.turns.last().unwrap().given); m.push(json!({"role": "assistant", "content": "Yes."})) }
    assert!(from > 0 && cuts < 6, "it is not cut at every turn: {cuts}");
}
