//! Finding, giving, and saying where it comes from, on a lease.
use pythia_read::{find::{Library, passages}, give::{about_all, about_numbers}, read, shelf::{about_answer, denies, Room, Shelf}, Doc};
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
    let l = Library::new(&[lease()]); let none = HashSet::new(); let g = l.give("When can I leave?", "", &none, 4000, &size); assert!(g.all && g.new.len() == l.all.len()); let t = l.lay(&g.new, false); assert!(t.starts_with("lease.md\n") && t.contains("[Residential Lease Agreement, 4. Deposit]"), "{t}");
    let g = l.give("When can I leave?", "", &none, 500, &size); assert!(!g.all && size(&l.lay(&g.new, false)) <= 520 && g.new.windows(2).all(|w| w[0] < w[1])); let more = l.give("When can I leave?", "", &g.new.iter().copied().collect(), 500, &size); assert!(more.new.iter().all(|i| !g.new.contains(i)), "nothing is given twice");
    let l = Library::new(&[long()]); let g = l.give("Sum it up in five lines", "", &none, 1500, &size); let p: Vec<usize> = g.new.iter().map(|i| l.all[*i].page).collect(); assert!(size(&l.lay(&g.new, true)) <= 1500 && p.len() > 12, "{p:?}"); assert!(p[0] == 1 && *p.last().unwrap() >= 20, "{p:?}"); assert!(g.part.unwrap() < 0.3);
    for q in ["Sum it up", "What is it about?", "Résume ce document en 5 lignes", "De quoi ça parle ?", "Worum geht es?", "tl;dr", "What are the main points?", "What should I pay attention to?", "À quoi dois-je faire attention ?"] { assert!(about_all(q), "{q}") } for q in ["What is the rent about to become?", "When can I leave?", "How much is it?", "Qui paie l'eau ?", "What do I need to know about the deposit?"] { assert!(!about_all(q), "{q}") }
}
#[test]
fn an_index_comes_after_what_it_points_to() {
    let mut d = long(); d.pages[0].blocks.insert(0, pythia_read::Block { head: 0, table: false, text: "deposit, 3, 8, 12\ndog, 7, 12\ndeposit scheme, 9, 14\nrent, 1, 2, 3\nkeys, 11".into() }); let l = Library::new(&[d]); assert!(!l.all[l.best("What about the deposit scheme?", "")[0].0].text.contains("dog, 7"));
}
#[test]
fn dates_and_amounts() {
    for q in ["List the important dates and amounts", "Quelles sont les dates et les montants importants ?", "What are the deadlines?"] { assert!(about_numbers(q), "{q}") } assert!(!about_numbers("What is the date of the inspection?"));
    let l = Library::new(&[lease()]); let g = l.give("List the important dates and amounts", "", &HashSet::new(), 700, &size); let t = l.lay(&g.new, false); assert!(t.contains("£1,340") && t.contains("1 April 2025") && t.contains("£1,545"), "{t}"); let g = l.give("What are the amounts?", "", &HashSet::new(), 250, &size); let t = l.lay(&g.new, false); assert!(t.contains("£1,"), "{t}");
}
#[test]
fn what_a_document_never_says() {
    let l = Library::new(&[lease()]); assert_eq!(l.absent("Is there a swimming pool?"), ["swimming pool"]); assert!(l.absent("How much is the deposit?").is_empty()); assert!(l.absent("When do I get my deposit back?").is_empty()); assert!(l.absent("What does losing a set of keys cost?").is_empty(), "a lost set costs £45"); assert!(l.absent("Y a-t-il une piscine ?").is_empty(), "a question in another language says nothing");
}
#[test]
fn where_an_answer_comes_from() {
    let s = Shelf::of(vec![(3, long()), (5, read("notes.md", b"# Shopping\n\nBuy lemons on Friday.".to_vec()).unwrap())]); let mut t = pythia_read::shelf::turns(&[json!({"role": "user", "content": "How much is the deposit?"})]); let (all, _) = s.choose(&mut t, Room { some: 900, whole: 1000, most: 9000 }, &size); assert!(!all && t[0].given.iter().all(|g| g.0 == 3 || g.0 == 5));
    let (line, from, bad) = s.source(&t, "The deposit is £1,545, returned within ten working days.", None); assert_eq!(line, "From lease.md, page 8"); assert_eq!(from.len(), 1); assert!(bad.is_empty()); let v = s.show(&from, "It is £1,545.", "deposit"); assert!(v[0]["text"].as_array().unwrap().iter().any(|x| x[0].as_str().unwrap().ends_with("1,545") && x[1] == 1));
    let (_, _, bad) = s.source(&t, "The deposit is £1,999, back in 10 days.\n1. Ask", None); assert_eq!(bad, ["1,999"]); let (line, ..) = s.source(&t, "The document does not say it.", None); assert!(line.starts_with("It looked in lease.md, pages "), "{line}"); let u = [pythia_read::shelf::Turn { text: "Is there a swimming pool in the property?".into(), ..t[0].clone() }]; let (line, ..) = s.source(&u, "Yes, the property has a swimming pool.", None); assert!(line.ends_with("It never says \u{201c}swimming pool\u{201d}"), "{line}"); assert!(denies("Le document ne précise pas ce point.") && denies("No, there is no swimming pool mentioned in the document.") && denies("Le document ne mentionne **pas** de balcon.") && !denies("No. Dogs are not allowed."));
    for q in ["thanks", "in French please", "Make it shorter", "traduis en anglais"] { assert!(about_answer(q), "{q}") } for q in ["Who pays?", "How long is the lease?", "And the deposit?"] { assert!(!about_answer(q), "{q}") }
}
#[test]
fn a_long_talk_leaves_out_its_beginning() {
    let mut s = Shelf::of(vec![(1, long())]); s.alone = false; let mut m = vec![]; let mut from = 0; let room = Room { some: 700, whole: 900, most: 9000 }; let count = |v: &[serde_json::Value]| v.iter().map(|m| size(m["content"].as_str().unwrap()) + 5).sum::<usize>(); let mut cuts = 0;
    for i in 0..14 { let q = ["How much is the deposit?", "Can I keep a dog?", "Who pays the water?", "When is the rent due?", "Is there parking?"][i % 5]; m.push(json!({"role": "user", "content": q})); let r = s.ready(&m, from, room, 3000, &size, &count); assert!(count(&r.said) <= 3000, "{}", count(&r.said)); cuts += (r.from != from) as usize; from = r.from; assert!(r.said.last().unwrap()["content"].as_str().unwrap().contains("?")); m.last_mut().unwrap()["given"] = json!(r.turns.last().unwrap().given); m.push(json!({"role": "assistant", "content": "Yes."})) }
    assert!(from > 0 && cuts < 6, "it is not cut at every turn: {cuts}");
}
#[test]
fn each_question_on_its_own() {
    let s = Shelf::of(vec![(1, lease())]); let count = |v: &[serde_json::Value]| v.iter().map(|m| size(m["content"].as_str().unwrap()) + 5).sum::<usize>(); let mut m = vec![json!({"role": "user", "content": "How much is the deposit?"})]; let room = Room { some: 400, whole: 4000, most: 9000 };
    let r = s.ready(&m, 0, room, 8000, &size, &count); assert!(r.all); let first = r.said[0]["content"].as_str().unwrap().to_string(); m[0]["given"] = json!(r.turns[0].given); m.push(json!({"role": "assistant", "content": "It is £1,545."}));
    // the document again, word for word, so that it is not read again; and the question before it when this one leans on it
    m.push(json!({"role": "user", "content": "And when do I get it back?"})); let r = s.ready(&m, 0, Room { some: 400, whole: 400, most: 9000 }, 8000, &size, &count); let t = r.said[0]["content"].as_str().unwrap(); assert!(r.all && r.said.len() == 1); let same = first.bytes().zip(t.bytes()).take_while(|(a, b)| a == b).count(); assert!(same * 10 > first.len() * 9, "{same} of {}", first.len()); assert!(t.contains("How much is the deposit?\nIt is £1,545.\n\nAnd when"));
    m[2] = json!({"role": "user", "content": "Can I keep a dog in the flat?"}); let r = s.ready(&m, 0, room, 8000, &size, &count); assert!(!r.said[0]["content"].as_str().unwrap().contains("1,545.\n\nCan"));
    m[2] = json!({"role": "user", "content": "in French please"}); let r = s.ready(&m, 0, room, 8000, &size, &count); assert_eq!(r.said.len(), 3); assert_eq!(r.said[0]["content"], first); assert_eq!(r.said[2]["content"], "in French please");
    for (q, l) in [("Quel est le montant de la caution ?", "en français"), ("Wie hoch ist die Kaution?", "auf Deutsch"), ("How much is the deposit?", "from this text only")] { let r = s.ready(&[json!({"role": "user", "content": q})], 0, room, 8000, &size, &count); assert!(r.said[0]["content"].as_str().unwrap().contains(l), "{q}") }
    // a summary in a few lines, unless more is asked for
    for (q, want) in [("Sum it up", "Answer in a few short lines, from"), ("Sum it up in detail", "Answer from"), ("Résume ce document", "Réponds en quelques lignes courtes, en français"), ("Who pays for the water?", "Answer briefly, from")] { let r = s.ready(&[json!({"role": "user", "content": q})], 0, room, 8000, &size, &count); let t = r.said[0]["content"].as_str().unwrap(); assert!(t.contains(want), "{q}: {}", &t[t.len().saturating_sub(300)..]) }
}
