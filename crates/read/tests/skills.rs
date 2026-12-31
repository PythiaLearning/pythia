//! Which lessons are found for a question, without a model. What the answers become is measured by `crates/gpu/examples/skills.rs`, on the
//! same questions.
use pythia_core::skill::{Book, Skill, OURS};
use pythia_read::skill::Deck;
use serde_json::{json, Value};

fn data() -> Value { serde_json::from_str(include_str!("../../../tests/data/skills.json")).unwrap() }
fn ours(f: &str) -> Skill { Skill::read(OURS.iter().find(|o| o.0.starts_with(f)).unwrap().1.replace('\r', "").as_bytes()).unwrap() }
fn all() -> Deck { Deck::new(OURS.iter().map(|o| ours(o.0)).collect()) }
fn asks(v: &Value) -> Vec<&str> { v.as_array().unwrap().iter().map(|x| x["q"].as_str().unwrap()).collect() }
fn user(q: &str) -> Value { json!({"role": "user", "content": q}) }

#[test]
fn a_question_of_the_file_gets_its_lesson_word_for_word() {
    let every = all();
    for f in ["on-chain", "pythia"] { let s = ours(f); let one = Deck::new(vec![s.clone()]); for l in &s.lessons { for q in std::iter::once(&l.q).chain(&l.also) { for d in [&one, &every] { let x = d.lay(&[user(q)], false).unwrap_or_else(|| panic!("nothing for {q}")); assert_eq!(x.word.as_ref(), Some(&l.a), "{q}") } } } }
}
#[test]
fn a_question_about_something_else_reaches_the_model_as_it_was_asked() {
    let (d, every) = (data(), all()); let mut n = 0;
    for v in [&d["skills"][0]["near"], &d["skills"][1]["near"], &d["traps"], &d["day"], &d["far"]] { for q in asks(v) { assert!(every.lay(&[user(q)], false).is_none(), "{q}: {:?}", every.look(q)[0]); n += 1 } } assert_eq!(n, 197);
    // written after everything was tuned: one of these sixty is taken for something it is not, "what is a block in a blockchain"
    let f = &d["fresh"]; let wrong: Vec<&str> = [&f["skills"][0]["near"], &f["skills"][1]["near"], &f["traps"]].into_iter().flat_map(asks).filter(|q| every.find(q).is_some()).collect(); assert!(wrong.len() <= 1, "{wrong:?}");
}
#[test]
fn a_question_in_other_words_finds_its_lesson_most_of_the_time() {
    let d: &'static Value = Box::leak(Box::new(data())); let every = all(); let hits = |v: &'static Value| -> (usize, usize, usize, Vec<&str>) { let (mut n, mut found, mut sure, mut wrong) = (0, 0, 0, vec![]); for x in v.as_array().unwrap() { n += 1; if let Some((l, fit)) = every.find(x["q"].as_str().unwrap()) { let is = |i: usize| every.skills[l[i].skill].lessons[l[i].lesson].q == x["of"].as_str().unwrap(); found += (0..l.len()).any(is) as usize; sure += (fit.all && is(0)) as usize; if fit.all && !is(0) { wrong.push(x["q"].as_str().unwrap()) } } } (n, found, sure, wrong) };
    for (v, least, sure) in [(&d["skills"][0]["again"], 36, 23), (&d["skills"][1]["again"], 36, 17), (&d["fresh"]["skills"][0]["again"], 23, 18), (&d["fresh"]["skills"][1]["again"], 20, 10)] { let h = hits(v); assert!(h.1 >= least && h.2 >= sure, "{h:?}"); assert!(h.3.is_empty(), "a lesson given word for word is the right one: {h:?}") }
}
#[test]
fn what_goes_further_than_the_lesson_is_left_to_the_model() {
    let (d, every) = (data(), all()); for q in asks(&d["beyond"]).into_iter().chain(asks(&d["fresh"]["beyond"])) { if let Some(x) = every.lay(&[user(q)], false) { assert!(x.word.is_none(), "{q}"); assert!(x.said.last().unwrap()["content"].as_str().unwrap().ends_with(q)) } }
}
#[test]
fn nobody_is_told_to_give_a_recovery_phrase_away() { let x = all().lay(&[user("Can I give my seed phrase to support if they ask?")], false).unwrap(); assert!(x.word.unwrap().contains("nobody honest will ever ask you for it")) }
#[test]
fn only_the_last_question_is_laid_out() {
    let d = all(); let talk = [user("What is slippage?"), json!({"role": "assistant", "content": "It is a difference."}), user("What is staking?")]; assert!(d.lay(&talk, false).is_none(), "a question that was answered is not given its lesson again"); assert!(d.lay(&talk[..2], false).is_none() && d.lay(&[], false).is_none() && Deck::new(vec![]).lay(&talk[..1], false).is_none());
    let mut more = talk.to_vec(); more[2] = user("What does an LP token stand for? Explain it with an example."); let x = d.lay(&more, false).unwrap(); assert_eq!(x.said[..2], more[..2]); assert_eq!(x.said.len(), 3);
    // told how to answer, asked again, or asked in another language: the words are the model's
    assert!(d.lay(&[user("What is slippage?")], true).unwrap().word.is_none()); assert!(d.lay(&[user("Qu'est-ce que le slippage ?")], false).is_none_or(|x| x.word.is_none()));
}
#[test]
fn the_line_under_an_answer_names_the_lesson_it_rests_on() {
    let d = all(); let q = "Where do developers get free test ether?"; let x = d.lay(&[user(q)], false).unwrap(); let s = d.source(&x.used, q, "They get small amounts of test coins from a faucet, to be used on a testnet."); assert_eq!((s["name"].as_str().unwrap(), s["lesson"]["q"].as_str().unwrap()), ("On-chain words", "What is a faucet in crypto?")); assert_eq!(Deck::line(&s), "From the skill On-chain words: What is a faucet in crypto?"); assert!(d.source(&x.used, q, "I do not know.").is_null());
}
#[test]
fn what_it_was_taught_comes_before_its_skills() {
    let tea = Skill { name: "Marlow".into(), by: String::new(), about: String::new(), sources: vec![], lessons: vec![pythia_core::skill::Lesson { q: "When does the Marlow Bakery open?".into(), a: "At eight.".into(), also: vec![] }], tests: vec![] }; let q = [user("When does my bakery open?")];
    assert!(Deck::new(vec![tea.clone()]).lay(&q, false).is_some()); let d = Deck::beside(vec![tea], vec![("When does my bakery open?".into(), "At half past six.".into())]); assert!(d.lay(&q, false).is_none()); assert!(d.lay(&[user("When does the Marlow Bakery open?")], false).unwrap().word.is_some());
}
#[test]
fn the_skills_of_an_ai_are_read_again_when_they_change() {
    let dir = std::env::temp_dir().join(format!("pythia-deck-{}", std::process::id())); std::fs::create_dir_all(&dir).unwrap(); assert_eq!(Deck::open(&dir).unwrap().skills.iter().map(|s| &s.name[..]).collect::<Vec<_>>(), ["Pythia handbook"], "one's own AI always has the handbook"); let mut b = Book::default(); b.add(ours("on-chain")); b.write(&dir).unwrap(); assert_eq!(Deck::open(&dir).unwrap().skills.len(), 2); b.add(ours("pythia")); b.write(&dir).unwrap(); assert_eq!(Deck::open(&dir).unwrap().skills.len(), 2, "the handbook is not there twice");
    // a visitor gets what was shared: nothing by itself, and not a skill that was added since
    let on = ["On-chain words".to_string()]; assert!(Deck::lent(&dir, &[]).is_none() && Deck::lent(&dir, &["Another".into()]).is_none()); let d = Deck::lent(&dir, &on).unwrap(); assert_eq!(d.skills.len(), 1); assert!(d.lay(&[user("What is slippage?")], false).is_some() && d.lay(&[user("What is Pythia?")], false).is_none()); assert_eq!(Deck::open(&dir).unwrap().skills.len(), 2); assert_eq!(b.clone().only(&on).skills.len(), 1);
    b.skills.clear(); b.write(&dir).unwrap(); assert_eq!(Deck::open(&dir).unwrap().skills.len(), 1); std::fs::remove_dir_all(dir).ok();
}
#[test]
fn a_question_that_asks_for_two_things_gets_both() {
    let d = all(); let get = |q: &str| { let x = d.lay(&[user(q)], false).unwrap_or_else(|| panic!("nothing for {q}")); let n: std::collections::BTreeSet<usize> = x.used.iter().map(|f| f.skill).collect(); (x, n.len()) };
    // one lesson in each of two skills, both word for word
    for q in ["What is a DEX, and what is Pythia written in?", "What is slippage and is Pythia free?", "What is a DAO? Who is Pyth?", "What is a multisig and how do I give my AI to a friend as a file?"] { let (x, skills) = get(q); assert_eq!(skills, 2, "{q}"); let w = x.word.clone().unwrap_or_else(|| panic!("{q}: {:?}", x.used)); for f in &x.used { assert!(w.contains(&d.skills[f.skill].lessons[f.lesson].a), "{q}") } let s = d.source(&x.used, q, &w); assert_eq!(s["also"].as_array().unwrap().len(), 1); assert!(Deck::line(&s).starts_with("From the skills "), "{}", Deck::line(&s)) }
    // two lessons of the same one
    let (x, n) = get("What is slippage and what is a DEX?"); assert_eq!((n, x.used.len()), (1, 2)); assert!(x.word.is_some());
    // one part that nobody taught: the model answers, with the lesson for the other
    let x = d.lay(&[user("What is slippage, what is Pythia written in, and who won the match last night?")], false).unwrap(); assert!(x.word.is_none()); assert_eq!(x.used.len(), 2, "{:?}", x.used);
    // "and" inside one question
    assert!(d.lay(&[user("What do salt and pepper do to a soup?")], false).is_none());
}
#[test]
fn what_the_handbook_does_not_say_is_not_made_up() {
    let d = all(); let q = [user("Who founded Pythia?")]; let x = d.lay(&q, false).unwrap(); assert!(x.word.is_none() && x.said[0]["content"].as_str().unwrap().contains("do not guess"));
    assert_eq!(d.lay_for(&q, false, true).unwrap().word.as_deref(), Some("I don't know: Pythia handbook does not say, and I will not guess."), "a small model gets the sentence itself");
    assert!(d.lay(&[user("Who was the Pythia of Delphi?")], false).is_none(), "another Pythia is left to the model");
}

#[test]
fn what_it_was_taught_is_not_unknown() {
    let s = all().skills.clone(); let q = [user("When does the Pythia office open?")];
    assert!(Deck::new(s.clone()).lay_for(&q, false, true).is_some_and(|x| x.word.is_some()), "untaught, a small model says the handbook does not say");
    let d = Deck::beside(s, vec![("When does the Pythia office open?".into(), "At nine.".into())]);
    assert!(d.lay_for(&q, false, true).is_none(), "taught in a chat, the model gives its own answer");
}

