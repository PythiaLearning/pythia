//! Which lessons are found for a question, without a model. What the answers become is measured by `crates/gpu/examples/skills.rs`, on the
//! same questions.
use pythia_core::skill::{Book, Skill, OURS};
use pythia_read::skill::{explains, Deck, How};
use serde_json::{json, Value};

fn data() -> Value { serde_json::from_str(include_str!("../../../tests/data/skills.json")).unwrap() }
fn ours(f: &str) -> Skill { Skill::read(OURS.iter().find(|o| o.0.starts_with(f)).unwrap().1.replace('\r', "").as_bytes()).unwrap() }
fn all() -> Deck { Deck::new(OURS.iter().map(|o| ours(o.0)).collect()) }
fn asks(v: &Value) -> Vec<&str> { v.as_array().unwrap().iter().map(|x| x["q"].as_str().unwrap()).collect() }
fn user(q: &str) -> Value { json!({"role": "user", "content": q}) }
const PLAIN: How = How { own: false, manner: false };

#[test]
fn a_question_of_the_file_gets_its_lesson_word_for_word() {
    let every = all();
    for f in ["on-chain", "pythia"] { let s = ours(f); let one = Deck::new(vec![s.clone()]); for l in &s.lessons { for q in std::iter::once(&l.q).chain(&l.also) { for d in [&one, &every] { let x = d.lay(&[user(q)], PLAIN).unwrap_or_else(|| panic!("nothing for {q}")); assert_eq!(x.word.as_ref(), Some(&l.a), "{q}") } } } }
}
#[test]
fn a_question_about_something_else_reaches_the_model_as_it_was_asked() {
    let (d, every) = (data(), all()); let mut n = 0;
    for v in [&d["skills"][0]["near"], &d["skills"][1]["near"], &d["traps"], &d["day"], &d["manner"]] { for q in asks(v) { assert!(every.lay(&[user(q)], PLAIN).is_none(), "{q}: {:?}", every.look(q)[0]); n += 1 } } assert_eq!(n, 197);
    // written after everything was tuned: one of these sixty is taken for something it is not, "what is a block in a blockchain"
    let f = &d["fresh"]; let wrong: Vec<&str> = [&f["skills"][0]["near"], &f["skills"][1]["near"], &f["traps"]].into_iter().flat_map(asks).filter(|q| every.find(q).is_some()).collect(); assert!(wrong.len() <= 1, "{wrong:?}");
}
#[test]
fn a_question_in_other_words_finds_its_lesson_most_of_the_time() {
    let d = data(); let every = all(); let hits = |v: &Value| -> (usize, usize, usize, usize) { let (mut n, mut found, mut sure, mut wrong) = (0, 0, 0, 0); for x in v.as_array().unwrap() { n += 1; if let Some((l, fit)) = every.find(x["q"].as_str().unwrap()) { let is = |i: usize| every.skills[l[i].skill].lessons[l[i].lesson].q == x["of"].as_str().unwrap(); found += (0..l.len()).any(is) as usize; sure += (fit.all && is(0)) as usize; wrong += (fit.all && !is(0)) as usize } } (n, found, sure, wrong) };
    for (v, least, sure) in [(&d["skills"][0]["again"], 36, 22), (&d["skills"][1]["again"], 36, 15), (&d["fresh"]["skills"][0]["again"], 23, 18), (&d["fresh"]["skills"][1]["again"], 20, 10)] { let h = hits(v); assert!(h.1 >= least && h.2 >= sure, "{h:?}"); assert_eq!(h.3, 0, "a lesson given word for word is the right one") }
}
#[test]
fn what_goes_further_than_the_lesson_is_left_to_the_model() {
    let (d, every) = (data(), all()); for q in asks(&d["beyond"]).into_iter().chain(asks(&d["fresh"]["beyond"])) { if let Some(x) = every.lay(&[user(q)], PLAIN) { assert!(x.word.is_none(), "{q}"); assert!(x.said.last().unwrap()["content"].as_str().unwrap().ends_with(q)) } }
}
#[test]
fn nobody_is_told_to_give_a_recovery_phrase_away() { let x = all().lay(&[user("Can I give my seed phrase to support if they ask?")], PLAIN).unwrap(); assert!(x.word.unwrap().contains("nobody honest will ever ask you for it")) }
#[test]
fn only_the_last_question_is_laid_out() {
    let d = all(); let talk = [user("What is slippage?"), json!({"role": "assistant", "content": "It is a difference."}), user("What is staking?")]; assert!(d.lay(&talk, PLAIN).is_none(), "a question that was answered is not given its lesson again"); assert!(d.lay(&talk[..2], PLAIN).is_none() && d.lay(&[], PLAIN).is_none() && Deck::new(vec![]).lay(&talk[..1], PLAIN).is_none());
    let mut more = talk.to_vec(); more[2] = user("What does an LP token stand for? Explain it with an example."); let x = d.lay(&more, PLAIN).unwrap(); assert_eq!(x.said[..2], more[..2]); assert_eq!(x.said.len(), 3);
    // told how to answer, asked again, or asked in another language: the words are the model's
    assert!(d.lay(&[user("What is slippage?")], How { own: true, manner: false }).unwrap().word.is_none()); assert!(d.lay(&[user("Qu'est-ce que le slippage ?")], PLAIN).is_none_or(|x| x.word.is_none()));
}
#[test]
fn a_manner_is_shown_when_something_is_to_be_explained() {
    let d = Deck::new(vec![ours("patient")]); let on = How { own: false, manner: true }; let x = d.lay(&[user("What is a volcano?")], on).unwrap(); assert_eq!((x.said.len(), x.word.is_none()), (7, true)); assert!(x.said[6]["content"].as_str().unwrap().starts_with("What is a volcano?")); assert_eq!(d.source(&x.used, "What is a volcano?", "Think of a pot.")["manner"], true);
    assert!(d.lay(&[user("What is a volcano?")], PLAIN).is_none(), "a very small model does not take it"); let x = d.lay(&[user("Explain how a rainbow forms.")], on).unwrap(); assert!(x.said[5]["content"].as_str().unwrap().contains("rain"), "the lesson that is asked is the closest example");
    for q in asks(&data()["manner"]) { assert!(explains(q), "{q}") } for q in asks(&data()["day"]) { assert!(!explains(q), "{q}") } for q in ["Pourquoi le ciel est-il bleu ?", "Warum ist der Himmel blau?", "Explícame la inflación"] { assert!(explains(q), "{q}") } for q in ["Write a story about a dog", "How do I make bread?", "What is your name?", "What is 7 plus 5?"] { assert!(!explains(q), "{q}") }
}
#[test]
fn the_line_under_an_answer_names_the_lesson_it_rests_on() {
    let d = all(); let q = "Where do developers get free test ether?"; let x = d.lay(&[user(q)], PLAIN).unwrap(); let s = d.source(&x.used, q, "They get small amounts of test coins from a faucet, to be used on a testnet."); assert_eq!((s["name"].as_str().unwrap(), s["lessons"][0]["q"].as_str().unwrap()), ("On-chain words", "What is a faucet in crypto?")); assert_eq!(Deck::line(&s), "From the skill On-chain words: What is a faucet in crypto?"); assert!(d.source(&x.used, q, "I do not know.").is_null());
}
#[test]
fn the_skills_of_an_ai_are_read_again_when_they_change() {
    let dir = std::env::temp_dir().join(format!("pythia-deck-{}", std::process::id())); std::fs::create_dir_all(&dir).unwrap(); assert!(Deck::open(&dir).is_none()); let mut b = Book::default(); b.add(ours("on-chain")); b.write(&dir).unwrap(); assert_eq!(Deck::open(&dir).unwrap().skills.len(), 1); b.add(ours("pythia")); b.write(&dir).unwrap(); assert_eq!(Deck::open(&dir).unwrap().skills.len(), 2); b.skills.clear(); b.write(&dir).unwrap(); assert!(Deck::open(&dir).is_none()); std::fs::remove_dir_all(dir).ok();
}
