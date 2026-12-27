//! Two things that read tokens one after the other: the watch, which looks at every new launch of Pons and
//! calls the user for the ones they would keep, and the deck, old tokens shown as they stood an hour after
//! their launch, to learn the user's eye and to see what became of them.
use crate::{chain::{self, Net}, judge::Desk, Res};
use serde_json::{json, Value as J};
use std::{collections::VecDeque, fs, path::{Path, PathBuf}};

/// About seven blocks a second.
pub const HOUR: u64 = 25_200;
/// A launch is read five minutes after it happened: before that there is nothing to see but the first buys.
const WAIT: u64 = 2_100;

/// `next` is the first block not looked at yet; `queue` holds the launches that are still too young.
#[derive(Default, Debug)]
pub struct Watch { next: u64, queue: VecDeque<(String, u64)>, pub read: usize, pub called: usize, pub missed: usize }
impl Watch {
    /// Look at what is new, and read at most one token. The report comes back when the user should see it.
    /// Returns false when there was nothing to read, so that the caller can rest.
    pub fn step(&mut self, net: &dyn Net, desk: &Desk, found: &mut dyn FnMut(J)) -> Res<bool> {
        let head = chain::now(net)?; if self.next == 0 { self.next = head.saturating_sub(HOUR / 4) } // a quarter of an hour back, not the whole past
        if head >= self.next { self.queue.extend(chain::launches(net, self.next, head)?); self.next = head + 1 } while self.queue.len() > 60 { self.queue.pop_front(); self.missed += 1 }
        let Some((token, _)) = self.queue.front().cloned().filter(|q| q.1 + WAIT <= head) else { return Ok(false) }; self.queue.pop_front();
        match chain::check(net, &token, &desk.rules, &mut |_| {}) { Ok(r) => { self.read += 1; if desk.wants(&r) { self.called += 1; found(desk.file(&r)) } } Err(_) => self.missed += 1 } Ok(true)
    }
    pub fn waiting(&self) -> usize { self.queue.len() }
}

/// Old tokens to swipe through. Each card is a report an hour after the token left the launch curve.
pub struct Deck { file: PathBuf, pub cards: Vec<J> }
pub const CARDS: usize = 24;
impl Deck {
    pub fn open(dir: &Path) -> Deck { let file = dir.join("deck.json"); let cards = fs::read_to_string(&file).ok().and_then(|s| serde_json::from_str::<J>(&s).ok()).and_then(|j| j["cards"].as_array().cloned()).unwrap_or_default(); Deck { file, cards } }
    fn save(&self) { if let Some(d) = self.file.parent() { fs::create_dir_all(d).ok(); } fs::write(&self.file, json!({"cards": self.cards}).to_string()).ok(); }
    /// Choose tokens that left the curve between three and forty-five days ago, spread over those days.
    pub fn choose(net: &dyn Net, seed: u64) -> Res<Vec<(String, u64)>> { let head = chain::now(net)?; let all = chain::graduates(net, head.saturating_sub(45 * 24 * HOUR), head.saturating_sub(3 * 24 * HOUR))?; if all.is_empty() { return Err("No token left the launch curve in those days".into()) } let n = CARDS.min(all.len()); let gap = all.len() / n; Ok((0..n).map(|i| all[(i * gap + (seed as usize).wrapping_mul(i * 2 + 7) % gap.max(1)) % all.len()].clone()).collect()) }
    /// Read one card: as the token stood an hour in, and what its price did since. Its name stays out of sight until the end.
    pub fn read(net: &dyn Net, desk: &Desk, token: &str, at: u64) -> Res<J> {
        let r = chain::check_at(net, token, &desk.rules, Some(at + HOUR), &mut |_| {})?; if r.facts["holders"].is_null() || r.facts["values"]["liquidity"].is_null() { return Err("not enough to judge".into()) }
        let after = chain::since(net, &r.facts)?; let mut j = r.to_json(); j["after"] = json!(after); j["keep"] = J::Null; Ok(j)
    }
    pub fn add(&mut self, card: J) { self.cards.push(card); self.save()
    }
    /// The user's call on a card. It teaches the desk like any other call.
    pub fn call(&mut self, desk: &mut Desk, i: usize, keep: bool, why: &str) -> Res<()> { let c = self.cards.get_mut(i).ok_or("no such card")?; let g = desk.guess(&c["facts"]).and_then(|g| g.keep); desk.call(c, Some(keep), why)?; c["keep"] = json!(keep); c["guessed"] = json!(g); self.save(); Ok(()) }
    /// What became of the ones they kept and the ones they passed on.
    pub fn ending(&self) -> J {
        let side = |k: bool| { let mut v: Vec<f64> = self.cards.iter().filter(|c| c["keep"] == k).filter_map(|c| c["after"].as_f64()).collect(); v.sort_by(f64::total_cmp); json!({"n": self.cards.iter().filter(|c| c["keep"] == k).count(), "middle": if v.is_empty() { J::Null } else { json!(if v.len() % 2 == 1 { v[v.len() / 2] } else { (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2.0 }) }, "fell": v.iter().filter(|x| **x < 0.2).count(), "up": v.iter().filter(|x| **x >= 1.0).count()}) };
        let told: Vec<&J> = self.cards.iter().filter(|c| c["guessed"].is_boolean()).collect(); json!({"guessed": told.iter().filter(|c| c["guessed"] == c["keep"]).count(), "guessed_of": told.len(), "kept": side(true), "passed": side(false), "left": self.cards.iter().filter(|c| c["keep"].is_null()).count()})
    }
    pub fn clear(&mut self) { self.cards.clear(); fs::remove_file(&self.file).ok(); }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_deck_remembers_and_teaches() {
        let dir = std::env::temp_dir().join(format!("pythia-deck-{}", std::process::id())); fs::remove_dir_all(&dir).ok(); let mut desk = Desk::open(&dir); let mut d = Deck::open(&dir);
        for (i, a) in [0.05, 2.0, 0.5, 0.1].iter().enumerate() { d.cards.push(json!({"address": format!("0x{i:040x}"), "name": "T", "symbol": "T", "facts": {"holders": 90, "values": {"launch": i as f64 * 4.0}}, "after": a, "keep": null})) } d.save();
        d.call(&mut desk, 0, false, "").unwrap(); d.call(&mut desk, 1, true, "").unwrap(); d.call(&mut desk, 2, true, "").unwrap(); assert!(d.call(&mut desk, 9, true, "").is_err()); assert_eq!(desk.calls.len(), 3);
        let e = Deck::open(&dir).ending(); assert_eq!((e["kept"]["n"].as_u64(), e["kept"]["middle"].as_f64(), e["kept"]["up"].as_u64(), e["passed"]["fell"].as_u64(), e["left"].as_u64()), (Some(2), Some(1.25), Some(1), Some(1), Some(1))); d.clear(); assert!(Deck::open(&dir).cards.is_empty()); fs::remove_dir_all(&dir).ok();
    }
}
