//! Who is on the network, for the command line and the app: listens on every relay we know, and asks who is there.
use crate::{hex, network::{self, Board}, now, random, relay, seal::Key, Res};
use serde_json::Value;
use std::{sync::{atomic::{AtomicBool, Ordering::SeqCst}, mpsc::channel, Arc, Mutex}, time::Duration};

pub struct Watch { board: Arc<Mutex<Board>>, up: Vec<Arc<AtomicBool>>, stop: Arc<AtomicBool> }
impl Watch {
    pub fn start(relays: &[String]) -> Res<Watch> {
        let board: Arc<Mutex<Board>> = Arc::default(); let stop: Arc<AtomicBool> = Arc::default(); let me = Key::new(&random())?; let mut up = vec![];
        for url in relays {
            let (a, b) = channel(); let u: Arc<AtomicBool> = Arc::default(); let (url, board, s, u2) = (url.clone(), board.clone(), stop.clone(), u.clone());
            std::thread::spawn(move || relay::run(url, hex(&network::news()), None, b, s, u2, |e| { board.lock().unwrap_or_else(|e| e.into_inner()).hear(&e, now()); }));
            // each time the line opens, ask who is there
            let (s, u2, me) = (stop.clone(), u.clone(), me.clone()); std::thread::spawn(move || { let mut was = false; while !s.load(SeqCst) { let is = u2.load(SeqCst); if is && !was { if let Ok(e) = me.sign(&network::call(), "", now(), &random()) { let _ = a.send(e); } } was = is; std::thread::sleep(Duration::from_millis(50)); } }); up.push(u);
        }
        Ok(Watch { board, up, stop })
    }
    /// Who has been heard, as `Board::list` gives it, and how many relays are listening.
    pub fn list(&self) -> (Vec<Value>, usize) { (self.board.lock().unwrap_or_else(|e| e.into_inner()).list(now()), self.up.iter().filter(|u| u.load(SeqCst)).count()) }
}
impl Drop for Watch { fn drop(&mut self) { self.stop.store(true, SeqCst) } }
