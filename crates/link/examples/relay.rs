//! A relay on this computer, for tests: `cargo run -p pythia-link --features net --example relay 7001 7002`.
use serde_json::{json, Value};
use std::{net::TcpListener, sync::{mpsc::{channel, Sender}, Arc, Mutex}, time::Duration};
use tungstenite::Message;

/// Hands each event to whoever asked for that address, and keeps nothing.
fn relay(port: u16) {
    let l = TcpListener::bind(("127.0.0.1", port)).unwrap(); let subs: Arc<Mutex<Vec<(String, Sender<Value>)>>> = Arc::default();
    for s in l.incoming() {
        let (Ok(s), subs) = (s, subs.clone()) else { continue };
        std::thread::spawn(move || {
            let Ok(mut w) = tungstenite::accept(s) else { return }; w.get_ref().set_read_timeout(Some(Duration::from_millis(5))).unwrap(); let (tx, rx) = channel::<Value>();
            loop {
                while let Ok(v) = rx.try_recv() { if w.send(Message::text(json!(["EVENT", "p", v]).to_string())).is_err() { return } }
                match w.read() { Ok(Message::Text(t)) => { let v: Value = serde_json::from_str(t.as_str()).unwrap_or_default();
                        if v[0] == "REQ" { subs.lock().unwrap().push((v[2]["#p"][0].as_str().unwrap_or("").into(), tx.clone())); if w.send(Message::text(json!(["EOSE", "p"]).to_string())).is_err() { return } }
                        else if v[0] == "EVENT" { let to = v[1]["tags"][0][1].as_str().unwrap_or("").to_string(); subs.lock().unwrap().retain(|(p, tx)| *p != to || tx.send(v[1].clone()).is_ok()); } }
                    Err(tungstenite::Error::Io(e)) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {} Ok(_) => {} Err(_) => return }
            }
        });
    }
}
fn main() { let t: Vec<_> = std::env::args().skip(1).map(|p| std::thread::spawn(move || relay(p.parse().expect("a port")))).collect(); println!("ready"); for t in t { t.join().ok(); } }
