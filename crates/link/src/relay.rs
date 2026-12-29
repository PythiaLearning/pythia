//! One connection to one relay, kept up by its own thread: it reconnects on its own and says what arrives.
use crate::seal::{Event, KIND, DRIFT};
use serde_json::{json, Value};
use std::{collections::VecDeque, io::ErrorKind, net::{TcpStream, ToSocketAddrs}, sync::{atomic::{AtomicBool, Ordering::SeqCst}, mpsc::{Receiver, TryRecvError}, Arc}, time::{Duration, Instant}};
use tungstenite::{client::IntoClientRequest, stream::MaybeTlsStream, Error, Message, WebSocket};

type Ws = WebSocket<MaybeTlsStream<TcpStream>>;
/// Nothing a relay sends us is longer than one of our own messages in its envelope.
const FRAME: usize = 128 << 10;

fn connect(url: &str) -> Result<Ws, String> {
    let r = url.into_client_request().map_err(|e| e.to_string())?; let host = r.uri().host().ok_or("no host")?.to_string(); let port = r.uri().port_u16().unwrap_or(if url.starts_with("wss:") { 443 } else { 80 });
    let mut last = "no address".to_string();
    for a in (host.as_str(), port).to_socket_addrs().map_err(|e| e.to_string())? {
        match TcpStream::connect_timeout(&a, Duration::from_secs(6)) {
            Ok(s) => {
                s.set_nodelay(true).ok(); s.set_read_timeout(Some(Duration::from_secs(8))).ok(); s.set_write_timeout(Some(Duration::from_secs(8))).ok();
                let conf = tungstenite::protocol::WebSocketConfig::default().max_message_size(Some(FRAME)).max_frame_size(Some(FRAME));
                return tungstenite::client_tls_with_config(r, s, Some(conf), None).map(|x| x.0).map_err(|e| e.to_string());
            }
            Err(e) => last = e.to_string(),
        }
    }
    Err(last)
}
fn tcp(w: &Ws) -> Option<&TcpStream> { match w.get_ref() { MaybeTlsStream::Plain(s) => Some(s), MaybeTlsStream::Rustls(s) => Some(&s.sock), _ => None } }

/// Listens for what is addressed to `me` and sends what comes through `out`, until `stop`. While `also.1` is on,
/// what is addressed to `also.0` is heard too.
pub fn run(url: String, me: String, also: Option<(String, Arc<AtomicBool>)>, out: Receiver<Value>, stop: Arc<AtomicBool>, up: Arc<AtomicBool>, mut on: impl FnMut(Event)) {
    let mut wait = 1u64; let nap = |s: f64| { let t = Instant::now(); while t.elapsed().as_secs_f64() < s && !stop.load(SeqCst) { std::thread::sleep(Duration::from_millis(50)) } };
    // a message that was on its way when the line dropped goes out again on the next one
    let mut queue: VecDeque<Value> = VecDeque::new();
    while !stop.load(SeqCst) {
        let Ok(mut w) = connect(&url) else { queue.clear(); while out.try_recv().is_ok() {} nap(wait as f64); wait = (wait * 2).min(60); continue };
        if let Some(s) = tcp(&w) { s.set_read_timeout(Some(Duration::from_millis(60))).ok(); }
        let sub = json!(["REQ", "p", {"kinds": [KIND], "#p": [me], "since": crate::now().saturating_sub(DRIFT)}]).to_string();
        if w.send(Message::text(sub)).is_err() { nap(wait as f64); continue }
        let (mut ping, mut heard, born) = (Instant::now(), Instant::now(), Instant::now()); let (mut open, mut wide) = (false, false);
        'line: loop {
            if stop.load(SeqCst) && queue.is_empty() { while let Ok(v) = out.try_recv() { let _ = w.send(Message::text(json!(["EVENT", v]).to_string())); } break }
            loop { match out.try_recv() { Ok(v) => queue.push_back(v), Err(TryRecvError::Empty) => break, Err(TryRecvError::Disconnected) => { if queue.is_empty() && stop.load(SeqCst) { break 'line } break } } }
            while let Some(v) = queue.front() { if w.send(Message::text(json!(["EVENT", v]).to_string())).is_err() { break 'line } queue.pop_front(); }
            if let Some((to, w2)) = also.as_ref().filter(|a| open && a.1.load(SeqCst) != wide) { wide = w2.load(SeqCst); let m = if wide { json!(["REQ", "c", {"kinds": [KIND], "#p": [to], "since": crate::now().saturating_sub(5)}]) } else { json!(["CLOSE", "c"]) }; if w.send(Message::text(m.to_string())).is_err() { break } }
            if ping.elapsed().as_secs() >= 25 { ping = Instant::now(); if w.send(Message::Ping(vec![].into())).is_err() { break } }
            if heard.elapsed().as_secs() >= 80 { break }
            match w.read() {
                Ok(m) => { heard = Instant::now();
                    match m { Message::Text(t) => { let Ok(v) = serde_json::from_str::<Value>(t.as_str()) else { continue };
                        match v[0].as_str() { Some("EVENT") => if let Ok(e) = Event::read(&v[2]) { on(e) },
                            Some("EOSE") if !open => { open = true; up.store(true, SeqCst) } Some("CLOSED") if v[1] != "c" => break, _ => {} } }
                        Message::Close(_) => break, _ => {} } }
                Err(Error::Io(e)) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                Err(_) => break,
            }
        }
        // the last words are heard before the line is cut: a socket closed on something unread takes them with it
        if stop.load(SeqCst) { let _ = w.close(None); let t = Instant::now(); while t.elapsed() < Duration::from_millis(900) { match w.read() { Err(Error::Io(e)) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {} Ok(_) => {} Err(_) => break } } }
        up.store(false, SeqCst); if born.elapsed().as_secs() > 60 { wait = 1 } nap(wait as f64 * 0.5); wait = (wait * 2).min(60);
    }
}
