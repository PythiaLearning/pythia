//! `pythia serve`: your model behind the API most apps already speak (OpenAI's chat completions),
//! on your own machine. Plain HTTP on the standard library, one request at a time.
//! It listens on this computer only unless --host says otherwise, and refuses requests that arrive
//! under another host name, so a web page cannot reach it through a rebound domain.
use pythia_core::{chat::ChatTemplate, generate::Sampler, tokenizer::Tokenizer};
use serde_json::{json, Value as J};
use pythia_link::pay::{lock, No, Pay};
use std::{io::{BufRead, BufReader, Read, Write}, net::{IpAddr, TcpListener, TcpStream}, sync::{Arc, Mutex}, time::{Duration, SystemTime, UNIX_EPOCH}};

pub struct Server<'a> { pub name: String, pub tok: &'a Tokenizer, pub tpl: Option<ChatTemplate>, pub eos: Vec<u32>, pub max_pos: usize, /** see `Model::held_back` */ pub held: f32, pub key: Option<String>, pub cors: bool, pub local: bool, pub pay: Option<Arc<Mutex<Pay>>> }
/// prompt tokens, most new tokens, sampler, seed, stop tokens, called for each token
pub type Gen<'g> = dyn FnMut(&[u32], usize, &Sampler, u64, &[u32], &mut dyn FnMut(u32) -> bool) -> Vec<u32> + 'g;

struct Req { method: String, path: String, host: String, auth: String, via: String, json: bool, body: Vec<u8> }

const MAX_BODY: usize = 8 << 20;

fn read_req(s: &TcpStream) -> Option<Req> {
    let mut r = BufReader::new(s.take(MAX_BODY as u64 + 65536)); let mut l = String::new(); r.read_line(&mut l).ok()?;
    let mut p = l.split_whitespace(); let (method, path) = (p.next()?.to_string(), p.next()?.split('?').next()?.to_string());
    let mut q = Req { method, path, host: String::new(), auth: String::new(), via: String::new(), json: false, body: vec![] }; let mut n = 0usize;
    loop {
        let mut h = String::new(); if r.read_line(&mut h).ok()? == 0 { return None } let h = h.trim_end(); if h.is_empty() { break }
        let Some((k, v)) = h.split_once(':') else { continue }; let v = v.trim();
        match k.to_ascii_lowercase().as_str() { "content-length" => n = v.parse().ok()?, "host" => q.host = v.to_string(), "authorization" => q.auth = v.to_string(), "x-forwarded-for" => q.via = v.to_string(),
            "content-type" => q.json = v.to_ascii_lowercase().starts_with("application/json"), _ => {} }
    }
    if n > MAX_BODY { return None } q.body = vec![0; n]; r.read_exact(&mut q.body).ok()?; Some(q)
}

fn is_local(host: &str) -> bool {
    let h = if let Some(e) = host.find(']') { &host[..=e] } else { host.rsplit_once(':').map_or(host, |x| x.0) };
    ["localhost", "127.0.0.1", "[::1]"].contains(&h.to_ascii_lowercase().as_str())
}
/// Who is asking, to count invoices. Behind a tunnel or a proxy on this machine every request comes
/// from here, so the address it adds last is used; anything before it is only what the visitor claims.
/// Empty when there is no telling. An IPv6 visitor owns a whole /64, which counts as one.
fn client(peer: Option<IpAddr>, via: &str) -> String {
    let ip = match peer { Some(i) if !i.to_canonical().is_loopback() => Some(i), _ => via.rsplit(',').next().and_then(|x| x.trim().parse().ok()) };
    match ip.map(|i| i.to_canonical()) { Some(IpAddr::V6(i)) => i.segments()[..4].iter().map(|x| format!("{x:x}:")).collect(), Some(i) => i.to_string(), None => String::new() }
}
fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) }

/// Text of the tokens so far, up to a stop string, without a half-decoded last character.
fn visible(tok: &Tokenizer, ids: &[u32], stops: &[String]) -> (String, bool) {
    let t = tok.decode(ids, true);
    match stops.iter().filter_map(|s| t.find(s.as_str())).min() { Some(i) => (t[..i].to_string(), true), None => (t.trim_end_matches('\u{FFFD}').to_string(), false) }
}
/// Length that is safe to stream: a stop string may have started at the end.
fn safe_len(t: &str, stops: &[String]) -> usize {
    let mut n = t.len();
    for s in stops { for k in (1..s.len()).rev().filter(|&k| s.is_char_boundary(k)) { if t.ends_with(&s[..k]) { n = n.min(t.len() - k); break } } }
    n
}

impl Server<'_> {
    fn head(&self, code: &str, kind: &str) -> String {
        format!("HTTP/1.1 {code}\r\nContent-Type: {kind}\r\nConnection: close\r\nCache-Control: no-store\r\n{}", if self.cors { "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: authorization, content-type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n" } else { "" })
    }
    fn send(&self, s: &mut TcpStream, code: &str, v: &J) { let b = v.to_string(); let _ = write!(s, "{}Content-Length: {}\r\n\r\n{b}", self.head(code, "application/json"), b.len()); }
    fn fail(&self, s: &mut TcpStream, code: &str, m: &str) { self.send(s, code, &json!({"error": {"message": m, "type": "invalid_request_error"}})) }

    pub fn run(&self, l: TcpListener, gen: &mut Gen) {
        for s in l.incoming() {
            let Ok(mut s) = s else { continue };
            s.set_read_timeout(Some(Duration::from_secs(10))).ok(); s.set_write_timeout(Some(Duration::from_secs(30))).ok(); s.set_nodelay(true).ok();
            match read_req(&s) { Some(q) => self.route(&mut s, &q, gen), None => self.fail(&mut s, "400 Bad Request", "unreadable request") }
        }
    }
    fn route(&self, s: &mut TcpStream, q: &Req, gen: &mut Gen) {
        if self.local && !is_local(&q.host) { return self.fail(s, "403 Forbidden", "this server only answers to localhost; start it with --host or --public to open it") }
        if q.method == "OPTIONS" { let _ = write!(s, "{}Content-Length: 0\r\n\r\n", self.head("204 No Content", "text/plain")); return }
        if q.path == "/" && q.method == "GET" { let b = include_str!("serve.html").replace("__MODEL__", &self.name.replace(['<', '&', '"'], "")); let _ = write!(s, "{}Content-Length: {}\r\n\r\n{b}", self.head("200 OK", "text/html; charset=utf-8"), b.len()); return }
        let bearer = q.auth.strip_prefix("Bearer ").unwrap_or("");
        // paid answers: the author's own --api-key is free, everyone else needs a key with answers on it
        let mut buyer = None;
        if let Some(p) = self.pay.as_ref().filter(|_| self.key.as_deref() != Some(bearer)) {
            match (q.method.as_str(), q.path.as_str()) {
                ("GET", "/v1/pay") => { let t = lock(p).terms(); return self.send(s, "200 OK", &t) }
                ("POST", "/v1/pay") => {
                    if !q.json { return self.fail(s, "415 Unsupported Media Type", "send Content-Type: application/json") }
                    let n = serde_json::from_slice::<J>(&q.body).ok().and_then(|v| v["answers"].as_u64()).unwrap_or(0);
                    let who = client(s.peer_addr().ok().map(|a| a.ip()), &q.via); let r = lock(p).invoice(n, &who);
                    return match r { Ok(v) => self.send(s, "200 OK", &v), Err(No::Bad(e)) => self.fail(s, "400 Bad Request", &e), Err(No::Many(e)) => self.fail(s, "429 Too Many Requests", &e), Err(No::Down(e)) => self.fail(s, "503 Service Unavailable", &e) }
                }
                ("GET", "/v1/pay/status") => { let r = lock(p).status(bearer); return match r {
                    Ok(Some((paid, left))) => self.send(s, "200 OK", &json!({"paid": paid, "answers_left": left})), Ok(None) => self.fail(s, "404 Not Found", "unknown key"),
                    Err(_) => self.fail(s, "503 Service Unavailable", "the chain cannot be read right now; your payment is safe, try again") } }
                ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => { let (r, price, terms) = { let p = lock(p); (p.status(bearer), p.price_text(), p.terms()) }; match r {
                    Ok(Some((true, n))) if n > 0 => buyer = Some(bearer),
                    Err(_) => return self.fail(s, "503 Service Unavailable", "the chain cannot be read right now; try again"),
                    r => { let why = match r { Ok(Some((false, _))) => "this key is not paid yet", Ok(Some(_)) => "no answers left on this key", _ => "each answer is paid" };
                        return self.send(s, "402 Payment Required", &json!({"error": {"message": format!("{why}: POST /v1/pay with {{\"answers\": 10}} for a key and the amount to send ({price} each)"), "type": "payment_required"}, "pay": terms})) }
                } }
                _ => {}
            }
        } else if let Some(k) = self.key.as_ref().filter(|_| self.pay.is_none()) { if q.auth.strip_prefix("Bearer ") != Some(k.as_str()) { return self.fail(s, "401 Unauthorized", "wrong or missing API key") } }
        match (q.method.as_str(), q.path.as_str()) {
            ("GET", "/v1/models") => self.send(s, "200 OK", &json!({"object": "list", "data": [{"id": self.name, "object": "model", "created": now(), "owned_by": "you"}]})),
            ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
                if !q.json { return self.fail(s, "415 Unsupported Media Type", "send Content-Type: application/json") }
                if let Err(e) = self.complete(s, q, gen, buyer) { self.fail(s, "400 Bad Request", &e) }
            }
            _ => self.fail(s, "404 Not Found", "unknown path; this server has /v1/models, /v1/chat/completions and /v1/completions"),
        }
    }
    fn complete(&self, s: &mut TcpStream, q: &Req, gen: &mut Gen, buyer: Option<&str>) -> Result<(), String> {
        let v: J = serde_json::from_slice(&q.body).map_err(|e| format!("the body is not JSON: {e}"))?;
        let chat = q.path.ends_with("chat/completions");
        let (ids, stop) = if chat {
            let t = self.tpl.as_ref().ok_or("this model has no chat template; use /v1/completions, or an Instruct model")?;
            let mut msgs = v["messages"].as_array().filter(|m| !m.is_empty()).ok_or("\"messages\" is missing")?.clone();
            // some clients send content as a list of parts
            for m in &mut msgs { if let Some(p) = m["content"].as_array() { if p.iter().any(|x| x["type"] != "text") { return Err("this model reads text only".into()) } let t: Vec<&str> = p.iter().filter_map(|x| x["text"].as_str()).collect(); m["content"] = json!(t.join("\n")) } }
            let tools = v.get("tools").filter(|t| t.as_array().map_or(false, |a| !a.is_empty()));
            (self.tok.encode(&t.render(&J::Array(msgs), tools, true)?, false), t.stop_tokens(self.tok, &self.eos))
        } else { (self.tok.encode(v["prompt"].as_str().ok_or("\"prompt\" must be text")?, true), self.eos.clone()) };
        if ids.is_empty() { return Err("the prompt is empty".into()) }
        let room = self.max_pos.saturating_sub(ids.len() + 1); if room == 0 { return Err(format!("the prompt is {} tokens and this model holds {}", ids.len(), self.max_pos)) }
        let max = v["max_tokens"].as_u64().or(v["max_completion_tokens"].as_u64()).unwrap_or(512).max(1) as usize; let max = max.min(room);
        let stops: Vec<String> = match &v["stop"] { J::String(x) => vec![x.clone()], J::Array(a) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(), _ => vec![] }.into_iter().filter(|x| !x.is_empty()).collect();
        let sm = Sampler { temperature: v["temperature"].as_f64().unwrap_or(0.7) as f32, top_k: v["top_k"].as_u64().unwrap_or(50) as usize, top_p: v["top_p"].as_f64().unwrap_or(0.95) as f32, repeat_penalty: v["repeat_penalty"].as_f64().map_or(self.held, |x| x as f32) };
        let seed = v["seed"].as_u64().unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.subsec_nanos() as u64));
        let (id, t0) = (format!("{}-{:x}{seed:x}", if chat { "chatcmpl" } else { "cmpl" }, now()), now()); let stream = v["stream"].as_bool().unwrap_or(false);
        let part = |delta: J, fin: J| if chat { json!({"id": id, "object": "chat.completion.chunk", "created": t0, "model": self.name, "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}) }
            else { json!({"id": id, "object": "text_completion", "created": t0, "model": self.name, "choices": [{"index": 0, "text": delta["content"].as_str().unwrap_or(""), "finish_reason": fin}]}) };
        // charged once the request is known to be good, before the model starts
        if let (Some(p), Some(k)) = (&self.pay, buyer) { lock(p).take(k)?; }
        let mut alive = true;
        if stream {
            let _ = write!(s, "{}\r\n", self.head("200 OK", "text/event-stream"));
            if chat { let _ = write!(s, "data: {}\n\n", part(json!({"role": "assistant", "content": ""}), J::Null)); }
        }
        let (mut acc, mut shown, mut cut) = (vec![], 0usize, false);
        let out = gen(&ids, max, &sm, seed, &stop, &mut |t| {
            acc.push(t); if !stream && stops.is_empty() { return true }
            let (txt, hit) = visible(self.tok, &acc, &stops); cut = hit;
            if stream { let n = if hit { txt.len() } else { safe_len(&txt, &stops) };
                if n > shown && txt.is_char_boundary(shown) { alive = write!(s, "data: {}\n\n", part(json!({"content": &txt[shown..n]}), J::Null)).is_ok(); shown = n } }
            alive && !hit
        });
        let (txt, _) = visible(self.tok, &out, &stops); let fin = if out.len() >= max && !cut { "length" } else { "stop" };
        let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len()});
        eprintln!("{} · {} tokens in, {} out", q.path, ids.len(), out.len());
        if stream {
            if alive && txt.len() > shown && txt.is_char_boundary(shown) { let _ = write!(s, "data: {}\n\n", part(json!({"content": &txt[shown..]}), J::Null)); }
            let _ = write!(s, "data: {}\n\ndata: [DONE]\n\n", part(json!({}), json!(fin)));
        } else if chat {
            self.send(s, "200 OK", &json!({"id": id, "object": "chat.completion", "created": t0, "model": self.name, "choices": [{"index": 0, "message": {"role": "assistant", "content": txt}, "finish_reason": fin}], "usage": usage}));
        } else { self.send(s, "200 OK", &json!({"id": id, "object": "text_completion", "created": t0, "model": self.name, "choices": [{"index": 0, "text": txt, "finish_reason": fin}], "usage": usage})); }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_local_names() {
        for h in ["localhost:8080", "127.0.0.1:8080", "[::1]:8080", "localhost"] { assert!(is_local(h), "{h}") }
        for h in ["evil.com", "127.0.0.1.evil.com:8080", "localhost.evil.com", ""] { assert!(!is_local(h), "{h}") }
    }
    #[test]
    fn counts_invoices_by_who_asks() {
        let ip = |x: &str| Some(x.parse().unwrap());
        assert_eq!(client(ip("203.0.113.7"), "198.51.100.1"), "203.0.113.7"); // a visitor cannot choose who they are
        assert_eq!(client(ip("127.0.0.1"), "198.51.100.1, 203.0.113.9"), "203.0.113.9"); assert_eq!(client(ip("::ffff:127.0.0.1"), "203.0.113.9"), "203.0.113.9"); assert_eq!(client(ip("127.0.0.1"), ""), ""); assert_eq!(client(None, "nonsense"), "");
        assert_eq!(client(ip("2001:db8:1:2::1"), ""), client(ip("2001:db8:1:2:ffff::9"), "")); assert_ne!(client(ip("2001:db8:1:2::1"), ""), client(ip("2001:db8:1:3::1"), ""));
    }
    #[test]
    fn holds_back_a_started_stop_string() {
        let s = vec!["\nUser:".to_string()];
        assert_eq!(safe_len("hello\nUs", &s), 5); assert_eq!(safe_len("hello", &s), 5); assert_eq!(safe_len("héé\n", &s), 5);
    }
}
