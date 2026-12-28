//! The visitor's side for a web page: it seals and opens messages, and reads links. The page owns the sockets
//! and gives the random numbers. Text goes in and comes out as UTF-8 through `alloc` and `out_ptr`.
use crate::{card::Card, hex, seal::{Event, Key, Line}, Res};
use serde_json::{json, Value};

static mut OUT: Vec<u8> = Vec::new();
static mut LINES: Vec<Line> = Vec::new();
#[allow(static_mut_refs)]
fn give(r: Res<String>) -> i32 { let (ok, s) = match r { Ok(s) => (0, s), Err(e) => (-1, e) }; unsafe { OUT = s.into_bytes() } ok }
unsafe fn text(p: *const u8, n: usize) -> String { String::from_utf8_lossy(std::slice::from_raw_parts(p, n)).into_owned() }

#[no_mangle] pub extern "C" fn alloc(n: usize) -> *mut u8 { let mut v = Vec::<u8>::with_capacity(n.max(1)); let p = v.as_mut_ptr(); std::mem::forget(v); p }
#[no_mangle] pub unsafe extern "C" fn dealloc(p: *mut u8, n: usize) { drop(Vec::from_raw_parts(p, 0, n.max(1))) }
#[allow(static_mut_refs)]
#[no_mangle] pub extern "C" fn out_ptr() -> *const u8 { unsafe { OUT.as_ptr() } }
#[allow(static_mut_refs)]
#[no_mangle] pub extern "C" fn out_len() -> usize { unsafe { OUT.len() } }

/// The card in a link, as JSON.
#[no_mangle] pub unsafe extern "C" fn card(p: *const u8, n: usize) -> i32 { give(Card::read(&text(p, n)).map(|c| c.json().to_string())) }
/// Opens a line to the computer behind a link, with a key made of 32 random bytes. Gives our own address.
#[allow(static_mut_refs)]
#[no_mangle] pub unsafe extern "C" fn line(p: *const u8, n: usize, seed: *const u8) -> i32 {
    give((|| { let c = Card::read(&text(p, n))?; let me = Key::new(&*(seed as *const [u8; 32]))?; let a = hex(&me.public()); LINES = vec![Line::new(me, c.key.ok_or("This AI is not shared from a computer.")?, &c.secret, false)?]; Ok(a) })())
}
/// Seals a message, with 56 random bytes. Gives the event to send to the relays.
#[allow(static_mut_refs)]
#[no_mangle] pub unsafe extern "C" fn seal(p: *const u8, n: usize, now: f64, r: *const u8) -> i32 { give(LINES.first().ok_or("no line".to_string()).and_then(|l| Ok(l.send(&text(p, n), now as u64, &*(r as *const [u8; 56]))?.to_string()))) }
/// Opens an event that came from a relay. Gives {"id", "text"}.
#[allow(static_mut_refs)]
#[no_mangle] pub unsafe extern "C" fn open(p: *const u8, n: usize) -> i32 {
    give((|| { let v: Value = serde_json::from_str(&text(p, n)).map_err(|_| "not a message")?; let e = Event::read(&v)?; let t = LINES.first().ok_or("no line")?.open(&e)?; Ok(json!({"id": hex(&e.id), "text": t}).to_string()) })())
}
