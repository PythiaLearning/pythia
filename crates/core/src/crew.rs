//! Threads that stay awake between two pieces of work. Writing one word is some three hundred small parallel loops of a tenth of a millisecond,
//! and waking sleeping threads for each of them costs more than a twentieth of the time. These look out for the next loop for a moment before they sleep.
use std::{cell::UnsafeCell, sync::{atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*}, Arc, Mutex, OnceLock}, thread, time::{Duration, Instant}};

type Job = *const (dyn Fn(usize) + Sync);
/// `state`: the number of the loop (from bit 24 on), whether it is open (bit 23), and how many helpers are in it.
struct Shared { state: AtomicU64, job: UnsafeCell<(Option<Job>, usize)>, next: AtomicUsize, failed: AtomicBool, asleep: Vec<AtomicBool> }
// SAFETY: the job is only written while the loop is closed and nobody is in it
unsafe impl Sync for Shared {} unsafe impl Send for Shared {}
const OPEN: u64 = 1 << 23; const INSIDE: u64 = OPEN - 1; const ONE: u64 = 1 << 24;
/// How long a helper looks out before it sleeps.
const AWAKE: Duration = Duration::from_micros(200);
struct Crew { s: Arc<Shared>, helpers: Vec<thread::Thread> }

/// How many threads work, this one included. `PYTHIA_THREADS` says it instead.
pub fn size() -> usize { static N: OnceLock<usize> = OnceLock::new(); *N.get_or_init(|| std::env::var("PYTHIA_THREADS").ok().and_then(|v| v.parse().ok()).filter(|n| *n > 0).unwrap_or_else(|| thread::available_parallelism().map_or(1, |n| n.get()))) }
fn crew() -> &'static Mutex<Crew> {
    static C: OnceLock<Mutex<Crew>> = OnceLock::new();
    C.get_or_init(|| { let n = size() - 1; let s = Arc::new(Shared { state: AtomicU64::new(0), job: UnsafeCell::new((None, 0)), next: AtomicUsize::new(0), failed: AtomicBool::new(false), asleep: (0..n).map(|_| AtomicBool::new(false)).collect() });
        let helpers = (0..n).map(|i| { let s = s.clone(); thread::Builder::new().name(format!("pythia-{i}")).spawn(move || help(&s, i)).expect("a thread").thread().clone() }).collect(); Mutex::new(Crew { s, helpers }) })
}
fn work(s: &Shared, f: &(dyn Fn(usize) + Sync), n: usize) { loop { let i = s.next.fetch_add(1, Relaxed); if i >= n { return } if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(i))).is_err() { s.failed.store(true, Relaxed) } } }
fn help(s: &Shared, me: usize) {
    let mut last = 0; loop {
        let since = Instant::now(); let mut turns = 0u32; let mut v = s.state.load(Acquire);
        while v & OPEN == 0 || v / ONE == last { turns += 1; if turns % 64 == 0 && since.elapsed() > AWAKE { s.asleep[me].store(true, SeqCst); v = s.state.load(SeqCst); while v & OPEN == 0 || v / ONE == last { thread::park(); v = s.state.load(SeqCst) } s.asleep[me].store(false, SeqCst); break } std::hint::spin_loop(); v = s.state.load(Acquire) }
        if s.state.compare_exchange(v, v + 1, AcqRel, Relaxed).is_err() { continue } last = v / ONE;
        // SAFETY: the loop cannot close and the job cannot change while this helper is counted in it
        let (f, n) = unsafe { *s.job.get() }; work(s, unsafe { &*f.unwrap() }, n); s.state.fetch_sub(1, Release);
    }
}
/// f(0) .. f(n - 1), on every thread. Alone when another loop is already going on.
pub fn each(n: usize, f: impl Fn(usize) + Sync) {
    if n == 0 { return } if n == 1 || size() == 1 { return (0..n).for_each(f) } let Ok(c) = crew().try_lock() else { return (0..n).for_each(f) }; let s = &c.s; let f: &(dyn Fn(usize) + Sync) = &f;
    // SAFETY: closed and empty here; the borrow is over before this function returns, since it waits for the last helper
    unsafe { *s.job.get() = (Some(std::mem::transmute::<*const (dyn Fn(usize) + Sync), Job>(f)), n) } s.next.store(0, Relaxed); let v = s.state.load(Relaxed); s.state.store((v / ONE + 1) * ONE | OPEN, SeqCst);
    let mut wake = n - 1; for (a, t) in s.asleep.iter().zip(&c.helpers) { if wake == 0 { break } wake -= 1; if a.load(SeqCst) { t.unpark() } }
    work(s, f, n); s.state.fetch_and(!OPEN, AcqRel); let mut turns = 0u32; while s.state.load(Acquire) & INSIDE != 0 { turns += 1; if turns > 1 << 14 { thread::yield_now() } else { std::hint::spin_loop() } }
    unsafe { (*s.job.get()).0 = None } if s.failed.swap(false, Relaxed) { drop(c); panic!("a thread failed") }
}
/// By runs of `by`: f(a, b).
pub fn rows(n: usize, by: usize, f: impl Fn(usize, usize) + Sync) { each(n.div_ceil(by), |k| f(k * by, ((k + 1) * by).min(n))) }

#[cfg(test)]
mod tests {
    #[test]
    fn every_piece_once() {
        use std::sync::atomic::*; for round in 0..3000 { let n = round % 40; let v: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect(); super::each(n, |i| { v[i].fetch_add(1, Ordering::Relaxed); }); assert!(v.iter().all(|x| x.load(Ordering::Relaxed) == 1)); if round % 500 == 0 { std::thread::sleep(std::time::Duration::from_millis(1)) } }
        // several at the same time, one inside another, and one that fails
        std::thread::scope(|s| for _ in 0..4 { s.spawn(|| for _ in 0..200 { let t = AtomicUsize::new(0); super::rows(100, 7, |a, b| { super::each(b - a, |i| { t.fetch_add(a + i, Ordering::Relaxed); }) }); assert_eq!(t.load(Ordering::Relaxed), 4950) }); });
        assert!(std::panic::catch_unwind(|| super::each(8, |i| assert!(i != 5))).is_err()); let t = AtomicUsize::new(0); super::each(8, |i| { t.fetch_add(i, Ordering::Relaxed); }); assert_eq!(t.load(Ordering::Relaxed), 28);
    }
}
