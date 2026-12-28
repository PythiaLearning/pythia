p='crates/core/src/big.rs'; s=open(p).read()
def R(a,b):
    global s
    assert a in s,a; s=s.replace(a,b,1)
R('/// A piece of work for one core','''pub static T: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
pub struct G(usize, std::time::Instant); impl Drop for G { fn drop(&mut self) { T[self.0].fetch_add(self.1.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); } } fn tm(i: usize) -> G { G(i, std::time::Instant::now()) }
/// A piece of work for one core''')
R("            self.mul(&[(ly.q.w, pq)","            let tq = tm(0); self.mul(&[(ly.q.w, pq)");R("(ly.v.w, SPtr(v.as_mut_ptr()))], &y, &xq, &all);","(ly.v.w, SPtr(v.as_mut_ptr()))], &y, &xq, &all); drop(tq);")
R("{ let po = SPtr(o.as_mut_ptr()); let said","{ let _t = tm(1); let po = SPtr(o.as_mut_ptr()); let said")
R("            xq.set(self.kind, &o, n, qd); self","            let to = tm(2); xq.set(self.kind, &o, n, qd); self");R("(ly.o.w, SPtr(y.as_mut_ptr()))], &o, &xq, &all[..n]);","(ly.o.w, SPtr(y.as_mut_ptr()))], &o, &xq, &all[..n]); drop(to);")
R("let to = route(e,","let t3 = tm(3); let to = route(e,");R("        let mut start = vec!","        drop(t3); let mut start = vec!")
R("        each_job(jobs.len(), |k| self.work(&jobs[k]));\n        let mut z","        let t4 = tm(4); each_job(jobs.len(), |k| self.work(&jobs[k])); drop(t4); let t5 = tm(5);\n        let mut z")
R("        rows(d, step, |a, b| { let mut o","        drop(t5); let _t6 = tm(6); rows(d, step, |a, b| { let mut o")
R("let mut lg = vec![0f32; last * cfg.vocab];","let _t = tm(7); let mut lg = vec![0f32; last * cfg.vocab];")
open(p,'w').write(s)
