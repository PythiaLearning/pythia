'use strict';
/** The words of the app in the language of this computer, or in the one chosen in the settings. English is the original:
 *  every text the page shows is looked up in ui/lang/<code>.json, as it is or with its numbers and “quoted” names taken out,
 *  so the rest of the code keeps writing English. What people write, and what the AI answers, is never touched. */
const Lang = (() => {
  const ALL = [['en', 'English'], ['zh', '中文'], ['es', 'Español'], ['fr', 'Français'], ['pt', 'Português'], ['ja', '日本語'], ['ru', 'Русский'], ['ko', '한국어'], ['ar', 'العربية'], ['de', 'Deutsch'],
    ['it', 'Italiano'], ['tr', 'Türkçe'], ['vi', 'Tiếng Việt'], ['id', 'Bahasa Indonesia'], ['hi', 'हिन्दी'], ['th', 'ไทย'], ['pl', 'Polski'], ['nl', 'Nederlands'], ['uk', 'Українська'], ['fa', 'فارسی']];
  const RTL = new Set(['ar', 'fa']), ATTR = ['placeholder', 'title', 'aria-label', 'alt'];
  // what people write, the answers, documents and code stay as they are
  const KEEP = '.bub,.ans,textarea,input,select,pre,code,[data-raw],.passages,.slread,.slabout,.slba,.slcard h2,.slcard p,.slflag p,svg,style,script', BOX = 'textarea,input'; // a box keeps what is typed in it, not its hint
  const SPAN = /“[^”]*”|"[^"]*"|0x[0-9a-fA-F]{4,}(?:…[0-9a-fA-F]{4})?|[-+]?\d+(?:[.,\u202f]\d+)*/g;
  let code = 'en', dict = {}, seen = new Set(), busy = false;
  const orig = new WeakMap(), done = new WeakMap(), oa = new WeakMap();
  const pick = () => { let c = ''; try { c = localStorage.getItem('pythia-lang') || ''; } catch (e) {} if (!c) c = (navigator.language || 'en').toLowerCase().split(/[-_]/)[0]; return ALL.some(x => x[0] === c) ? c : 'en'; };
  const load = c => { if (c === 'en') return {}; try { const r = new XMLHttpRequest; r.open('GET', 'lang/' + c + '.json', false); r.send(); if (r.status === 200 || r.status === 0 && r.responseText) return JSON.parse(r.responseText); } catch (e) {} return {}; };
  /** "Largest “Depth”: 1 of 23 rows" → ["Largest {}: {} of {} rows", ["“Depth”", "1", "23"]] */
  const shape = s => { const v = []; const k = s.replace(SPAN, m => { v.push(m); return '{}'; }); return [k, v]; };
  /** One text in the language, or itself when there is nothing for it. */
  function tr(s) {
    const m = /^(\s*)([\s\S]*?)(\s*)$/.exec(s), t = m[2].replace(/\s+/g, ' '); if (!/\p{L}/u.test(t)) return s;
    if (code === 'en') { if (seen.size < 20000) seen.add(shape(t)[0]); return s; }
    let out = dict[t]; if (out == null) { const [k, v] = shape(t); if (v.length && (out = dict[k]) != null) out = out.replace(/\{(\d+)\}/g, (_, i) => v[i - 1] ?? ''); }
    return out == null ? s : m[1] + out + m[3];
  }
  const kept = n => { const e = n.nodeType === 1 ? n : n.parentElement; return !e || !!e.closest(KEEP); };
  function text(n) { const now = n.data; if (done.get(n) === now) return; orig.set(n, now); const t = tr(now); done.set(n, t); if (t !== now) n.data = t; }
  function attrs(e) { for (const a of ATTR) { const now = e.getAttribute(a); if (now == null) continue; const m = oa.get(e) || {}; if (m['~' + a] === now) continue; m[a] = now; const t = tr(now); m['~' + a] = t; oa.set(e, m); if (t !== now) e.setAttribute(a, t); } }
  function walk(root) {
    if (root.nodeType === 3) { if (!kept(root)) text(root); return; } if (root.nodeType !== 1) return; if (root.closest(KEEP)) { if (root.matches(BOX) && !root.parentElement.closest(KEEP)) attrs(root); return; }
    attrs(root); const w = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, { acceptNode: n => n.nodeType === 1 && n.matches(KEEP) ? (n.matches(BOX) && !n.parentElement.closest(KEEP) && attrs(n), NodeFilter.FILTER_REJECT) : NodeFilter.FILTER_ACCEPT });
    for (let n = w.nextNode(); n; n = w.nextNode()) n.nodeType === 3 ? text(n) : attrs(n);
  }
  const ob = new MutationObserver(list => { if (busy) return; busy = true; try { for (const r of list) { if (r.type === 'childList') r.addedNodes.forEach(walk); else if (r.type === 'characterData') { if (!kept(r.target)) text(r.target); } else if (!r.target.closest(KEEP) || r.target.matches(BOX) && !r.target.parentElement.closest(KEEP)) attrs(r.target); } } finally { busy = false; } });
  /** Back to English, then into `c`: every text on the page is written again from its original. */
  function set(c) {
    busy = true; const w = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
    for (let n = w.currentNode; n; n = w.nextNode()) { if (n.nodeType === 3) { if (orig.has(n) && done.get(n) === n.data) { n.data = orig.get(n); done.delete(n); } } else { const m = oa.get(n); if (m) { for (const a of ATTR) if (a in m && n.getAttribute(a) === m['~' + a]) n.setAttribute(a, m[a]); oa.delete(n); } } }
    code = c; dict = load(c); document.documentElement.lang = c; document.documentElement.dir = RTL.has(c) ? 'rtl' : 'ltr'; walk(document.body); if (!orig.has(document)) orig.set(document, document.title); document.title = tr(orig.get(document)); busy = false;
  }
  function start() { set(pick()); ob.observe(document.body, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ATTR }); }
  if (document.body) start(); else document.addEventListener('DOMContentLoaded', start);
  return {
    ALL, tr, get code() { return code; }, set: c => { try { localStorage.setItem('pythia-lang', c); } catch (e) {} set(c); },
    /** The texts seen while the app ran in English, for the tests that list what needs a translation. */
    seen: () => [...seen],
    /** The language to answer in, for the AI: none when it is English. */
    name: () => code === 'en' ? '' : ALL.find(x => x[0] === code)[1],
  };
})();
{ const p = document.getElementById('langPick'); if (p) { p.innerHTML = Lang.ALL.map(([c, n]) => `<option value="${c}">${n}</option>`).join(''); p.value = Lang.code; p.onchange = () => Lang.set(p.value); } }
