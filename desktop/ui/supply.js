'use strict';
// What the app, Pyth's own window and the film share: the parts of a supply, and one check in a few words.
const KINDS = [['deployer', 'the deployer', '#ff4f00'], ['linked', 'linked to the deployer', '#ff9a5c'], ['wallet', 'wallets above 0.5%', '#e9e8e2'], ['contract', 'other contracts', '#a99fd0'], ['pool', 'the pool', '#5f7ca6'], ['locked', 'locked', '#4bb786'], ['burn', 'burned', '#33353b']];
const REST = ['rest', 'everyone else', '#74777f'];
const shortAdr = a => a.slice(0, 6) + '…' + a.slice(-4), pc = v => v >= 10 ? v.toFixed(0) + '%' : v.toFixed(1) + '%';
const money = v => v >= 1e6 ? '$' + (v / 1e6).toFixed(2) + 'M' : v >= 1e3 ? '$' + (v / 1e3).toFixed(1) + 'K' : '$' + v.toFixed(0);
/** The supply as a hundred squares: [kind, words, colour, percent] of each part, and the colour of each square. */
function supply(rep) {
  const map = rep.facts.map || [], parts = KINDS.map(k => [...k, map.filter(h => h.kind === k[0] && (k[0] !== 'wallet' || h.pct >= .5)).reduce((s, h) => s + h.pct, 0)]).filter(p => p[3] >= .05);
  parts.push([...REST, Math.max(0, 100 - parts.reduce((s, p) => s + p[3], 0))]);
  const cells = []; let acc = 0; for (const p of parts) { acc += p[3]; while (cells.length < Math.min(100, Math.round(acc))) cells.push(p); } while (cells.length < 100) cells.push(parts[parts.length - 1]);
  return { parts, cells };
}
/** One check in a few words. */
function brief(k) {
  const t = k.text.split('; '), team = t.find(s => /linked to it bought/.test(s));
  return k.id === 'launch' && team ? team.replace(/ in the first seconds.*/, ' at launch') : k.id === 'linked' ? t[0].replace(/ and share the same origin.*/, ', from the same origin').replace(/ among the .*/, '') : k.id === 'launches' ? t[0].split(', ')[0] : k.id === 'locked' ? t[0].split(':')[0] : t[0];
}
