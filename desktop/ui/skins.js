// What Pyth wears. The first skin is for everyone; the others are for people who hold $PYTHIA. A skin is nothing but colours:
// a function from one square (its row j, its column i) to its colour, and the colour of his eyes.
const SKINS = (() => {
  const grid = PYTH.map(r => [...r]), at = (j, i) => (grid[j] || [])[i] || ' ', hash = (j, i, s = 0) => { let h = (j * 374761393 + i * 668265263 + s * 2147483629) | 0; h = Math.imul(h ^ h >>> 13, 1274126177); return ((h ^ h >>> 16) >>> 0) / 4294967296; };
  const mix = (a, b, k) => '#' + [1, 3, 5].map(p => Math.round(parseInt(a.slice(p, p + 2), 16) * (1 - k) + parseInt(b.slice(p, p + 2), 16) * k).toString(16).padStart(2, '0')).join(''), ramp = (c, k) => { const v = Math.min(.9999, Math.max(0, k)) * (c.length - 1), n = Math.floor(v); return mix(c[n], c[n + 1], v - n); };
  // how far along his body a square is: down the head and the neck, then around the coils
  // a head is the same on both sides, and plain around the eyes so that they can be seen
  const side = (j, i) => j < 11 && i > 10 ? 21 - i : i, face = (j, i) => j > 2 && j < 7 && side(j, i) > 5 && side(j, i) < 10;
  const along = (j, i) => j < 17 ? j : 17 + (j - 17) * 2 + i * .9;
  return [
    { id: 'pyth', name: 'Pyth', eye: '#ff4f00', c: () => '#e9eaec' },
    { id: 'gold', name: 'Gold', eye: '#c4122f', c: (j, i) => { const s = (i + j * .8) % 11; return s < 1.6 ? '#fff6cf' : ramp(['#ffe08a', '#f3b52c', '#d48a12', '#a9640a'], j / 21); } },
    { id: 'coral', name: 'Coral', eye: '#ffffff', c: (j, i) => { const k = j < 11 ? [0, 0, 1, 2, 2, 2, 2, 1, 0, 0, 0][j] : [0, 1, 2, 2, 1, 0][Math.floor(along(j, i)) % 6]; return ['#e3262e', '#ffd23f', '#43464f'][k]; } },
    { id: 'terminal', name: 'Terminal', eye: '#eafff0', c: (j, i) => !face(j, i) && hash(j, side(j, i), 3) < .1 ? '#b6ffc9' : j % 2 ? '#1fae54' : '#35f07a' },
    { id: 'royal', name: 'Royal', eye: '#ffcf33', c: (j, i) => { i = side(j, i); if (face(j, i)) return '#6b4327'; const v = Math.sin(i * .95 + j * .35) + Math.sin(j * 1.05 - i * .4); return v > .55 ? '#e8bd78' : v > .2 ? '#a97237' : '#6b4327'; } },
    { id: 'albino', name: 'Albino', eye: '#ff4d6d', c: (j, i) => { i = side(j, i); if (face(j, i)) return '#fff6e2'; const v = Math.sin(i * .95 + j * .35) + Math.sin(j * 1.05 - i * .4); return v > .55 ? '#ffc62e' : v > .2 ? '#ffe28c' : '#fff6e2'; } },
    { id: 'ice', name: 'Ice', eye: '#0a2a6b', c: (j, i) => !face(j, i) && hash(j, i, 9) < .12 ? '#ffffff' : ramp(['#f2fbff', '#a8defc', '#5fb4ee', '#2f7fd0'], j / 21) },
    { id: 'ember', name: 'Ember', eye: '#ffe9c4', c: (j, i) => { i = side(j, i); if (face(j, i)) return '#4a4346'; const h = hash(j, i, 5); return h < .13 ? '#ffb45e' : h < .34 ? '#ff4f00' : h < .5 ? '#8c3414' : '#4a4346'; } },
    { id: 'sherwood', name: 'Sherwood', eye: '#0f2a12', c: (j, i) => { i = side(j, i); if (face(j, i)) return '#b8ee2f'; const h = hash(j, i, 7); return h < .16 ? '#e7ff8a' : (i + j) % 5 === 0 ? '#5f9e1e' : '#b8ee2f'; } },
    { id: 'night', name: 'Night', eye: '#ffd84d', c: (j, i) => !face(j, i) && hash(j, i, 21) < .11 ? '#ffffff' : ramp(['#7f8cff', '#4f5bd8', '#3a3fa8', '#4a55c9'], j / 21) },
  ].map(s => ({ ...s, free: s.id === 'pyth', at: (j, i) => at(j, i) === ' ' ? null : at(j, i) === 'o' ? (j > 7 ? '#ff4f00' : s.eye) : s.c(j, i), under: (j, i) => s.c(j, i) }));
})();
let SKIN = SKINS[0];
const skinOf = id => SKINS.find(s => s.id === id) || SKINS[0];
/** His squares as SVG: `b` his body, `e` his eyes and his tongue, `l` his eyelids. */
const pythSvg = (s = SKIN, lids = false) => PYTH.map((r, j) => [...r].map((k, i) => k === ' ' ? '' : `<rect class="${k === 'o' ? 'e' : 'b'}" style="--c:${s.at(j, i)};--u:${s.under(j, i)}" x="${i + .05}" y="${j + .05}" width=".88" height=".88" rx=".14"/>`).join('')).join('') + (lids ? PYTH.map((r, j) => [...r].map((k, i) => k === 'o' && j < 7 && (PYTH[j + 1] || '')[i] !== 'o' ? `<rect class="l" x="${i - .06}" y="${j + .3}" width="1.12" height=".34"/>` : '').join('')).join('') : '');
/** The same on a canvas, `u` wide a square. */
function drawPyth(x, X, Y, u, s = SKIN) { PYTH.forEach((r, j) => [...r].forEach((k, i) => { if (k === ' ') return; x.fillStyle = s.at(j, i); x.beginPath(); x.roundRect(X + i * u, Y + j * u, u * .87, u * .87, u * .14); x.fill(); })); }
if (typeof module !== 'undefined') module.exports = { SKINS };
