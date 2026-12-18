// Kural venba meter checker: a JavaScript port of kuralgpt/meter.py (venba_strict).
const VS = new Set([..."அஇஉஎஒ"]), VL = new Set([..."ஆஈஊஏஐஓஔ"]);
const CONS = new Set([..."கஙசஞடணதநபமயரலவழளறனஜஷஸஹ"]);
const SS = new Set([..."ிுெொ"]), SL = new Set([..."ாீூேைோௌ"]);
const PULLI = "்", AYTHAM = "ஃ", PUNCT = new Set([...".,;:!?'\"()-–—"]);
const VALLINAM = new Set([..."கசடதபற"]);
const TAMIL_RE = /^[஀-௿]+$/;

export function letters(word) {
  const ch = [...word].filter(c => !PUNCT.has(c)); const out = [];
  for (let i = 0; i < ch.length;) {
    const c = ch[i], n = ch[i + 1] || "";
    if (VS.has(c)) { out.push("S"); i++; }
    else if (VL.has(c)) { out.push("L"); i++; }
    else if (c === AYTHAM) { out.push("C"); i++; }
    else if (CONS.has(c)) {
      if (n === PULLI) { out.push("C"); i += 2; }
      else if (SL.has(n)) { out.push("L"); i += 2; }
      else if (SS.has(n)) { out.push("S"); i += 2; }
      else { out.push("S"); i++; }
    } else i++;
  }
  return out;
}
function asaiOf(ls) {
  const u = [];
  for (let i = 0; i < ls.length;) {
    if (ls[i] === "C") { i++; continue; }
    if (ls[i] === "S" && i + 1 < ls.length && (ls[i + 1] === "S" || ls[i + 1] === "L")) { u.push("R"); i += 2; }
    else { u.push("N"); i++; }
    while (i < ls.length && ls[i] === "C") i++;
  }
  return u;
}
const strip = w => { let a = [...w]; while (a.length && PUNCT.has(a[a.length - 1])) a.pop(); return a.join(""); };
export const endsInU = w => { const s = strip(w); return s.endsWith("ு") || s.endsWith("உ"); };
function elides(w, next) {
  const core = [...strip(w)];
  return !!next && (VS.has([...next][0]) || VL.has([...next][0])) && core.length >= 2 &&
    core[core.length - 1] === "ு" && VALLINAM.has(core[core.length - 2]);
}
export function scan(words) {
  return words.map((w, i) => {
    let ls = letters(w);
    if (ls.length >= 2 && elides(w, words[i + 1])) ls = [...ls.slice(0, -1), "C"];
    return asaiOf(ls);
  });
}
export function footOk(w, last, a) {
  if (last) return a.length === 1 || (a.length === 2 && endsInU(w));
  return a.length === 2 || (a.length === 3 && a[2] === "N");
}
export function linkOk(a, b) {
  if (!a.length || !b.length) return false;
  if (a.length === 2) return b[0] === (a[1] === "N" ? "R" : "N");
  if (a.length === 3 && a[2] === "N") return b[0] === "N";
  return false;
}
const NAMES = { NN: "தேமா", RN: "புளிமா", NR: "கூவிளம்", RR: "கருவிளம்", NNN: "தேமாங்காய்", RNN: "புளிமாங்காய்",
  NRN: "கூவிளங்காய்", RRN: "கருவிளங்காய்", N: "நாள்", R: "மலர்" };
export function check(text) {
  const lines = text.split("<|endoftext|>")[0].trim().split("\n").map(l => l.trim()).filter(Boolean);
  const words = lines.map(l => l.split(/\s+/).filter(Boolean));
  const shape = lines.length === 2 && words[0].length === 4 && words[1].length === 3;
  const flat = words.flat();
  const tamil = flat.length > 0 && flat.every(w => TAMIL_RE.test(strip(w) || "x"));
  let feet = [], strict = false;
  if (shape) {
    const A = scan(flat);
    feet = flat.map((w, i) => {
      let name = NAMES[A[i].join("")] || "?";
      if (i === 6 && A[i].length === 2 && endsInU(w)) name = A[i][0] === "N" ? "காசு" : "பிறப்பு";
      return { word: w, asai: A[i], name, footOk: footOk(w, i === 6, A[i]), linkOk: i < 6 ? linkOk(A[i], A[i + 1]) : null };
    });
    strict = feet.every(f => f.footOk) && feet.slice(0, 6).every(f => f.linkOk);
  }
  return { lines, shape, tamil, strict, feet };
}
