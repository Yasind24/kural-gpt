"""Does the Blood meter agree with the Python one? Runs both over the same texts.

    python blood/parity.py            (after blood/build.sh; needs Node for the WebAssembly side)

Cases: all 1,330 kurals, 5,000 word-shuffled fakes, 5,000 kurals with one word swapped, and 5,000
strings of random Tamil, Latin, punctuation and space characters.
"""

import json
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from kuralgpt.data import load_kurals  # noqa: E402
from kuralgpt.meter import check, foot_ok, letters, link_ok, scan  # noqa: E402


def expected(text: str) -> dict:
    c = check(text)
    out = {"lines": [len(ws) for ws in c.words], "shape": c.shape_4_3, "tamil": c.tamil_only,
           "simple": c.venba_ok, "strict": c.venba_strict, "feet": []}
    if c.shape_4_3:
        flat = [w for ws in c.words for w in ws]
        units = scan(flat)
        for i, w in enumerate(flat):
            out["feet"].append({
                "asai": "".join(units[i]), "footOk": foot_ok(w, i == 6, units[i]),
                "linkOk": i == 6 or link_ok(units[i], units[i + 1]), "nLetters": len(letters(w))})
    return out


def cases() -> dict[str, list[str]]:
    rng = random.Random(1330)
    real = [k.text for k in load_kurals(str(HERE.parent / "data"))]
    words = [w for t in real for w in t.split()]
    shuffled = [" ".join(rng.sample(words, 4)) + "\n" + " ".join(rng.sample(words, 3)) for _ in range(5000)]
    swapped = []
    for _ in range(5000):
        ws = rng.choice(real).split()
        ws[rng.randrange(len(ws))] = rng.choice(words)
        swapped.append(" ".join(ws[:4]) + "\n" + " ".join(ws[4:]))
    tamil = [chr(c) for c in range(0x0B80, 0x0C00)]
    noise_chars = tamil * 3 + list("abc123 .,;:!?'\"()-–—\u00a0\u3000😀")
    noise = []
    for _ in range(5000):
        ws = ["".join(rng.choices(noise_chars, k=rng.randint(1, 8))) for _ in range(7)]
        noise.append(" ".join(ws[:4]) + rng.choice(["\n", "\n", "\n\n", " \r\n\t", " "]) + " ".join(ws[4:]))
    return {"real kurals": real, "shuffled words": shuffled, "one word swapped": swapped,
            "random characters": noise + ["", " \n ", "கற்க"]}


def main() -> int:
    groups = cases()
    texts = [t for ts in groups.values() for t in ts]
    run = subprocess.run(["node", str(HERE / "run_wasm.mjs")], input=json.dumps(texts), text=True,
                         capture_output=True, check=True)
    got = json.loads(run.stdout)
    assert len(got) == len(texts)
    bad, i = 0, 0
    for name, ts in groups.items():
        diffs = strict = 0
        for t in ts:
            g, e = got[i], expected(t)
            i += 1
            for f in g["feet"]:
                f["nLetters"] = len(f.pop("letters"))
                f.pop("elided")
            strict += e["strict"]
            if g != e:
                diffs += 1
                if bad + diffs <= 5:
                    print(f"MISMATCH {t!r}\n  python {e}\n  blood  {g}")
        bad += diffs
        print(f"{name:<18} {len(ts):>5} texts | {diffs} disagreements | {strict} pass the strict meter")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
