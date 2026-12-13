"""Blind rating sheet for Tamil readers: the eval no program can do.

    python scripts/rating_sheet.py                       # build sheet + answer key
    python scripts/rating_sheet.py --score filled.xlsx   # after readers fill it in

20 themes x 3 couplets, shuffled, with no hint of where each came from:
  - a real kural from that chapter (the ceiling, and a check that the reader is careful),
  - step 2's best-of-4 couplet,
  - the judge's pick of N (step 3a).
Readers score meaning, theme and grammar 1-5 and say if they recognise the poem.
The answer key goes in a separate file: don't send it to the readers.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

HEAD = ["id", "அதிகாரம் (theme)", "குறள் (couplet)", "பொருள் தெளிவு / meaning (1-5)",
        "தலைப்புக்குப் பொருத்தம் / on theme (1-5)", "இலக்கணம் / grammar (1-5)",
        "இதை முன்பே அறிவேன் / I know this poem (Y/N)", "குறிப்பு / comment"]
INTRO = ("Each row is a two-line couplet in Thirukkural form, on the theme shown. Some are real "
         "kurals, some were written by a computer. Please score each from 1 (poor) to 5 (excellent) for "
         "how clear and complete its meaning is, how well it fits the theme, and its grammar. "
         "Mark Y if you recognise it from a poem you know. Please don't look anything up.")


def build(res_path, out_dir, n_themes=20, seed=0):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from kuralgpt.data import load_kurals
    r = json.load(open(res_path, encoding="utf-8"))
    themes, picks = r["themes"], r["picks"]
    judged = next(k for k in picks if k.startswith("judge's pick"))
    systems = {"step 2 best-of-4": picks["step 2 best-of-4"], judged: picks[judged]}
    by_ch = {}
    for k in load_kurals():
        by_ch.setdefault(k.chapter, []).append(k.text)
    rng = random.Random(seed)
    chosen = rng.sample([i for i, t in enumerate(themes) if t in by_ch], n_themes)
    rows = []
    for i in chosen:
        t = themes[i]
        rows.append((t, rng.choice(by_ch[t]), "real kural"))
        for name, s in systems.items():
            rows.append((t, s[i], name))
    rng.shuffle(rows)
    os.makedirs(out_dir, exist_ok=True)
    wb = Workbook(); ws = wb.active; ws.title = "Rate"
    ws.append([INTRO]); ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(HEAD))
    ws.row_dimensions[1].height = 60
    ws["A1"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.append(HEAD)
    for c in ws[2]:
        c.font = Font(bold=True); c.alignment = Alignment(wrap_text=True)
    key = []
    for j, (t, text, src) in enumerate(rows, 1):
        rid = f"K{j:02d}"
        ws.append([rid, t, text.strip(), None, None, None, None, None])
        ws.cell(row=ws.max_row, column=3).alignment = Alignment(wrap_text=True)
        key.append({"id": rid, "theme": t, "source": src})
    for col, w in zip("ABCDEFGH", (6, 18, 48, 14, 14, 14, 14, 30)):
        ws.column_dimensions[col].width = w
    sheet = os.path.join(out_dir, "kural_rating_sheet.xlsx")
    wb.save(sheet)
    with open(os.path.join(out_dir, "answer_key.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "theme", "source"]); w.writeheader(); w.writerows(key)
    print("wrote", sheet, "and answer_key.csv (keep the key away from readers)")


def score(filled, key_path):
    from openpyxl import load_workbook
    key = {r["id"]: r["source"] for r in csv.DictReader(open(key_path, encoding="utf-8"))}
    ws = load_workbook(filled).active
    agg = {}
    for row in ws.iter_rows(min_row=3, values_only=True):
        rid, vals, known = row[0], row[3:6], row[6]
        if rid not in key or any(v is None for v in vals):
            continue
        a = agg.setdefault(key[rid], {"n": 0, "meaning": 0, "theme": 0, "grammar": 0, "known": 0})
        a["n"] += 1
        for k, v in zip(("meaning", "theme", "grammar"), vals):
            a[k] += float(v)
        a["known"] += str(known or "").strip().upper().startswith("Y")
    for src, a in agg.items():
        n = a["n"]
        print(f"{src:<22} n={n:<3} meaning {a['meaning']/n:.2f}  theme {a['theme']/n:.2f}  "
              f"grammar {a['grammar']/n:.2f}  recognised {a['known']/n:.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/rerank_step3.json")
    ap.add_argument("--out", default="results/human_rating")
    ap.add_argument("--score", help="a filled-in sheet")
    a = ap.parse_args()
    if a.score:
        score(a.score, os.path.join(a.out, "answer_key.csv"))
    else:
        build(a.results, a.out)
