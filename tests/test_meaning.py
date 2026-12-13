"""Judge parsing, the letter-level verse index and the rerank picker (no network, no model)."""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kuralgpt.judge import Judge, parse_reply, summarise  # noqa: E402
from kuralgpt.rerank import Candidate, pick_judged, pick_likeliest  # noqa: E402
from kuralgpt.verse import VerseIndex, tamil_letters  # noqa: E402

MOOTHURAI_17 = ("அற்ற குளத்தின் அறுநீர்ப் பறவைபோல்\nஉற்றுழித் தீர்வார் உறவல்லர் அக்குளத்தில்\n"
                "கொட்டியும் ஆம்பலும் நெய்தலும் போலவே\nஒட்டி உறுவார் உறவு")


def test_tamil_letters_ignore_spacing():
    assert tamil_letters("பறவை போல்!") == tamil_letters("பறவைபோல்") == ["ப", "ற", "வை", "போ", "ல்"]


def test_verse_index_catches_sandhi_variant_and_not_new_lines():
    idx = VerseIndex({"Moothurai": [MOOTHURAI_17]})
    hit = idx.borrowed("அற்ற குளத்தில் அறுநீர்ப் பறவைபோல்\nஉற்றுழித் தீர்வார் உறவு")
    assert len(hit) == 2 and all(m.source == "Moothurai" for m in hit)
    assert idx.borrowed("கற்க கசடறக் கற்பவை கற்றபின்\nநிற்க அதற்குத் தக") == []


def test_parse_reply_tolerates_fences_and_clamps():
    reply = 'Here you go:\n```json\n[{"id": "B", "on_theme": 6, "grammar": 2, "sense": 1, "gloss": "unclear", "source": null},' \
            ' {"id": "A", "on_theme": 4, "grammar": 4, "sense": 4, "gloss": "x", "source": "Naladiyar"}]\n```'
    got = parse_reply(reply, ["A", "B"])
    assert got["B"]["on_theme"] == 5 and abs(got["B"]["coherence"] - 8 / 3) < 1e-9
    assert got["A"]["source"] == "Naladiyar" and got["B"]["source"] is None
    s = summarise(list(got.values()))
    assert s["unclear_gloss"] == 0.5 and s["judge_named_source"] == 0.5


def _fake_judge(good_word):
    def gen(prompt):
        rows = []
        for lab, body in re.findall(r"^\[([A-Z])\] theme: [^\n]*\n(.*?)(?=\n\n\[|\n\nReply)", prompt, re.M | re.S):
            v = 5 if good_word in body else 2
            rows.append({"id": lab, "on_theme": v, "grammar": v, "sense": v, "gloss": "g", "source": None})
        return json.dumps(rows)
    return gen


def test_pick_judged_prefers_judge_over_likelihood(tmp_path):
    cands = [Candidate("அ ஆ இ ஈ\nஉ ஊ எ", nll=1.0, strict=True),
             Candidate("நல்ல ஆ இ ஈ\nஉ ஊ எ", nll=2.0, strict=True),
             Candidate("copy", nll=0.1, strict=True, copy3=True),
             Candidate("borrowed", nll=0.2, strict=True, borrowed=[("Moothurai", 0.9)])]
    assert pick_likeliest(cands).text == "borrowed"              # step 2's rule: kural-only copy check
    assert pick_likeliest(cands, wide=True).text.startswith("அ")
    judge = Judge(_fake_judge("நல்ல"), cache_path=str(tmp_path / "c.jsonl"))
    assert pick_judged("t", cands, judge).text.startswith("நல்ல")
    # cached: a judge that would fail is never called
    judge2 = Judge(lambda p: 1 / 0, cache_path=str(tmp_path / "c.jsonl"))
    assert pick_judged("t", cands, judge2).text.startswith("நல்ல")
