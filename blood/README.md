# The kural meter, in Blood

`kuralgpt/meter.py` ported to [Blood](https://github.com/anomalyco/blood), a language that went public
in December 2026, and compiled to WebAssembly. The page in `web/` checks a couplet as you type,
with no server.

| | |
|---|---|
| Module | 42 KB, 17 KB gzipped, no host imports |
| Agreement with `meter.py` | 16,333 of 16,333 texts: every foot, link and verdict |
| Written for | Blood 0.0.25 (pre-alpha: expect the next release to break it) |

## Run it

```bash
python -m http.server -d blood/web     # then open http://localhost:8000
```

To rebuild, install Blood 0.0.25, Clang 16+ and `wasm-ld`:

```bash
blood/build.sh                         # unit tests, then blood/web/meter.wasm
python blood/parity.py                 # compares it with meter.py (needs Node)
```

`parity.py` covers all 1,330 kurals, 5,000 shuffled fakes, 5,000 kurals with one word swapped, and
5,003 strings of random or odd characters. The real kurals pass the strict check 1,247 times (93.8%)
and the shuffled ones 7 times (0.1%), the same as in Python.

## Layout

- `meter/meter.blood`: the meter. `meter/wasm.blood`: one export, UTF-8 in and JSON out.
- `web/meter.js`: loads the module and moves strings in and out of its memory.
- `web/index.html`: the page. It names the feet and words the explanations; the verdicts are Blood's.

One difference from Python: `meter.py` cuts text at the model's `<|endoftext|>` marker. The page never
sees that marker, so the port leaves it out.

## What broke when an agent wrote week-old Blood

Claude wrote this port with no Blood in its training data, working from the docs in the Blood repository.

1. **Iterating over characters.** `for c in s.chars()` was refused with "expected `u32`, found another
   type". The loop variable needs its type: `for c: u32 in s.chars()`.
2. **Character literals.** `'\n'.to_u32()` was refused because the literal has no type of its own there.
   `0x0A` was simpler.
3. **Appending a character.** `push_char` takes a checked `Char` type, not a `u32`. `push_scalar` takes
   the `u32`. This one came from reading the standard library, before the compiler could complain.
4. **Building for the browser.** The build starts from one function, and exports it can't reach are
   dropped. Naming a root that didn't exist gave "not found"; pointing at the export itself worked.
5. **The agent's own test.** One hand-written test failed because its expectation was wrong, not the
   port. The Python checker settled it.

After those fixes the first WebAssembly build matched Python on every text. The compiler errors named
the line and usually the fix. What made the port trustworthy was having a reference to compare with.
