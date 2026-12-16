# What ManimVTK promises

`promises.toml` states, in plain English, what the library guarantees. Every promise is
backed by checks in this folder. The checks judge the exported files, never the code that
wrote them, so they stay valid when the implementation is rewritten.

| File | Role |
| --- | --- |
| `promises.toml` | The promises, plus the checks known to fail today |
| `oracles.py` | Reads exported files and measures them, without using the exporter's code |
| `strategies.py` | Generates random surfaces |
| `reference.py` | A simple, slow, correct exporter. It proves that a failing check can pass |
| `sabotage.py` | Ways to corrupt an export. It proves that a passing check can fail |
| `test_*.py` | The checks |

## The one-way ratchet

- A check listed under `known_broken` must fail. When a fix makes it pass, the run fails
  until you remove it from the list. From then on it has to keep passing.
- `scripts/spec_ratchet.py` compares this folder with the main branch. It rejects removed
  or reworded promises, removed checks and new `known_broken` entries.

## Commands

```bash
pytest tests/spec --no-cov                        # judge the library
pytest tests/spec --no-cov --exporter reference   # judge the checks
python scripts/spec_proof.py                      # write the proof page
scripts/referee.sh                                # everything, in the pinned environment
```
