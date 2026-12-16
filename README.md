# Laser Eye

A box that watches a space, understands a spoken request, and answers by putting light on the real thing:
one dot per object, many dots at once.

> "Where are my car keys?" → a dot on the keys.
> "Show me every bottle cap." → 47 dots, all at once.

**Now: Phase 0 — eyes and brain, on screen.** No laser yet. The S22 Ultra photographs the room, specialist vision
models find the things you name, and dots are drawn on the photo. Ten days, ₹0. Step-by-step plan: [docs/PHASE0.md](docs/PHASE0.md).
Master plan (architecture, light engines, roadmap): [AI Laser Eye — Research & Master Plan v1](https://claude.ai/artifact/PKU43dsT8cKbtiLKjqc7yo).

## How it fits together

```
S22 Ultra (IP Webcam) ──photo──▶ Mac (orchestrator)
                                  ├─ commands.py   sentence → find / count + target
                                  ├─ finders/      "where is X?" → points
                                  │    yoloe       YOLOE-26, on the Mac
                                  │    moondream   Moondream 3, Moondream cloud (free credits)
                                  │    sam3, gdino SAM 3, Grounding DINO, Kaggle GPU (bake-off)
                                  ├─ memory.py     last-seen log for hidden things
                                  ├─ safety.py     no dots near heads
                                  └─ draw.py       dots on the photo (Phase 1: real laser)
```

Every finder returns the same thing: for each query, a list of `(x, y, score)` points in full-resolution pixels.
That is what lets the bake-off compare very different models, and lets the box swap models later.

## Quick start (Mac)

```bash
git clone https://github.com/julydeath/laser-eye.git && cd laser-eye
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-mac.txt
cp .env.example .env          # camera URL, Moondream + Cloudflare keys
pytest                        # tests run without any model or camera
python -m tools.capture       # take test photos from the phone
```

## Layout

| Path | What |
| --- | --- |
| `laser_eye/` | the library: camera, finders, scoring, memory, safety, voice, live app |
| `tools/capture.py` | take photos from the S22 |
| `tools/label.py` | click the answer key |
| `tools/bakeoff.py` | run one model over all labelled photos |
| `tools/score.py` | leaderboard + review pictures |
| `notebooks/kaggle_bakeoff.ipynb` | SAM 3 + Grounding DINO on Kaggle's free GPU |
| `data/queries.txt` | the things we test |
| `tests/` | unit tests for the parts that do not need models |

Photos of your home (`data/photos/`), results and keys (`.env`) are git-ignored and stay on your Mac.
