# Laser Eye — handoff for Claude Code (read this first)

You are continuing work with Manoj on **Laser Eye**, in this repo on his Mac. This file is the whole context
from the planning chat. Read it fully, then read `README.md` and `docs/PHASE0.md`.

## What Laser Eye is

A box that watches a space, understands a spoken request, and answers by putting light on the real thing:
one dot per object, many dots at once. "Where are my car keys?" → a dot on the keys. "Show me every bottle cap" →
a dot on each cap, all at once. Long term: a ceiling unit, up to 100 simultaneous dots, room measurement, guided
hands-on tasks via "skill packs" (electronics bench, kitchen, scrap sorting), links to Manoj's Replymint app and a
future EMG wrist band.

Master plan (architecture, model choices, light engines, safety, roadmap):
https://claude.ai/artifact/PKU43dsT8cKbtiLKjqc7yo

## Decisions already made (do not reopen without asking)

- Camera: Samsung S22 Ultra via the **IP Webcam** Android app (`/shot.jpg` = full-res photo). Zoom fixed at 1x.
- Compute: MacBook **M1 Air, 8 GB RAM**. Free cloud only for models that do not fit. Own GPU later.
- A 4–5 s answer is fine for now.
- Models: specialist pretrained vision models, not a general chat model. A small language model only for
  turning speech into commands (later; Phase 0 uses regex patterns).
- Light: dots only, no drawn shapes. Phase 0 draws dots on the photo; Phase 1 adds a real laser.
- Open-source models are fine. English only. Budget ₹0 for Phase 0.
- First use case: **Home finder** (keys, remote, phone, wallet, bottle caps, water bottle).
- Room size is never entered by users; the box must self-measure (laser triangulation / projector structured light).

## Roadmap

| Phase   | What                                                                             | Cost           | Gate to pass                                                          |
| ------- | -------------------------------------------------------------------------------- | -------------- | --------------------------------------------------------------------- |
| 0 (now) | Eyes + brain on screen: model bake-off on 50 room photos, live home finder       | ₹0             | ≥90% found, ≤1 false dot per 20 questions, on 20 fresh live questions |
| 1       | One real dot: ≤1 mW laser on 2 SG90 servos, ESP32, self-calibration, closed loop | ~₹1,500        | dot within 2 cm of target from 3 m, 9/10                              |
| 2       | Thousands of dots: projector engine, structured-light room scan                  | ₹0–10k         | 50 caps at once; floor area within 3%                                 |
| 3       | Bright dots, whole room: galvo point mode, pan-tilt head, first skill pack       | ₹15–30k        | works in daylight                                                     |
| 4       | The perfect box: holographic SLM, 100 independent dots, all on-device            | up to ₹10 lakh | —                                                                     |

## What is in the repo

- `laser_eye/finders/` — every finder returns `{query: [(x, y, score), ...]}` in full-res pixels.
  `yoloe` (YOLOE-26 via ultralytics, local), `moondream_cf` (see Known issue 1), `sam3_hf` + `gdino_hf` (Kaggle GPU).
  Base class supports tiling (`grid`): full frame + tiles, cut-edge objects dropped, duplicates merged.
- `laser_eye/live.py` — the home finder: `python -m laser_eye.live [--files img...] [--finder yoloe|moondream] [--grid N] [--voice] [--memory-every MIN]`.
  Includes last-seen memory (SQLite), head no-aim zones (safety), push-to-talk voice.
- `tools/capture.py`, `tools/label.py`, `tools/bakeoff.py`, `tools/score.py` — the Phase 0 model race.
- `notebooks/kaggle_bakeoff.ipynb` — SAM 3 + Grounding DINO on Kaggle.
- `tests/test_core.py` — 23 tests, no models or network needed.

## Environment facts on this Mac (learned the hard way)

- `python3` is **Python 3.15**; `python -m venv` fails at `ensurepip` (also with 3.12) — likely a pip config/env issue,
  not yet diagnosed. **Working setup:** `uv venv --python 3.12 .venv && source .venv/bin/activate && uv pip install -r requirements-mac.txt`.
  Always install with `uv pip install`, never bare `pip`.
- `pytest` → 23 passed. YOLOE-26 downloads and runs on the sample image (`ultralytics/assets/bus.jpg`).
- First ultralytics import prints a settings message to stdout; it once polluted a `$(python -c ...)` capture. Harmless now.

## Known issues — fix these first, in order

1. **Moondream on Cloudflare returns empty results.** `@cf/moondream/moondream3.1-9B-A2B` answers every task
   (`point`, `detect`, even `query`) with `{"result":{},"success":true}`. Fix: switch to Moondream's own cloud
   (free $5/month credits): `uv pip install moondream`; `md.vl(api_key=...).point(pil_image, "window")["points"]`
   returns points with normalised `x`, `y` in 0..1. Add `MOONDREAM_API_KEY` to config/.env.example/requirements,
   create `laser_eye/finders/moondream_cloud.py`, point `make_finder("moondream")` at it, delete `moondream_cf.py`,
   update README + PHASE0 docs. Keep Cloudflare only for Whisper. (Manoj may already have unzipped
   `laser-eye-update-1.zip`, which contains exactly this change — check before redoing it.)
2. **Cloudflare Whisper (voice) is untested** and may have the same empty-result problem. If it does, switch to
   local speech-to-text on the M1 (e.g. `mlx-whisper` or `whisper.cpp`, small/base model) — free and offline.
3. **YOLOE misses scenery** ("tree", "window") at `conf=0.15`. Expected: it is an object detector. Add a `--conf`
   flag to `live.py` for experiments. Don't lower the default: a false dot is worse than a miss.
4. **Live window freezes** between requests (`cv2.waitKey(1500)` then blocking `input()`). Make the display
   non-blocking or keep it responsive (e.g. a display thread or a polling loop).
5. Repo is not on GitHub yet. Manoj will create `julydeath/laser-eye` (private) later; do not push until he asks.

## Next steps after the fixes (Phase 0, see docs/PHASE0.md)

1. Run the Moondream side-by-side on the sample image (windows, trees, people) vs YOLOE.
2. S22 setup (IP Webcam, `.env` camera URL), `python -m tools.capture`, live test on a real table.
3. Mount the phone where it will stay; take 50 photos; label; bake-off (YOLOE grid 1/2/3, Moondream on the Mac;
   SAM 3 + Grounding DINO on Kaggle); score; pick a winner; Gate 0 test.
4. Then plan Phase 1 (parts list only after Gate 0 passes).

## How Manoj likes to work

- He is a hobbyist builder learning by building; explain _why_, in plain words, step by step.
- Agree the plan before writing big chunks of code. Small fixes: just do them and say what changed.
- Run things yourself where you can and show results; don't hand him long command lists to type.
- Be honest about what is tested vs untested. No overclaiming.
- Budget is tight: free options first; never suggest buying parts before the gate that needs them.
