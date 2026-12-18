# Laser Eye: handoff (read this first)

Last updated: **18 December 2026**. This file is the working context for any Claude session, on the Mac, on the web or on the phone. Then read `docs/SYSTEM_DESIGN.md` (the cloud-first plan), `README.md`, `docs/PHASE0.md` and `docs/BUSINESS.md`.

**Work now continues in cloud sessions** (Manoj is travelling: phone or another laptop). Active branch: `claude/laser-eye-cloudflare-7e955d-72jvar` (holds the "Teach it my things" commit, which is not on `main` yet).

## What Laser Eye is

A box that watches a space, understands a spoken request, and answers by **putting light on the real thing**. "Where are my car keys?" → light on the keys. "Show me every battery" → every battery lit at once.

The current product shape (agreed Dec 2026) is a **"head"**: a camera and a projector that move together, mounted on the ceiling. It has two memories:

1. **Shelf map ("where is it kept?").** In shops, stores and lab cupboards the item is usually hidden in a box or drawer. The head learns which container holds what, and the projector **outlines that box or drawer**.
2. **Sightings ("where did I leave it?").** Loose, visible things on benches, desks and floors are found by vision and lit up.

Plus:
- **"Look at this":** hold an item up and it names it, or shows where it belongs (put-away).
- **Setup day:** the head surveys the walls, someone does a handheld walkthrough, and staff answer only the unknowns. It keeps itself updated and asks when something changes. A full 3D model of the space comes later.

The old master plan (some parts are now superseded, see Decisions): https://claude.ai/artifact/PKU43dsT8cKbtiLKjqc7yo

## Decisions (do not reopen without asking)

- **Pointer: a projector, not a laser** (decided 16 Dec 2026). It can outline exact boxes and drawers, show text, and is safer around eyes. *This replaces the earlier "dots only, laser first" decision.*
- Camera for now: Samsung S22 Ultra via the **IP Webcam** Android app (`/shot.jpg`).
- Compute for now: MacBook **M1 Air, 8 GB**. Free and local first.
- **Vision: Moondream cloud** (`moondream` package, `MOONDREAM_API_KEY`). Cloudflare's Moondream is broken on Cloudflare's side; **Cloudflare is kept only for Whisper** (voice).
- **YOLOE is dropped** for now; the code is still in the repo but unused.
- Demo budget: Manoj can self-fund about **₹3–4 lakh**. A big, clumsy demo rig is fine; compact custom PCBs come after investment.
- **Cloud-first** (decided 18 Dec 2026, replaces "always-on watching runs locally"): all models run in the cloud. The site box only detects change and uploads a photo **when something moves**; no continuous video. Full plan in `docs/SYSTEM_DESIGN.md`.
- **Don't guess:** when unsure, show the top 2 or "last seen here", never a confident wrong answer. Every correction is stored as a hard negative.
- Fingerprints live in **Postgres + pgvector**; a **global** library (review queue) and a **private** per-customer library (used for training only with opt-in); **weekly fine-tuning** that ships only if it passes a fixed test set.

## Where things stand

**Done and tested**
- `laser_eye/finders/moondream_cloud.py`: Moondream cloud finder with retries and backoff (the free tier returns HTTP 429s and drops connections), at most 2 calls in flight, a 60 s socket timeout, and parallel tiles.
- `laser_eye/zoom.py`: "look closer" ladder (tiles → zoomed crops → re-check). Covered by `tests/test_zoom.py`.
- `tools/playground.py`: a local web page to pick any photo and ask anything. Run `python -m tools.playground` and open http://127.0.0.1:8765.
- Whisper on Cloudflare transcribed a synthetic clip correctly. **The real microphone is untested.**
- `pytest`: **36 passed** (no models or network needed).

**What testing on Manoj's own photos showed (Nov–Dec 2026)**
- Moondream finds big things but **doesn't know what small things are**: it missed the car keys and both coin cells, swapped the wallet and phone, and in the room photo found only large objects.
- "Look closer" didn't help, because the same model checks itself.
- **FastSAM-s** (class-agnostic boxes; `FastSAM-s.pt` is local and git-ignored) boxed **every** desk item, including the coin cells and the key fob, in 3.8 s on MPS. This is the first half of "teach it my things".

**"Teach it my things": built 17 Dec 2026, accuracy not good enough yet**
- `laser_eye/things.py`: FastSAM proposals on tiles → fingerprints → compare with taught examples **and** with "background" examples (150 random non-taught boxes per teaching photo). Each box goes to whatever it resembles most. Per-thing cut-off: a thing that resembles clutter needs a higher score. Background look-alikes of a newly taught thing are purged. `tests/test_things.py` (9 tests, fake models).
- Playground: a **Teach** button (drag a box with mouse or finger, name it, Save), a "My things" list (click to find, × to forget), and taught matches drawn as boxes with scores (dashed grey = closest misses, with the reason). Untaught names still go to Moondream. Examples are saved in `data/things/` (git-ignored).
- **Fingerprint model:** DINOv2-small when `transformers` is installed; otherwise a **stand-in, ConvNeXt-tiny** (torchvision ImageNet weights). Only the stand-in has been tested so far.
- **Results with the stand-in:** teaching works through the page (11 s the first time, then about 0.1 s each). On the same desk photo every taught item scores 0.96–0.99, but there are many wrong matches at 0.74–0.84. On the **room photo** (never taught) it's poor: 16 "lighters", including the curtain and chair, and no batteries. The stand-in rates everything as fairly similar.
- **Next:**
  1. Manoj: `uv pip install transformers`, then re-test with DINOv2.
  2. Manoj: take teaching photos *from the same viewpoint as the test photos* (3 photos with things moved, one phone face-down; teach **every** copy in each photo), plus 2 fresh test photos named `test_*.jpg`.
  3. Then tune the cut-offs on those. Ideas if still noisy: a size sanity check for a fixed camera, a "best minus margin" rule, more examples per thing.
- Gate: at least **9 out of 10** taught things found on *fresh* photos, with at most 1 wrong match per 20 questions.

**Roadmap after that** (details in `docs/BUSINESS.md`)

| Phase | What | Rough time (part-time) |
|---|---|---|
| 1 | Software on the Mac: teach-and-find, "look at this", shelf map with label reading (OCR), voice | 4–6 weeks |
| 2 | Head version 1: camera and projector on a motorised mount (or a fixed projector with a moving mirror); calibration; outline a target | 6–8 weeks |
| 3 | Setup day: survey, walkthrough matching, staff questions, change detection | 6–8 weeks |
| 4 | Mini-shop demo at home and a demo video | 2–3 weeks |
| 5 | Pilot at 1–2 real places | 2–3 months |

## Open issues
- The live window (`laser_eye/live.py`) freezes between requests because of a blocking `input()`.
- Possibly make "Look closer" default to off in the playground (it's slow and didn't help).
- `mobileclip2_b.ts` (253 MB, used by YOLOE) is kept out of git because it's over GitHub's 100 MB limit. Ultralytics re-downloads it if YOLOE is ever used again.

## Next step (agreed 18 Dec 2026)
The **cloud bake-off** (see `docs/SYSTEM_DESIGN.md`): Gemini Flash vs Gemini Pro vs SAM 3 + Gemini judge, on fresh photos. Waiting on Manoj for:
1. A Gemini API key (Google AI Studio) and a SAM 3 host key (Roboflow or fal.ai), saved as **cloud environment secrets**, not pasted in chat.
2. A way to get test photos into the cloud session (fresh photos plus the answer key). They must not be committed.

## Working in the cloud (web or phone sessions)
- **Not in the repo:** `.env` (API keys), `data/photos/` (private home photos), model weights (`*.pt`, `*.ts`), `runs/`.
- Tests run in the cloud: `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python opencv-python-headless numpy pillow pytest`, then `.venv/bin/python -m pytest -q` (36 passed on 18 Dec 2026).
- A cloud session **can't call Moondream or Gemini until the keys are saved as environment secrets**, and has none of Manoj's photos.
- The cloud session's web page (playground) is not reachable from a phone; that needs the Railway server (build step 2 in the design).
- Environment on the Mac: Python 3.12 venv made with `uv` (`uv venv --python 3.12 .venv`); always install with `uv pip install`, never bare `pip`.

## How Manoj likes to work
- A hobbyist builder who learns by building. Explain *why*, in plain words, step by step.
- Agree the plan before writing big chunks of code. For small fixes, just do them and say what changed.
- Run things yourself where you can and show results; don't hand over long command lists to type.
- Be honest about what is tested vs untested. No overclaiming.
- Budget is tight: free options first. Never suggest buying parts before the step that needs them.
