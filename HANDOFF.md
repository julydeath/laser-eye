# Laser Eye: handoff (read this first)

Last updated: **17 December 2026**. This file is the working context for any Claude session, on the Mac, on the web or on the phone. Then read `README.md`, `docs/PHASE0.md` and `docs/BUSINESS.md`.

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
- Always-on watching must run **locally**; the cloud only handles rare hard questions (cost).

## Where things stand

**Done and tested**
- `laser_eye/finders/moondream_cloud.py`: Moondream cloud finder with retries and backoff (the free tier returns HTTP 429s and drops connections), at most 2 calls in flight, a 60 s socket timeout, and parallel tiles.
- `laser_eye/zoom.py`: "look closer" ladder (tiles → zoomed crops → re-check). Covered by `tests/test_zoom.py`.
- `tools/playground.py`: a local web page to pick any photo and ask anything. Run `python -m tools.playground` and open http://127.0.0.1:8765.
- Whisper on Cloudflare transcribed a synthetic clip correctly. **The real microphone is untested.**
- `pytest`: **27 passed** (no models or network needed).

**What testing on Manoj's own photos showed (Nov–Dec 2026)**
- Moondream finds big things but **doesn't know what small things are**: it missed the car keys and both coin cells, swapped the wallet and phone, and in the room photo found only large objects.
- "Look closer" didn't help, because the same model checks itself.
- **FastSAM-s** (class-agnostic boxes; `FastSAM-s.pt` is local and git-ignored) boxed **every** desk item, including the coin cells and the key fob, in 3.8 s on MPS. This is the first half of "teach it my things".

**Next: "teach it my things" (half built, waiting on Manoj)**
1. FastSAM proposals on tiles → **DINOv2-small** fingerprints → compare with enrolled examples. Each box goes to the thing it looks most like, so the phone and wallet can't both win the same box. Untaught names fall back to Moondream.
2. Teaching in the playground: draw a box, type a name; examples saved to `data/things/` (git-ignored).
3. **Manoj to do:** `uv pip install transformers`; take 3 teaching photos with things moved between shots and one phone face-down, plus 2 test photos named `test_*.jpg`, all in `data/photos/`.
4. Gate: at least **9 out of 10** taught things found on *fresh* photos.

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

## Working in the cloud (web or phone sessions)
- **Not in the repo:** `.env` (API keys), `data/photos/` (private home photos), model weights (`*.pt`, `*.ts`), `runs/`.
- So a cloud session can read and edit code and docs and run `pytest` (after installing requirements), but **can't call Moondream** (no key) **or test on Manoj's photos.** Model runs happen on the Mac.
- Environment on the Mac: Python 3.12 venv made with `uv` (`uv venv --python 3.12 .venv`); always install with `uv pip install`, never bare `pip`.

## How Manoj likes to work
- A hobbyist builder who learns by building. Explain *why*, in plain words, step by step.
- Agree the plan before writing big chunks of code. For small fixes, just do them and say what changed.
- Run things yourself where you can and show results; don't hand over long command lists to type.
- Be honest about what is tested vs untested. No overclaiming.
- Budget is tight: free options first. Never suggest buying parts before the step that needs them.
