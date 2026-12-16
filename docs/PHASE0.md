# Phase 0: eyes and brain, on screen

**Goal:** prove the box can find things in your own room before any money goes into hardware.
**Time:** 10 days. **Cost:** ₹0. **Output:** dots drawn on the S22's photos, plus a scored comparison of four models.

**Gate 0 (to unlock Phase 1):** on 20 fresh live questions, the box finds at least 90% of the things,
with at most 1 false dot per 20 questions.

Master plan: [AI Laser Eye — Research & Master Plan v1](https://claude.ai/artifact/PKU43dsT8cKbtiLKjqc7yo)

---

## The 10 days

| Day | Do | Command | Done when |
| --- | --- | --- | --- |
| 1 | Accounts + install + mount the phone | see "Day 1 setup" | `tools.capture` saves a 4K photo |
| 2 | Take 50 test photos | `python -m tools.capture` | 50 photos in `data/photos` |
| 3 | Label the answer key | `python -m tools.label` | every photo × every thing clicked |
| 4 | Bake-off on the Mac | `python -m tools.bakeoff --finder yoloe --grid 1` (then `--grid 2`, `--grid 3`, and `--finder moondream`) | 4 prediction files in `results/` |
| 5 | Bake-off on Kaggle | `notebooks/kaggle_bakeoff.ipynb` (SAM 3, Grounding DINO) | 3 more prediction files |
| 6 | Score + look at mistakes | `python -m tools.score results/preds_*.json --show yoloe_g2` | `results/report.md` + review pictures |
| 7 | Pick the winner | write the leaderboard into the master plan | one finder chosen, one runner-up |
| 8 | Live home finder (typed) | `python -m laser_eye.live` | "where are my car keys" shows a dot |
| 9 | Voice + memory + safety | `python -m laser_eye.live --voice` | hidden keys answered with "last seen"; no dot near a head |
| 10 | Gate 0 test | 20 new questions, fresh placements | Gate 0 pass or fail, written down |

---

## Day 1 setup

**Accounts (all free):**

1. **Hugging Face**: sign up, then request access to SAM 3 at https://huggingface.co/facebook/sam3.
   Approval can take a while, so do this first. Create an access token (Settings → Access Tokens, "read").
2. **Kaggle**: sign up and verify your phone number (needed for GPU and internet in notebooks).
   Add two secrets in a notebook (Add-ons → Secrets): `HF_TOKEN` (from step 1) and `GITHUB_TOKEN`
   (a GitHub fine-grained token with read access to this repo).
3. **Cloudflare**: sign up, copy your Account ID, create an API token with the "Workers AI" permission (used for voice).
4. **Moondream**: sign up at https://moondream.ai and create an API key (free monthly credits).

**Mac:**

```bash
git clone https://github.com/julydeath/laser-eye.git
cd laser-eye
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-mac.txt
cp .env.example .env      # then fill in the camera URL, Moondream and Cloudflare keys
pytest                    # all tests should pass
```

**Phone (S22 Ultra):**

1. Settings → Battery → turn on battery protection (stops charging at 85%; the phone will be on charge all day).
2. Install **IP Webcam** from the Play Store. In its settings: photo and video resolution = highest; focus mode = fixed or infinity
   if offered; keep zoom at 1x. Tap **Start server** and put the address it shows into `.env`.
3. Mount the phone as high as you can (top of a cupboard, a wall corner, or the ceiling), looking down at the room, main 1x lens.
   Do not move it again until Day 10: the photos and the live test must see the same view.
4. Test: `python -m tools.capture` → press Enter → a photo appears in `data/photos`.

---

## Day 2: the photo set (50 photos)

The bake-off is only as good as these photos. Make them hard and varied.

- **Things:** car keys, TV remote, phone, wallet, 15–20 bottle caps, a water bottle (the list is in `data/queries.txt`).
- **Places:** open floor, table, bed, sofa, a shelf, a cluttered corner, half hidden under paper or cloth.
- **Light:** ~15 photos in daylight, ~15 with evening lamps, ~10 with tube light, ~10 dim.
- **Empty checks:** in about 1 photo in 5, leave a thing out entirely. Dots on missing things are false dots, and false dots break trust.
- **People:** in ~10 photos, a person stands or sits in view (tests the no-aim rule later).
- **Caps:** in ~15 photos, scatter 10–20 caps at once (tests "show me every cap").

Between photos, move at least three things. Do not tidy the room for the camera.

## Day 3: labelling

`python -m tools.label` shows each photo once per thing. Click the centre of each object; press `n` when done.
No clicks + `n` means "not in this photo". `q` saves and quits; running it again continues where you stopped.
About 300 decisions, roughly 1.5–2 hours. Labels go in `data/labels.json` (coordinates only, safe to commit).

## Days 4–6: the bake-off

| Finder | Runs on | Why it is in the race |
| --- | --- | --- |
| `yoloe` grid 1, 2, 3 | Mac | Fastest; can run on every frame. Tiles (grid 2 or 3) help tiny things |
| `moondream` | Moondream cloud (free credits) | Built for pointing; too big for 8 GB |
| `sam3` | Kaggle GPU | Finds every instance of a concept |
| `gdino` grid 1, 2 | Kaggle GPU | Strong on small and crowded objects |

Scoring: a dot is correct if it lands within 1.5% of the photo width of a labelled centre (about 58 px on a 4K photo).
Each labelled object can be claimed by one dot only. The report gives, per finder: recall (share found),
precision, false dots per 20 questions, and time per photo. `--show <finder>` saves pictures:
green = correct dot, red X = false dot, amber ring = missed object. **Look at the pictures**, not only the numbers:
they show *why* a model fails (too small, too dark, confused by a similar thing).

Tuning knobs before re-running: `--grid` (more tiles = smaller things found, slower), `--min-score` in scoring
(drops weak dots: fewer false dots, more misses).

## Day 7: decide

Pick the finder with the best recall that still has ≤ 1 false dot per 20 questions. If two are close, prefer the one that
runs on the Mac (no cloud, works offline, faster). Write the leaderboard into the master plan's "Perception models" section.

## Days 8–9: the live home finder

`python -m laser_eye.live` (add `--finder moondream` if Moondream won).

- **Requests:** "where are my car keys", "show me every bottle cap", "how many bottle caps", "find the tv remote".
- **Memory:** every 5 minutes the box photographs the room and logs where it saw the watchlist things. If the keys are hidden
  when you ask, it answers "last seen at 9:40" and shows an amber dot at that spot.
- **Safety:** dots inside a zone around a person's head are not drawn; you see a red X and a note instead.
- **Voice:** `--voice`, then type `v` + Enter and speak for 4 seconds (Mac mic, Cloudflare Whisper). The answer is spoken
  with the Mac's built-in voice.
- **Test without the phone:** `python -m laser_eye.live --files data/photos/*.jpg`.

## Day 10: Gate 0

Place things in new spots (not used in the photo set). Ask 20 questions aloud: about 10 "where is", 5 "show me every", 5 for
things that are not in the room. Record each answer in a table: right / wrong dot / missed. Pass = at least 90% found and at most
1 false dot. Pass → Phase 1 (one real laser dot). Fail → the review pictures say what to fix (more tiles, better light, a
fine-tuned model) before spending money.
