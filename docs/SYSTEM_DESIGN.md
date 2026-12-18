# Laser Eye: cloud-first system design

Written **18 December 2026**, from the plan agreed with Manoj. It is a design, not built code. Costs are rough estimates and need checking against current price lists.

## The rules this design follows

1. **The models run in the cloud, not on the Mac or the camera box.** The box at the site only captures, notices change and shows light.
2. **Watch only when something moves.** No continuous video to the cloud. The box uploads a photo only after motion or a visible change has settled.
3. **Don't lose features, and don't guess.** If the system isn't sure, it says so ("it's one of these two", "last seen here at 4:10 pm") instead of lighting the wrong thing.
4. **It learns.** Every teach and every correction is kept and used, at once (memory) and later (training).

## The big picture

```
 SITE (cheap box)                        CLOUD
 ───────────────                         ─────────────────────────────────────────
 camera ──► change detector ──photo──►  API (Railway)  ──► storage (Cloudflare R2)
            (runs on the box)            │                   photos, crops
 projector ◄────── "light here" ─────────┤
 mic ──► voice clip ─────────────────►   ├─► speech-to-text (Cloudflare Whisper)
                                         ├─► worker queue
 phone (teach / find / correct) ──────►  │     ├─ find candidates (SAM 3)
                                         │     ├─ fingerprints (DINOv2-class model)
                                         │     └─ judge when unsure (Gemini)
                                         └─► Postgres + pgvector
                                               shop map, sightings, fingerprints,
                                               corrections, review queue
```

- **The box** needs only a camera, a small computer (a Raspberry Pi class board is enough for change detection), the projector and the network.
- **The API** is password protected. It takes photos, questions, teach boxes and corrections. It holds no AI models itself; it calls the cloud models and the database.
- **The phone page** lets Manoj (later, shop staff) teach, ask and correct from anywhere.

## Event-driven watching

The box compares each new frame with the last "settled" frame, at low resolution.

1. Something changes (a hand, a person, an item moved).
2. Wait until the scene is still again for a few seconds.
3. Upload one full-resolution photo plus the changed region.
4. The cloud updates **sightings** only for that region: what is new, what is gone, what moved.

Why: almost all of the time nothing changes, so almost all of the time nothing is sent and nothing is paid for. A question ("where are my keys?") then usually needs no new vision call at all, because the latest sightings already know.

## Answering a question: the cascade

The system tries the cheapest, most reliable answer first and only goes further when it has to.

| Step | What it checks | Typical cost |
|---|---|---|
| 1. Shop map | "Where is it kept?" A known box or drawer for this item | Free (database lookup) |
| 2. Recent sightings | "Where was it last seen?" Results from the last change events | Free (database lookup) |
| 3. Fresh look | Take a photo now; SAM 3 proposes boxes for every object; each box is fingerprinted and compared with the taught examples in pgvector | One segmentation call plus fingerprints |
| 4. Judge | Only if step 3 is unsure (two close matches, or a score near the cut-off): send the top few crops plus the reference photos to Gemini and ask which, if any, is the item | One judge call |
| 5. Honest answer | Still unsure: light the top 2 and say so, or say where it was last seen and when | Free |

**The cut-offs come from measurement, not guesses.** A match is "sure" only when it clears a threshold set so that the test set has at most 1 wrong match in 20 questions.

## Two kinds of learning

### 1. Instant memory (no training)

- Teaching = drawing a box on a photo and naming it. The crop's fingerprint (a list of numbers that describes its look) goes into pgvector with the name.
- Finding = the nearest fingerprints win, compared with **both** the taught examples and "background" examples (things that are *not* any taught item). This is what `laser_eye/things.py` does today on the Mac; the cloud version puts the fingerprints in Postgres.
- **Every correction is stored as a hard negative.** "No, that's the TV remote, not my phone" saves that crop as *not-phone*. Next time, anything that looks like it is pushed away from "phone". This is how it stops repeating mistakes on the same day.

### 2. Weekly fine-tuning (with a test gate)

- Once a week, the fingerprint model is fine-tuned on all teaches and corrections, so the numbers it produces separate *your* things better.
- **Test gate:** the new model is run on a fixed test set (fresh photos never used for training). It replaces the old model **only if** it scores at least as well on finding *and* makes no more wrong matches. Otherwise the old model stays and the result is logged.
- After a swap, every stored fingerprint is recomputed with the new model (they must all come from the same model to be comparable).

## Global and private libraries

| | Global library | Private library |
|---|---|---|
| What | Common items: batteries, screwdrivers, phones, keys, cables | One customer's own items and their shop map |
| Who sees it | Every site | That site only |
| How items get in | A **review queue**: a person checks before an example is added | Directly, when the customer teaches |
| Used for weekly training | Yes | **Only if the customer opts in** |

A search looks in the private library first, then the global one.

## Data kept (Postgres)

- `sites`, `cameras`, `users`
- `photos` (pointer to the R2 file, time, camera, event id)
- `things` (name, site or global)
- `examples` (thing, crop pointer, fingerprint vector, model version, taught by, time)
- `negatives` (crop, fingerprint, "is not" thing, from which correction)
- `sightings` (thing, box on photo, score, time)
- `shelf_map` (thing, container, container outline in camera and projector coordinates)
- `questions` (text, answer, which cascade step answered, seconds, cost, was it corrected)
- `review_queue` (proposed global examples)

The `questions` table is how accuracy and cost are measured in real use, not just on test photos.

## Rough running cost per site

These are rough judgements, not quotes. Check current prices before any pricing promise.

- Quiet home or small shop (tens of change events a day, a few questions): about **₹1,000–2,000 a month**.
- Busy shop (hundreds of events a day): about **₹3,000–5,000 a month**.
- Server, database and storage are shared across sites and fall per site as sites are added.
- The biggest cost driver is the number of change events that need a fresh look. Steps 1–2 of the cascade cost nothing.

## How we choose the models: the bake-off

Before building the cloud pipeline, measure the options on Manoj's own photos (fresh test photos, the answer key in a file):

- **A:** Gemini Flash alone, given the reference photos of each taught item.
- **B:** Gemini Pro alone, the same way.
- **C:** SAM 3 boxes → fingerprints → Gemini Flash judge only when unsure.

Measured for each: things found, wrong matches, seconds per question, rupees per question. Target: **at least 9 out of 10 found, at most 1 wrong match in 20 questions.**

Needs: a Gemini API key (Google AI Studio) and a SAM 3 host key (Roboflow or fal.ai), saved as cloud secrets, and the test photos available to the cloud session.

## Build order

1. Bake-off (above). Picks the models.
2. Railway API + R2 + Postgres with pgvector; the phone page for teach / find / correct. No box yet: photos come from the phone.
3. Move `things.py` matching into the API (pgvector instead of files), with corrections as hard negatives.
4. The box: change detection and upload on a small board; the projector shows the answer.
5. Weekly fine-tuning with the test gate.
6. Global library and review queue (needed once there is a second site).
