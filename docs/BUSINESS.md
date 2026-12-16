# Laser Eye: product and business plan (December 2026)

A summary of the planning chats from 16–17 December 2026. Prices come from Indian online listings at that time. They are **estimates for thinking with, not quotes.** The odds are judgement, not data.

## 1. What real places look like (from reference photos)

| Place | What's there | Can a camera see the item? |
|---|---|---|
| Koti electronics shops | Narrow shop, glass counter, walls of small boxes and packets floor to ceiling; staff fetch things | No, only box fronts and labels |
| Auto-parts shops | Metal racks of branded cardboard boxes, plus bins | Mostly no, boxes with part numbers |
| Medical stores | Walls of cubby-holes and small drawers | No, drawer fronts only |
| Hardware shops | Very cluttered: piles, hanging items, sacks | Partly |
| College labs | Benches with kits and meters; parts in cupboards | Yes on benches, no in cupboards |
| Makerspaces (e.g. T-Works) | Pegboard tool walls, bin walls, workbenches | Yes |

**Key insight:** in most shops the item is hidden and only its container is visible. So Laser Eye needs a **shelf map** (which box holds what) as well as **object finding** (loose things).

## 2. Product design answers

- **Tightly packed items:** a projector outlines the exact drawer or box. At 1–2 m a projector pixel is about 1–2 mm, so precise outlines are possible.
- **Placement:** for room-shaped shops, **one head in the middle of the ceiling**; it rotates to face any wall. For aisle-shaped stores, one head per aisle.
- **Brightness:** a projector lighting a whole wall adds only about 400 lux (4000 lm over about 10 m²), roughly equal to shop lighting. A **small projector aimed at a small patch** (on a pan-tilt, or a fixed projector with a moving mirror) is cheaper *and* much brighter.
- **Places the projector can't reach** (inside drawers, behind boxes, under the counter, the back room):
  1. Light the nearest drawer front or door, and say the rest out loud.
  2. Once it's opened, look inside and outline the item.
  3. Show the setup-day photo with the spot circled, on a phone or screen.
  4. Add a second head for big back rooms.
- **Never project onto a face:** detect people and blank out the area around them.
- **Setup day for existing shops** (about a day, done while closed):
  1. Head survey of every wall at several zoom levels: split into containers, read labels.
  2. Handheld phone walkthrough: close-ups matched back to spots on the map.
  3. Question round: staff name only the unknowns, by voice in Telugu, Hindi or English.
  4. Optionally import the shop's billing item list.
- **Afterwards:** a nightly re-survey and live change detection. It asks "what's this new box?" and updates every time staff confirm a pick.
- **3D model:** because the head stays in one place and only rotates, a **direction map is enough for pointing.** A full 3D twin (research such as [ConceptGraphs](https://concept-graphs.github.io)) is a later "wow" layer.
- **"Look at this":** hold an item up to identify it, or to light where it belongs. Tiny parts may need a close-up "look here" spot on the counter.

## 3. Cost to build (parts only, Dec 2026 estimates)

| Part | Shop box | Makerspace zone |
|---|---|---|
| Camera | Phone or 4K fixed: ~₹5–8k | PTZ zoom camera: ₹30k (4MP) to ₹60k (4K, 20–30×) |
| Projector | 4000 lm: ~₹30–35k | 4000–5000 lm: ~₹30–45k |
| Brain | Jetson Orin Nano Super ~₹30–33k, or Raspberry Pi 5 + AI HAT+ ~₹20k (more conversion work) | Jetson ~₹30k |
| Mount, case, mic, speaker | ~₹3–5k | ~₹5–10k plus install |
| **Total** | **~₹70–80k** (≈₹35–45k with a small aimed projector and the Pi) | **~₹1–1.5 lakh** |

Cloud vision costs about ₹0.17 per Moondream call. That's fine for occasional questions, but **all-day cloud watching would cost about ₹1,000 a day per box**, so watching must be local.

**Demo rig budget:** about ₹1–1.5 lakh, using the S22 Ultra and the Mac first and 3D printing or laser cutting at T-Works. Keep ₹2 lakh or more in reserve.

## 4. Pricing ideas (to be tested in interviews)

| Customer | Model | Rough price |
|---|---|---|
| Small shop | Monthly rental (they won't pay upfront) | ~₹2,500–3,500/month (cheaper build) to ~₹4,000–6,000/month (full build) |
| Big shop, warehouse, company stockroom | Per zone plus subscription | ~₹1.5–3 lakh per zone + ₹3–5k/month |
| Makerspace, college lab | Per studio plus subscription | ~₹2.5–4 lakh per studio + ₹5–10k/month |

Rule of thumb: sell hardware at 2–3× the parts cost. Shops compare the price with **a helper's monthly salary**.

## 5. Customer discovery (Hyderabad)

Places to visit:
- **Gujarati Galli, Koti** (electronics components). Go here first.
- **T-Works**, Raidurg (makerspace studios; good as a free pilot and showcase, not a first sale).
- **Siddiamber Bazaar and Ranigunj** (auto parts).
- **Jagdish Market, Abids, and Charminar** (mobile repair).
- Later, incubators: T-Hub, IIIT-H CIE, IIT-H iTIC.

How to approach: go at a quiet hour, buy something small first, and ask about what already happened, not about the idea:
1. Who finds a part when a customer asks, and how?
2. What was the last slow find?
3. Have you ever said "not available" when it was actually there?
4. How long does a new helper take to learn where things are?
5. What have you tried (labels, a register, software)?
6. What does a helper earn per month?
7. Is stock in boxes or loose? Are the boxes labelled? Who puts new stock away? How often does the layout change?
8. **Last:** would a box that lights the item when you say its name help? What would it be worth?

Aim for about 10 shops over two weekends. "Nice idea" means nothing; "when can I try it?" means something.

## 6. Grants

- **DST NIDHI-PRAYAS:** up to ₹10 lakh for hardware prototypes, via IIIT-H CIE. **You must apply before the prototype is finished.** The 2025 calls have closed; ask about the next one.
- **Startup India Seed Fund:** up to ₹20 lakh through an incubator. Needs a DPIIT-registered company under 2 years old.

## 7. Honest scorecard (out of 10)

| Area | Score |
|---|---|
| Wow factor / demo | 9 |
| Timing (vision AI just got good and cheap) | 8 |
| Differentiation (no wiring, sets itself up, voice) | 7 |
| Pain solved | 6 |
| Demo is technically possible | 7 |
| Works reliably in messy real shops | 4 |
| Market size | 6 |
| Small shops' willingness to pay | 3 |
| Labs and companies' willingness to pay | 6 |
| Ease of selling and installing | 3 |
| Hard to copy | 4 |
| Founder–market fit today | 4 (fixable with a sales or industry partner) |

Overall: **product idea about 6.5/10; as a startup today about 5/10.**

**Odds for the shop version:** working demo in 6–9 months ~70% · real pilot within 12 months ~45% · 5 or more paying customers in 2 years ~20% · still running in 5 years ~5% · big success ~1%.

## 8. Strategic option: factory assembly benches

The same head pointed at **manual assembly benches**: teach a task by doing it once, and the projector lights the right bin and outlines where each part goes, while the camera checks every step.
- Controlled environment, so the tech is far more reliable. A fixed projector over a 1 m bench is very bright.
- Many stations per factory, so one sale grows by itself.
- Proven abroad: [LightGuide](https://www.automate.org/companies/lightguide) reports customers cut training time by 75% (vendor claim). [Drishti](https://www.cbinsights.com/company/drishti-technologies), which does AI video of assembly lines, was acquired in 2023.
- Tailwind: India's electronics production grew [from ₹11.3 to ₹13.1 lakh crore in one year](https://pib.gov.in/PressReleasePage.aspx?PRID=2199336).
- Odds: still running in 5 years ~12–15%, big success ~3–4%. Biggest risk: factory sales without contacts.

Manoj's position (17 Dec 2026): build the box first, then sell it wherever it fits (shops, businesses, labs), in cheaper and bigger models.

## 9. What raises the odds most
1. A partner who sells (retail, distribution or industry).
2. Pick one niche early.
3. Charge something, even a little, from the first real users.
4. Apply for NIDHI-PRAYAS during phase 2.
