# Notes for Claude

Read **`HANDOFF.md`** first: it holds the current state, the decisions and the next step. Then `docs/BUSINESS.md` for the product and market plan.

## Rules
- Never commit secrets (`.env`) or the files in `data/photos/` (private home photos). Both are git-ignored.
- Don't commit model weights (`*.pt`, `mobileclip*.ts`). GitHub rejects files over 100 MB.
- Install Python packages with `uv pip install`, never bare `pip`.
- Agree the plan with Manoj before big code changes; explain why, in plain words; be honest about what's tested.
- Keep `HANDOFF.md` up to date when something important changes, so work can continue from any device.
