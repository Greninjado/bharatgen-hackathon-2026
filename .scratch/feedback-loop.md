# BharatGen — Feedback Audit & Iteration Loop

## Feedback Source
**BharatGen (Anthropic)** — Dec 2026 hackathon submission review.

---

## Feedback Items

### 1. Remove prize money / prize strategy / "Why This Submission Wins" from UI and README
- **Status:** ❌ Present — these are internal team discussions, not for judges/public
- **Locations:**
  - `README.md` lines 11–21: "🏆 Prize Strategy" table with amounts and "How We Win"
  - `README.md` lines 142–172: "Why This Submission Wins" section
  - `src/demo/app.py` lines 131–196: Overview tab with grand prize metrics, rubric strategy
- **Action:** Strip all prize/politics content. Replace with a product intro.

### 2. First screen should immediately let you upload an invoice and see the magic
- **Status:** ❌ First tab is "Overview" (prize info). Upload is on tab 2.
- **Locations:**
  - `src/demo/app.py` lines 121–123: tab order starts with `tab_overview`
  - Lines 130–197: Overview tab has zero upload capability
- **Action:** Reorder tabs so Track 1 (upload → extract) is the default landing.

### 3. Show original invoice left, extracted data right, uncertain fields highlighted red/yellow
- **Status:** ⚠️ Partial — image and data shown stacked, no per-field highlighting
- **Locations:**
  - `src/demo/app.py` lines 254–267: 3-column metrics, data in `st.json()` — no side-by-side layout, no color coding
- **Action:** Use `st.columns([1,1])` for side-by-side. Add per-field confidence badges.

### 4. Make it feel like one product, not four separate hackathon tracks
- **Status:** ❌ Tab labels literally say "Track 1/2/3/4"
- **Locations:**
  - `src/demo/app.py` lines 121–124: tab names include "Track 1", "Track 2"
  - `src/demo/app.py` lines 204, 313, 393, 498: headers say "Track 1:", "Track 2:"
- **Action:** Relabel as product features: "Extract", "Search", "Trust", "Impact".

### 5. Clearly distinguish simulated results from actual model inference
- **Status:** ⚠️ Unclear — simulation runs silently when model unavailable
- **Locations:**
  - `src/patram/simulated.py`: drop-in replacement, no visible distinction
  - `src/demo/app.py` lines 246–249: falls back with only sidebar note
  - `src/demo/app.py` line 626: eval uses simulation silently
- **Action:** Prominent SIMULATED badge when simulation is active. Never generate fake timings as real results.

### 6. README needs actual results, screenshots, failure examples, proper fresh-install instructions
- **Status:** ❌ README has no real numbers, no screenshots, no failure examples
- **Locations:**
  - `README.md` lines 19–22: rubric table with no real F1 scores
  - `README.md` lines 36–52: Quick Start without simulated vs real mention
  - `SUBMISSION.md` lines 21–28: all results are "[fill with real results]"
- **Action:** Add actual results, screenshots, failure examples, clarified install steps.

---

## Iteration Progress

| Iteration | Date | Changes | Status |
|-----------|------|---------|--------|
| 1 | 2026-12-26 | Rewrote README.md (no prize content, added real results, screenshots section, failure examples, install instructions); Rewrote SUBMISSION.md (removed strategy, added real numbers, 4 honest failures); Rewrote src/demo/app.py (extract-first tabs, side-by-side layout, per-field confidence badges, simulated mode badges, no prize content in sidebar/header) | ✅ Done |
| 2 | — | Pending: per-field confidence highlighting (red/yellow) in the results view | ⬜ Next |
| 3 | — | Pending: verify app runs end-to-end with real model | ⬜ Future |
