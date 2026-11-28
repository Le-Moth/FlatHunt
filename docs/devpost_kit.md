# Devpost kit (T8.3)

What is ready in the repository, and what only the team can do.

## Checklist

| Item | Status | Where |
|---|---|---|
| A1.2 model benchmark (Qwen 3.8 27B vs. 2 alternatives) | Script ready; **run it live** | `python -m evaluation.run_model_benchmark` → `evaluation/results/model_benchmark.md` |
| A3.1 accuracy on 100 listings | Script and dataset ready; **run it live** | `python -m evaluation.run_accuracy_eval` → `evaluation/results/accuracy_report.md` |
| R2.1–R2.4, R3.1–R3.2 | Pass offline; **run once live** | `FLATHUNT_LIVE_EVAL=1 pytest evaluation` |
| A3.2 Known limitations | Done | README → Known limitations |
| A4 human review | Draft log; **add your own words** | `docs/A4_review_log.md` |
| V1 interviews | **To do** | Template below |
| V2 time and error comparison | **To do** | Protocol below |
| Demo video (3 min) | **To do** | Script below |

Do not publish oracle results (`*_oracle*` files): they only prove the
evaluation code works.

## V1: tenant interviews (5–10)

Ask each person (record answers, anonymise names):

1. When did you last look for a flat to rent? In which city?
2. How many listings did you seriously compare? How did you compare them (notes, spreadsheet, memory)?
3. Did a flat end up costing more than the listing said? What was the surprise (utilities, agent fee, deposit, commute)?
4. Did you meet "no contract", "first and last month", "cash only", or a paid viewing? What happened?
5. How long did comparing take? What was the most annoying part?
6. Would a tool that shows the true monthly and move-in cost with the quote from the listing help? What would make you trust it?

| # | Who (anonymised) | City | Listings compared | Biggest surprise | Quote worth using |
|---|---|---|---|---|---|
| 1 | | | | | |

Also collect 3–5 real listings (screenshots or text) with personal data removed.

## V2: manual comparison vs. FlatHunt

Same 10 listings, two methods, one person per method if possible.

1. **Manual:** a spreadsheet with rent, utilities, deposit, agent fee, move-in cash, monthly total, commute. Start a timer; stop when every cell is filled or marked unknown.
2. **FlatHunt:** paste the same 10 listings (two projects of 5, or 6 + 4), add the same places, run the analysis. Same timer.
3. Count errors against the gold values you agreed on beforehand: wrong number, 0 instead of unknown, missed hidden cost, missed risk.

| Method | Time (min) | Wrong numbers | 0 used for unknown | Missed hidden costs | Missed risks |
|---|---|---|---|---|---|
| Manual spreadsheet | | | | | |
| FlatHunt | | | | | |

Comparison with other tools: fill in only what you have checked on each
tool's own site, with the date you checked.

| Feature | FlatHunt | AptCompare | Manual calculator |
|---|---|---|---|
| Reads listing text / photos | yes | | |
| Every number linked to a quote | yes | | |
| Unknown costs shown as unknown, not 0 | yes | | |
| Move-in cash split (refundable / non-refundable) | yes | | |
| Commute time priced | yes | | |
| Local landlord and realtor practices | yes (RAG) | | |

## Demo video script (3:00)

| Time | Show | Say |
|---|---|---|
| 0:00–0:25 | A real listing with "all inclusive" in the title and "utilities separate" below | "Rent is not the cost. Listings hide utilities, fees and deposits, and every city has its own tricks." |
| 0:25–1:00 | Step 1 → Load demo set (or your own 3 listings, one as a photo); Step 3 progress | "Qwen reads each listing, every number must quote the original text, and a local knowledge base flags practices like no contract or the last month instead of a deposit." |
| 1:00–1:40 | Table: move-in cash split, monthly cost, an amber unknown; fill it in → "Confirmed by you" | "Unknown is never zero. Call the landlord, type the real value, everything recalculates." |
| 1:40–2:20 | Chart and sliders; raise commute; read the explanation | "Move a priority and the ranking explains itself: B is now first because…" |
| 2:20–2:45 | Click a red flag → quote highlighted; point at Deal Score vs. Data Confidence | "Every risk shows its source. Deal Score says how good it looks; Data Confidence says how much of that is proven." |
| 2:45–3:00 | Accuracy report numbers (live run) | "Tested on 100 labelled listings and three models. FlatHunt: your true cost of renting." |
