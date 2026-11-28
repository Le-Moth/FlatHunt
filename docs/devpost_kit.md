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

## How to try it (paste into Devpost)

> FlatHunt is free and runs on your own computer; it is not hosted online.
> 1. Install Python 3.11+ from python.org (Windows: tick "Add python.exe to PATH").
> 2. Download the ZIP from https://github.com/Le-Moth/FlatHunt (green Code button → Download ZIP) and unzip it.
> 3. Get a free Groq API key: sign in at https://console.groq.com/keys, click "Create API Key", copy it (starts with gsk_, shown once). No credit card is needed.
> 4. Double-click `start_windows.bat` (Mac/Linux: `bash start_mac_linux.sh`). Paste the key when asked; the browser opens FlatHunt.
> 5. Press "Load demo set" to try it with three sample flats.
> Full guide with troubleshooting: docs/QUICKSTART.md.

## Demo video script (≈3:45, limit 4:00)

Rules: every `{...}` is a real measurement from the repository or your
interviews. If you have not measured it, cut the sentence; do not estimate.
Record the whole flow live with the real model (no mocked answers).

| Time | Rubric | Show | Say |
|---|---|---|---|
| 0:00–0:20 | V1.1, V1.2, V3.1 | A real listing: "all inclusive" title, "utilities separate" below | "In Tbilisi the price in a listing is rarely the price you pay: separate utilities, a 50% agent fee, 'first and last month', no contract. {M} of the {N} renters I asked were surprised after moving in. FlatHunt is free and runs on your own computer: one double-click and a free Groq key." |
| 0:20–0:55 | R1.1, R2.1 | Step 1 (one listing as a screenshot) → Step 2 → Step 3 progress → result | "I add three listings — this one is just a screenshot, read by a vision model — my university, my budget, and what an hour of my time is worth. First result: 1,400 lari, utilities separate, agent fee 50%. Expected: a 700-lari fee and utilities unknown. That is exactly what we get: 3,500 to move in, and only 1,400 comes back." |
| 0:55–1:25 | A2.1, A1.1, A1.2 | `evaluation/results/model_benchmark.md` | "Qwen 3.8 27B turns each listing into a strict JSON schema at temperature zero, and every value must quote the listing. Python then checks each quote: no quote, no fact, and unknown is never zero. On the same 25 listings, Qwen against {model B} and {model C}: {the measured result and why Qwen was chosen}." |
| 1:25–1:50 | A3.1, A3.2, A2.2 | `evaluation/results/accuracy_report.md` | "On 100 labelled listings: {x}% of money fields, {y}% of quotes exact, {z}% of missing terms kept unknown. Trust numbers that carry a quote; arithmetic is Python, not the model. Transit times are estimates, the listings are synthetic, and risk notes are market practice, not legal advice." |
| 1:50–2:15 | V2.1, V2.2, D4.1, D4.2 | Chart → raise "Commute time" → explanation → click a red flag (quote highlights) | "Cost against commute; raise a priority and the ranking explains itself. Click a risk and its exact words light up. Ten listings took me {X} minutes in a spreadsheet with {Y} mistakes, and {Z} minutes here." |
| 2:15–2:27 | R2.2 | A weekly-price listing and a USD listing in the table | "Second case: a weekly price and a dollar price. Expected: converted to a month, currency kept. 260 lari a week times 4.33 is 1,125.80 a month — and that is what we get." |
| 2:27–2:39 | R2.3 | Same three listings analysed again in a new comparison, side by side; or the green `FLATHUNT_LIVE_EVAL=1 pytest evaluation -k repeatability` output | "Same listings, analysed again: identical numbers, flags and ranking." |
| 2:39–2:51 | R2.4 | The complex two-language listing | "A hard one: two languages, two different prices, no contract. FlatHunt does not guess — it flags a contradiction, keeps the rent unknown, and drops Data Confidence." |
| 2:51–3:05 | R3.1, R3.2 | Upload a .zip as a photo → error; analyse two flats, switch Wi-Fi off, add a third → error → Wi-Fi on → "Retry failed only" | "A broken file: a clear error, my other flats stay. A different failure — the AI service drops mid-analysis: finished flats are kept, and 'Retry failed only' continues." |
| 3:05–3:25 | A4.1, A4.2 | The fixing commit / test for the issue you checked | "{One case you checked yourself, e.g.: the AI-written code counted 'first and last month' as three months at move-in. I compared it with the spec, fixed it, and a test now guards it.}" |
| 3:25–3:45 | D1.1, D2.1, D3.1 | The comparison table | "One visual language: green confirmed, amber unknown, red conflict, blue confirmed by you. Unknown cells are one click from fixing: call the landlord, type the number, and everything recalculates. FlatHunt: don't find the cheapest listing — find the cheapest flat." |

Before recording R2.2, check the real numbers on screen. The weekly example
above is listing L021 from `evaluation/dataset_100_labeled.jsonl`
(260 GEL per week × 4.33 = 1,125.80 per month); paste that listing, or say the
numbers you actually see.
Before recording R2.3 with the real model, run the repeatability test live: if
the model's answers differ between runs, say so honestly; the Python part is
deterministic.
