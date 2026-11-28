# A4: review log of AI-assisted development

FlatHunt was built with an AI coding assistant. Every stage was checked by
automated tests, a browser run of the user flow, and code review. These are
real defects that this checking caught in AI-written code, with the fix and
the test that now guards it. Each is visible in the git history.

> For the Devpost A4 criterion, describe in your own words at least two cases
> **you** reviewed yourself. Use the entries below as a starting point only for
> cases you actually checked.

| # | Stage | What was wrong | Why it matters | Fix | Guarded by |
|---|---|---|---|---|---|
| 1 | 4 | "Pay first and last month" could be counted as 3 months at move-in (advance of 2 months + last month prepaid). | Move-in cash would be overstated by a full month's rent. | The prepaid last month is counted once, as "last month prepaid". | `tests/test_true_cost_engine.py::test_first_and_last_month_are_not_double_counted` |
| 2 | 3 | Retrieval ranked a medium "utilities by meter" card above a high-severity "no contract" card in a busy listing. | The most serious risk was not shown first. | Severity bonus for ranking only; the 0.25 relevance threshold is unchanged. | `tests/test_market_rag.py::test_severe_risks_outrank_minor_ones_in_busy_listing` |
| 3 | 5 | A generic RAG card ("hidden commission") suppressed the concrete Python flag "agent fee 600 GEL". | The user lost the actual amount. | Dedupe only by (category, quote), as the spec says. | `tests/test_red_flag_radar.py::test_python_flags_keep_their_numbers_next_to_rag` |
| 4 | 5 | The "long minimum term" flag borrowed the lease quote ("No contract") and was merged away as a duplicate. | A real risk disappeared silently. | The flag carries no borrowed quote. | `tests/test_red_flag_radar.py::test_long_minimum_term_is_a_contract_flag` |
| 5 | 6 | On recompute, a RAG card could lose a merge to a Qwen risk with the same quote and vanish from the database with its knowledge-base id. | Local-practice advice disappeared after any edit. | A RAG card always survives a merge and takes the higher severity. | `tests/test_red_flag_radar.py::test_qwen_risk_with_same_quote_as_rag_is_merged` |
| 6 | 7 | After "Load demo set", the "Next" button stayed disabled. | A first-time user was stuck on step 1. | "Next" saves drafts itself and explains what is missing. | Browser run of the full flow |
| 7 | 7 | The comparison grid was 845 px wide on a 390 px phone. | The page scrolled sideways on mobile. | `minmax(0, 1fr)` and `min-width: 0` on grid children. | Browser run at 390 px |
| 8 | 8 | An English listing with two Russian sentences was detected as `en`, not `mixed`. | Spec scenario R2.4 (two languages) was mislabelled. | A second script with ≥ 10 % of letters means `mixed`. | `tests/test_input_cleaner.py::test_english_listing_with_russian_sentences_is_mixed` |

Rules that were designed in from the start and are enforced by tests rather
than trusted to the model: **no evidence, no fact** (unverified claims are reset
to `unknown`), **unknown ≠ 0**, the refundable deposit is never an annual cost,
and no mock data on an AI outage.
