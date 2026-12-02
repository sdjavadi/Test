# TPPP Prospect Finder: handoff

Branch of the PKG work for the **TPPP prospect app**: outside companies (counterparties) that move money like
third-party payment and payroll processors. The general prospect app is a separate branch
(`claude/PKG_prospect_finder_handoff.md`).

**To start the new chat:** attach `tppp_finder_v3.zip` and say "TPPP Prospect Finder: see the handoff doc
`claude/PKG_tppp_finder_handoff.md`."

## Status
- App draft 2 built and tested on synthetic data; the user has run it on real data (evidence table in use).
- Team explainer for the TPPP team: `tppp_prospect_finder_explained.html` (in the zip).
- Meeting with the TPPP team was around 2026-10-22. Prospecting use is pending the permissible-use review.

## Environment and hard rules
- Impala read-only via `dbi` (same call as the prospect app); Spark notebooks build tables.
- scikit-learn is available in the Streamlit environment.
- Reserved words (`month`, `dir`, `scope`) backticked. No `$` in Jupyter markdown.
- Outside research uses names only; the key file (row_id ↔ ent_id, salted with `RESEARCH_SALT`) stays inside PNC;
  sign-off needed before any file leaves the bank. Account numbers masked.

## Files (in the zip)
| File | What it holds |
|---|---|
| `tppp_core.py` | features, universe query, screen, registered matching, examples, model, reliability, explanations, review and research files (no Streamlit) |
| `app.py` | main page (Settings, KPIs, Filters, tabs List / Map / Explore / Examples / How the score works / Reviews / Export and research) and counterparty page (TPPP view with review form and "Next to review", then the shared tabs) |
| `cpty_view.py` | shared counterparty page: Network, PNC clients, Accounts/banks/names, Month by month |
| `prospect_core.py` | identical copy of the prospect app's core (queries for one counterparty, search, graphs) |
| `pkg_tppp_cpty_evidence.ipynb` | Spark notebook building the optional `pkg_tppp_cpty_evidence_monthly` table |
| `tppp_prospect_finder_explained.html` | team explainer with toy examples |
| `README.md` | user-facing notes |

## Method (short)
- Universe: ≥ 5 PNC clients a month, ≥ 2 active months. Screen: ≥ 20% of money with organisations on one side; name
  not government, card network, insurer, PNC, or a generic descriptor.
- Examples (positive-unlabelled): registered TPPPs' outside accounts (vector_customer, customer_type =
  'Third-Party Payment/Payroll Processor', latest load_date; matched by exact cleaned name or brand prefix), known
  processor names (`KNOWN_PROC_RE` seed list), reviewer-confirmed. "Not a processor" = firm negative, weight 5.
- Registered TPPPs' own outside accounts are examples but never shown as prospects.
- Model: logistic regression (C = 0.5, balanced) on centred percentiles of ~36 measures (+4 evidence measures).
  5-fold out-of-fold scoring with brands grouped; TPPP score = within-fold percentile. Reliability = share of hidden
  examples in the top 0.5/1/2/5%.
- Why = top 3 positive contributions ("label top X%", or "low label (bottom Y%)" for negative weights).
  Looks like = majority type of 5 nearest examples (shown at score ≥ 80). Value = mean of percentiles of money with
  PNC clients and TM clients.
- "Let size count" (default on): size measures dominate the why on real data; off = behaviour only.
- Evidence table: pass-through within 4 days, top-4-day share, main-weekday share, co-client share with registered
  TPPPs (in the model); switching from a registered TPPP is shown and filterable but kept out of the model.
- Previous-period comparison: newly processor-like = 95+ now, below 80 before.
- Reviews in `data/tppp_verdicts.csv` (env `TPPP_VERDICTS` for shared storage); research in `TPPP_RESEARCH`.

## Open items
- "PNC account" column is a name match (`pnc_match_n`, exact cleaned name), while the registered match also accepts
  a brand prefix, so a registered TPPP's outside account can show "PNC account: No". Planned fix: rename to "Same name
  as a PNC client" and set it to Yes for registered matches.
- Known processors with "PNC account: Yes" but not registered: possible registration gaps, worth raising with the
  TPPP team.
- Evidence chip: distinguish "table not found" vs "no evidence for this period" vs "N of M months".
- Task 1 of the use case (PNC customers behaving like registered TPPPs) is not in this app yet.
- `prospect_core.py` and the counterparty page are shared with the prospect app: copy changes both ways.
