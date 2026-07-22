# Explainable Financial Fraud Detection — Refined Project Brief

This is a refined, scope-controlled version of the original prompt. It removes ambiguity,
locks in decisions that were left open, and cuts scope to what four people can realistically
finish in ~240 total person-hours (4 members × 2 hrs/day × 30 days). Hand this whole file to
opencode as the working spec.

---

## 0. Reality Check (read this before anything else)

- **240 hours total**, split across dataset work, ML experimentation, XAI, a full-stack app,
  AND a paper, is tight. Something has to be cut. This brief cuts it for you: fewer
  experiments, one primary dataset, a fixed model shortlist, a smaller UI surface.
- **"Publishable" ≠ "peer-reviewed journal accepted."** In one month, the realistic and still
  legitimate target is a paper structured and written to the standard of a student research
  symposium / course workshop / arXiv preprint — same rigor, honest scope, no unsupported
  claims. Treat that as the actual goal, not a stretch goal.
- **The dataset determines whether explainability is even possible.** Kaggle's Credit Card
  Fraud dataset (`V1`–`V28`, PCA-anonymized) is disqualified for this project — you cannot
  produce a human-readable explanation from an anonymized principal component. This alone
  rules out the single most commonly reached-for dataset.
- **Multiclass fraud "type" labels don't exist in most public datasets.** Don't force a
  taxonomy the data doesn't support. Better to be rigorous on a binary problem than to
  fabricate class labels that undermine the paper's validity.

---

## 0.5 Two-Phase Plan (updated timeline)

Timeline has changed: **a working demo is needed this week**, but the paper can be developed
and polished over **6–12 months**. This splits the project into two very different modes, and
it's important not to blur them:

- **Phase 1 (this week, ~7 days):** Build a working, honest, end-to-end pipeline on a
  reduced scope. Speed matters more than completeness here — but correctness (no leakage,
  train/serve consistency, reproducible artifacts) matters *more* than speed, because Phase 2's
  research validity depends on Phase 1's code being trustworthy, not thrown away and rebuilt.
- **Phase 2 (week 2 through month ~12):** Expand everything Phase 1 deliberately left out —
  more models, more experiments, statistical rigor, a secondary dataset, a real literature
  review, and a full paper draft aimed at an actual submission venue rather than just a course
  deliverable.

Section 15/16 below give the concrete schedules for both phases. Everything in Sections 1–14
still applies — Phase 1 just implements a subset of it first.

---

## 1. Dataset Comparison (condensed)

| Dataset | Real/Synthetic | Rows | Features readable? | Labels | Binary/Multi | Fits "explainable" goal | Verdict |
|---|---|---|---|---|---|---|---|
| **PaySim** | Synthetic (agent-based simulation) | ~6.3M | Yes — amount, type, balances, sender/receiver | `isFraud` binary; fraud only in TRANSFER/CASH_OUT | Binary (type-conditioned) | Yes | **Primary — recommended** |
| Credit Card Fraud (Kaggle/ULB) | Real, PCA-anonymized | 285K | No — V1–V28 are anonymized | binary | Binary | No — anonymized features block real explanations | Rejected |
| IEEE-CIS Fraud Detection | Real | ~590K | Partial — many Vesta engineered features anonymized, some raw fields readable | binary | Binary | Partial | Good **secondary/validation** dataset if time allows |
| Elliptic (Bitcoin) | Real (blockchain) | ~203K nodes | Graph/anonymized features | licit/illicit/unknown | Binary (+unknown) | Partial, needs graph ML | Too complex for 1-month full-stack + paper scope — skip or mention as future work |
| BankSim | Synthetic (agent-based, mobile payments) | ~600K | Yes | fraud binary | Binary | Yes | Reasonable PaySim alternative, less academically cited |
| IEEE financial-statement fraud sets | Real, small | Hundreds–low thousands | Yes (accounting ratios) | binary | Binary | Yes | Doesn't fit transaction-level framing; would require abandoning transaction UI entirely — skip |

**Decision: Strategy A/B hybrid.**
- **Primary dataset: PaySim.** Interpretable features, well-documented generation logic,
  widely cited in fraud-ML literature (so you have related work to cite and compare against),
  large enough to subsample sensibly, free of the anonymization problem.
- **Secondary dataset (optional, only if ahead of schedule by day 17): IEEE-CIS**, used purely
  for an external generalization check ("does a model trained on PaySim patterns transfer to
  a different, real transaction dataset's fraud/non-fraud structure at a feature-distribution
  level?") — not retrained from scratch, just used to stress-test robustness claims. If you're
  behind schedule, drop this without guilt. It is not required for a solid paper.

---

## 2. Final Research Question & Framing

**Primary RQ:** How effectively can ensemble ML models detect fraudulent mobile-money
transactions under severe class imbalance, and how well do post-hoc explainability methods
(SHAP) surface human-interpretable, non-causal reasons for individual predictions?

**Secondary RQs (only if time allows — pick at most one):**
- Do engineered behavioral features (sender/receiver transaction history) improve detection
  over raw transaction features alone?
- How does model choice trade off predictive performance against interpretability?

Drop the imbalance-robustness RQ and the multi-dataset RQ from the original list unless the
team is meaningfully ahead of schedule by day 20.

## 3. Final Fraud Taxonomy

**Do not build a 6-class taxonomy.** PaySim only supports:
- **Binary target:** `isFraud` (0/1)
- **Type-conditioned reporting:** fraud only occurs within `TRANSFER` and `CASH_OUT`
  transaction types — report and visualize results split by these two types, but do not
  present this as a 6-class "fraud category" model. If you want a multiclass *feel* for the
  demo, present a **risk-tier output** (Low / Medium / High / Critical) derived from the
  model's predicted probability — this is a legitimate post-hoc severity bucketing, not a
  fabricated label, and should be documented as such in the paper.

## 4. Model Shortlist (final — do not add more)

- Logistic Regression (interpretable baseline)
- Random Forest (baseline ensemble, native feature importance)
- XGBoost (primary candidate — strong on tabular, SHAP has fast TreeExplainer support)

Cut LightGBM, CatBoost, and Decision Tree from the original list — they add training/comparison
overhead without adding a distinct research finding for a project this size. If XGBoost and
Random Forest end up performing near-identically, that itself is a fine, honest finding —
you don't need a fourth model to make the comparison interesting.

## 5. Feature Plan

**Raw transaction features:** amount, transaction type, step (time unit), oldbalanceOrg,
newbalanceOrig, oldbalanceDest, newbalanceDest.

**Engineered features (computed only from information available strictly before the
transaction timestamp — enforce this in code, not just in documentation):**
- Balance delta vs. expected delta (`oldbalanceOrg - amount` vs `newbalanceOrig`) — flags
  PaySim's known balance-inconsistency signal
- Sender's rolling transaction count and average amount up to time *t*
- Ratio of this transaction's amount to sender's historical average
- Hour/step-of-day cyclical encoding

For every engineered feature, keep a one-line note in `feature_metadata.json`: calculation,
rationale, leakage check, availability-before-prediction check. This is a paper deliverable,
not just documentation hygiene.

## 6. Imbalance Handling — Final Decision

Compare exactly **three** conditions, not five:
1. No balancing (class weights = 1)
2. `class_weight='balanced'`
3. SMOTE on the training fold only (fit inside the CV loop, never on the full dataset before
   splitting)

This alone is enough for a legitimate "Experiment: imbalance strategy comparison" section.
Drop random under/oversampling as separate conditions — they're dominated by SMOTE and class
weighting for a project this size and just add table rows without adding insight.

## 7. Required Experiments (final — exactly three)

1. **Model comparison** (LogReg vs RF vs XGBoost, identical splits/preprocessing)
2. **Imbalance strategy comparison** (the 3 conditions above, on the best-performing model
   from Experiment 1)
3. **Explainability analysis** (SHAP global + local; check whether top features are consistent
   across models and across the TRANSFER/CASH_OUT split)

Feature ablation (raw vs raw+engineered) is a strong fourth experiment **if and only if** the
team is on schedule by day 17. Treat it as a stretch goal, not a commitment.

## 8. Data Leakage Checklist (non-negotiable, keep this literally in the repo)

- [ ] Train/test split done **before** any resampling
- [ ] SMOTE/class-weighting fit only inside training folds during CV, never on full data
- [ ] Rolling/history features computed using only prior `step` values (verify with a unit
      test on a few known rows, not just by eye)
- [ ] No duplicate transaction IDs across train/test
- [ ] Confirm `isFlaggedFraud` (PaySim's built-in rule-based flag) is **excluded** from model
      features — it's a near-perfect leak of a different rule-based system, not a real feature

## 9. Explainable AI Plan

- **Primary method: SHAP TreeExplainer** on the chosen ensemble model.
- Global: SHAP summary/bar plot for overall feature importance.
- Local: SHAP waterfall per transaction, mapped to a fixed dictionary of human-readable
  templates (do not free-text generate explanations from raw SHAP values — map known features
  to pre-written, reviewed phrasing, e.g. `amount_to_avg_ratio` → "transaction amount was
  unusually high relative to this account's history").
- **Explicitly and repeatedly state, in both the UI and the paper:** SHAP values show model
  *contribution*, not causation, and not proof of actual fraud. This sentence should appear
  in the Explainability View UI copy itself, not just the paper.
- Skip LIME, PDPs, and counterfactuals — SHAP alone, done well, is a complete and defensible
  XAI story for this scope. Adding more methods without a specific question they answer dilutes
  the paper rather than strengthening it.

## 10. Evaluation Metrics

Report, per model: Precision, Recall, F1, PR-AUC, ROC-AUC, Confusion Matrix, Balanced Accuracy,
MCC. Because the "class" output is binary (fraud/not-fraud) plus a post-hoc risk tier, you do
not need per-class multiclass metrics — keep the metrics section tight and rigorous rather than
padded.

State explicitly in both the paper and the UI: for fraud detection, a false negative (missed
fraud) is treated as costlier than a false positive — justify recall-weighted model selection
over accuracy, and say so.

---

## 11. System Architecture

```
User
  |
  v
Frontend (React + Vite + Tailwind)
  |
  v
Backend API (FastAPI)
  |
  +--> Dataset validation
  +--> Feature engineering (shared code path with training pipeline — do not duplicate logic)
  +--> Trained model (loaded from disk, not retrained per request)
  +--> SHAP explainer (precompute where possible; TreeExplainer is fast enough for on-demand too)
  +--> Risk tiering
  v
Dashboard
```

**Best practice:** the feature engineering code used at training time and the feature
engineering code used at inference time must be the **same functions**, imported from one
shared module (e.g. `common/features.py`), not reimplemented separately in `training/` and
`backend/`. This is the single most common source of train/serve skew bugs in student ML
projects — treat it as a hard rule.

## 12. UI Scope (cut from 7 pages to 5)

1. **Overview Dashboard** — KPI cards + fraud rate + risk distribution chart
2. **Data Upload** — CSV upload, validation status, detected columns, missing-value warnings
3. **Transaction Analysis** — table with prediction/risk score/confidence, filterable
4. **Explainability View** — per-transaction SHAP waterfall + human-readable factors +
   the causation disclaimer
5. **Model Performance Page** — model comparison table, confusion matrix, PR/ROC curves

Drop the separate "Global Explainability Page" and fold its content (SHAP summary plot,
feature importance) into the Model Performance page as a second tab. Drop the standalone
"Exportable Report" page — make export a button on the Transaction Analysis page (CSV export
is enough; skip PDF generation unless everything else is done early).

**UI design principles:**
- Use a restrained, high-contrast palette (e.g. deep navy/slate background, one accent color
  for risk — red/amber/green reserved *only* for risk level, nowhere else) — financial/audit
  tools read as trustworthy through restraint, not decoration.
- Every risk score on screen should be a click away from its explanation — don't make the
  Explainability View a separate hunt.
- Use skeleton loaders for the SHAP computation (it's not instant) rather than a blocking
  spinner over the whole page.
- One charting library only — Recharts is the simplest to integrate with Tailwind and covers
  bar/line/confusion-matrix-as-heatmap needs; don't add Plotly or ECharts alongside it.

## 13. Backend/Frontend Best Practices

- **Backend:** FastAPI with Pydantic models for every request/response — this gives you free
  input validation, which doubles as your "Data Validation" requirement. Keep training code
  and serving code in separate top-level packages that both import from `common/`.
- **Model artifacts:** version them (`models/xgboost_v1_2026-07-22.pkl` + a `metadata.json`
  with training config, feature list, metric snapshot) — don't overwrite `model.pkl` in place;
  reproducibility requires being able to say exactly which artifact produced which paper number.
- **Frontend:** keep API calls in a single typed client module, not scattered `fetch` calls
  per component. Use React Query (or equivalent) for caching prediction/explanation results so
  re-navigating to a transaction doesn't re-trigger SHAP computation.
- **Storage:** SQLite is genuinely sufficient here — do not reach for Postgres for a
  single-demo-dataset course project.

## 14. Reproducibility Requirements

- Fixed random seed (one constant, imported everywhere, not re-declared per script)
- `requirements.txt` with pinned versions
- `training/config.yaml` capturing model hyperparameters, resampling strategy, split logic
- `feature_metadata.json` (see Section 5)
- A `RESULTS.md` or experiment log that records every run's metrics — do not let the final
  paper numbers exist only in someone's local notebook

---

## 15. Team Plan — Phase 1 (this week)

Compressed scope for a working demo in ~7 days at 2 hrs/day/person (~56 person-hours total).
Everything not listed here is explicitly deferred to Phase 2 — do not let anyone quietly
gold-plate a Phase 1 task.

| Member | Phase 1 focus only | Deliverable by end of week |
|---|---|---|
| **1 — Data** | Download PaySim, subsample to ~300–500K rows (stratified to keep fraud rate representative), write `common/features.py` with the 4 features from Section 5, run the leakage checklist (Section 8) | Clean subsampled dataset + shared feature module, leakage checklist signed off |
| **2 — ML** | Train **one model only: XGBoost** with `scale_pos_weight` for imbalance (skip LogReg/RF/SMOTE comparison this week), save versioned artifact + metadata | `models/xgboost_v1.pkl`, basic metrics logged in `RESULTS.md` |
| **3 — XAI** | Wire up SHAP TreeExplainer on the XGBoost model, write the fixed explanation-template dictionary for the 4 Phase 1 features (Section 9) | Working `explain(transaction) -> template-filled text + SHAP values` function |
| **4 — Full-stack** | FastAPI with `/predict` and `/explain` endpoints loading the saved model; React frontend with **3 pages only**: Upload, Transaction Analysis, Explainability View (defer Overview Dashboard and Model Performance page to Phase 2) | Deployed/runnable demo end to end |

**Phase 1 model shortlist: XGBoost only.** Logistic Regression and Random Forest are cut from
this week's scope — they're 20-minute additions later, not worth spending Phase 1 hours on
when the demo only needs one working model. Similarly, only `class_weight`/`scale_pos_weight`
handles imbalance this week; SMOTE is deferred.

### Phase 1 Day-by-Day (7 days)

- **Day 1:** PaySim download + subsample, repo/project skeleton (backend + frontend scaffolding), agree on the API contract between Member 1's features and Member 4's endpoints *before* either writes much code.
- **Day 2:** `common/features.py` implemented and unit-tested against leakage checklist; XGBoost baseline trained on it.
- **Day 3:** FastAPI `/predict` endpoint live, calling the saved model through the shared feature module (not a reimplementation).
- **Day 4:** SHAP wired up, `/explain` endpoint live, explanation-template dictionary drafted for the 4 features in use.
- **Day 5:** Frontend: Upload page + Transaction Analysis table wired to the live API.
- **Day 6:** Frontend: Explainability View (SHAP waterfall + template text + the causation disclaimer from Section 9) wired up; integration testing across all 3 pages.
- **Day 7:** Buffer — bug fixes, prep a clean demo dataset, rehearse the walkthrough.

If Day 4 slips, cut the SHAP waterfall visual and ship the explanation as a ranked text list
instead — keep the endpoint and the disclaimer, drop only the chart.

---

## 16. Phase 2 Roadmap — Week 2 through Month ~12

Once the Phase 1 demo exists, the pressure is off the calendar and back onto research quality.
Work in the order below — each block only starts once the previous one is genuinely done, not
just "mostly done."

**Weeks 2–4: Fill in what Phase 1 deliberately skipped**
- Add Logistic Regression and Random Forest; run Experiment 1 (full model comparison) properly.
- Add the SMOTE condition; run Experiment 2 (imbalance comparison) properly.
- Build the Overview Dashboard and Model Performance pages.
- Write the Dataset and Methodology sections of the paper now, while the setup is fresh —
  don't leave all writing until the end.

**Months 2–3: Strengthen the empirical base**
- Proper hyperparameter tuning (Optuna or similar) now that there's time for it — this was
  explicitly not worth it under the 1-month constraint but is worth it now.
- Feature ablation experiment (raw vs. raw+engineered features).
- Bring in IEEE-CIS as a genuine secondary validation dataset (not just a stretch goal) —
  either as a full replication of the pipeline or as a targeted generalization test.
- Add statistical rigor: bootstrap confidence intervals on metrics, paired significance tests
  between models (e.g. McNemar's test) rather than reporting single-run point estimates.

**Months 3–6: Turn the XAI section into a real contribution**
- With a year of runway, a single "we used SHAP" section is thin for publication. Add a
  comparison: SHAP vs. permutation importance (and optionally LIME) evaluated for *faithfulness*
  and *stability* (e.g. do explanations stay consistent under small input perturbations,
  do top-k features agree across methods) — this is a legitimate, citable research angle that
  Phase 1's scope couldn't support but Phase 2's timeline can.
- Full literature review pass — go beyond the 4–5 papers needed to justify dataset/method
  choices and build an actual related-work section that positions your contribution.

**Months 6–9: Write, review, target a venue**
- Complete full paper draft.
- Identify a realistic target: student research symposium, workshop track of a relevant
  conference, or arXiv preprint — check target formatting/length requirements early, not at
  the end.
- Internal review pass: have someone outside the 4-person team read it for gaps.

**Months 9–12: Polish and submit**
- Revisions based on feedback.
- Final reproducibility pass — confirm a stranger could clone the repo and reproduce the
  headline numbers from `RESULTS.md`.
- Submit; budget time for at least one round of reviewer response if the venue allows it.

**Buffer discipline stays the same in spirit:** if a Phase 2 block is running long, cut scope
within that block (e.g. skip LIME, keep SHAP vs. permutation importance) rather than letting
it eat into the next block's calendar time.

---

## 17. What Not to Claim in the Paper (keep this list in the paper's limitations section)

- Do not claim real-world production fraud-detection accuracy — PaySim is synthetic.
- Do not claim generalization to real financial institutions without the IEEE-CIS validation
  step actually being done — if you skip it, say so and name it as future work.
- Do not describe SHAP contributions as causal ("this feature caused the fraud flag").
- Do not present the risk-tier bucketing as a learned multiclass model — it's a post-hoc
  probability threshold and must be labeled as such.
- Do not claim the model's high F1/PR-AUC "proves" it would catch real fraud in deployment —
  performance is reported strictly against PaySim's synthetic label distribution.
