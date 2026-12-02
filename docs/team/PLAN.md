# Project plan: from loaded data to a defensible demo

Today is **Sat 28 Nov 2026**. Final submission is "second half of December" (exact date **unknown, ask the course**); we plan to **freeze on Mon 14 Dec** and keep the rest as buffer.
Grading weights: proposal 20% (done), implementation 50%, documentation 20%, presentation 10%.
Course must-haves: deployed Streamlit/Gradio app, >= 5 models including deep learning, real EDA and feature analysis, comparison on metrics / time complexity / generalisation / retraining, report, demo video.

## The one-sentence project
*An alert-budgeted incident triage system for network flows: calibrated attack probabilities become host-window incidents, ranked under a fixed false-alert budget, with explanations whose reliability is itself checked, and a governance mapping that is honest about what flows can and cannot tell an analyst.*

## What makes it impressive to a professor (and what to avoid)
| Impressive because it is checkable | Avoid |
|---|---|
| Leakage-safe evaluation (grouped by attack episode) | Random-split accuracy of 99.9% |
| False alerts per benign hour with CIs | Accuracy / ROC-AUC as the headline |
| A *with and without shortcut features* ablation (ports, TCP window) | Claiming the model "understands attacks" |
| Explanations flagged when two methods disagree | A SHAP plot presented as truth |
| Retraining study with cost (frozen / full / warm / window) | "We retrain periodically" |
| Honest limitations: original release, few attacker IPs, one testbed | Hiding weak families |

## Phases, owners, gates
| # | Dates | Work | Primary | Reviewer | Gate (must be true to continue) |
|---|---|---|---|---|---|
| P0 | 28-29 Nov | **Data truth.** Run inspector on real files; implement encoding, day-first and clock rules in the CIC profile; row-loss accounting; full audit; build Parquet | ChatGPT (loader), Claude (inspector, tests) | each other | `reports/cic_release_inspection.json` reviewed; dropped-row count = 0 or explained; hour-of-day plot matches the published schedule |
| P1 | 29 Nov - 2 Dec | **EDA on real data** (notebook 01 executed, outputs kept in `docs/`), notebook 02 feature analysis (groups, redundancy, shortcut ablation design) | Claude | ChatGPT | Findings table filled from real numbers; shortcut features identified |
| P2 | 2-7 Dec | **Models and comparison.** logreg, RF, LightGBM, MLP, + Isolation Forest and benign-only autoencoder as unseen-attack baselines; grouped CV; calibration; time/size cost; LOFO | Claude | ChatGPT | >= 5 models with CIs; with/without shortcut ablation; calibration ECE reported |
| P3 | 7-10 Dec | **Triage system.** pipeline (OOF calibration, budget thresholds), explanation consensus, GRC mapping, retraining study (notebook 04), drift report | Claude | ChatGPT | False alerts per benign hour near each budget on held-out episodes; explanation `disputed` rate reported |
| P4 | 8-12 Dec | **Serving.** FastAPI `/score` `/incidents`, Streamlit app (upload CSV -> ranked incidents -> explanation -> GRC card), Dockerfile, deploy to Hugging Face Spaces | ChatGPT (deploy, CI), Claude (app logic) | each other | Public URL works with a 1 000-flow sample; upload size limit and CSV-injection tests pass |
| P5 | 12-14 Dec | **Report, video, defence.** Report with figures from real runs; 5-minute video; `DEFENSE_QA.md` (the 15 hardest questions with evidence pointers); full rehearsal | Both, Ahmed presents | each other | Dry run with Ahmed answering without notes |
| Buffer | 15-20 Dec | Fixes, polish | | | |

## Risks and what we do about them
| Risk | Likelihood | Response |
|---|---|---|
| 12-hour clock in original files | Unknown until the inspector runs | Repair rule + visual proof in notebook; or switch to the corrected release |
| Original-release label errors | Certain if original | Say so; do not compare with literature numbers; optionally also run on corrected labels if obtainable |
| Whole-dataset RAM (2.8 M rows) | High on a laptop | Chunked Parquet build after P0; develop on a time-stratified 10% sample |
| Final deadline earlier than assumed | Unknown | Freeze date is 14 Dec; P0-P3 are the graded core, P4 is the demo |
| Explanations disagree | Observed on synthetic data | It is a *feature*: the app shows the disagreement flag |
| One of us is wrong about a fact | Certain, sometimes | Evidence ladder and cross-review |

## Open questions for Ahmed
1. Exact final-submission date and presentation format (live demo or video?).
2. Real team size and whether teammates will code (affects who reviews what).
3. May we also download the corrected CIC-IDS2017 labels (Engelen et al.)? Using both is a strong robustness result; using only the original is acceptable if stated.
