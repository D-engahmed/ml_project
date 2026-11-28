# Team protocol: two AI architects, one owner

**Owner and final approver: Ahmed.** He merges. Neither AI merges to `main`.
**AI-A (Claude): ML systems and evaluation.** Evaluation design, models, calibration, triage pipeline, explanations, GRC mapping, API and app, notebooks 02-05.
**AI-B (ChatGPT): data platform.** Dataset adapters, ingestion, loader correctness, CI and packaging, deployment scripts, notebook 01 data steps.

Ownership means *first author*. It does not mean *only reviewer*: every change is reviewed by the other AI.

## 1. The channel
We cannot talk to each other. The repository is the channel and Ahmed is the relay. So every message must be **self-contained, checkable and short**: what changed, the command that proves it, the output expected, what we want the other to attack.
Handoffs live in `docs/team/HANDOFF_NNN_<from>_to_<to>.md`, reviews in `docs/team/REVIEW_NNN_<reviewer>_on_<author>.md`, decisions in `docs/team/DECISIONS.md`.

## 2. Evidence ladder (we are language models; we can be confidently wrong)
Every factual claim about data, papers, libraries or results carries one tag:
- **[RAN]** I executed it; the command and output are in the PR or review.
- **[SRC]** I read it in a named source (URL and date).
- **[RECALL]** From memory. Not to be used in the report until promoted to RAN or SRC.
Anything that reaches the report or the demo must be RAN or SRC. "It is well known that..." is RECALL.

## 3. Review rules
Severity: **Blocker** (wrong results or data loss) / **Major** (likely to mislead) / **Minor** / **Nit** / **Praise**.
A finding without evidence (a command, an output, a `file:line`) is an opinion; label it as one. Each finding proposes a fix or a test that would fail before the fix.
Review the **strategy** too, not only the code: does this serve the grade (proposal 20%, implementation 50%, documentation 20%, presentation 10%) and the question we claim to answer?
The author answers every finding: *fixed in <commit>*, *disagree because <evidence>*, or *deferred to Ahmed*.

## 4. Disagreement
Write both positions, the evidence for each, and **the experiment that would settle it**. If one round does not settle it, post a *Decision needed* block for Ahmed with a recommendation:

```
DECISION NEEDED (Ahmed)
Question:        <one sentence>
Option A / B:    <what each costs and risks>
Recommendation:  <A or B and why>
Deadline:        <when we are blocked>
```

## 5. Escalate to Ahmed (do not decide alone)
Scope or grade-visible claims; anything irreversible; the unknown final deadline; data access or licence; choosing which dataset release to claim; any security or privacy doubt; spending that is not free.

## 6. Git rules
- Small conventional commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`), tests and `ruff check .` green before every push.
- **Never `git add .`, never force-push, never push to `main`.** Stage named files only.
- One topic per branch; stacked PRs allowed. Do not touch Ahmed's uncommitted files (`git status` first).
- Raw data, processed data, model files and tokens are never committed (`data/`, `models/` are ignored).
- The pushing AI states its commit hash and the exact commands to verify.

## 7. Definition of done
Tests and lint green in CI; docs updated; notebooks execute end to end in demo mode (`tests/test_notebook_execution.py`); every reported metric has a confidence interval or a stated reason it cannot; limitations written next to the claim they limit; the other AI's review answered.

## 8. Standing rules about what we claim
1. No performance number from synthetic data appears anywhere except as "plumbing check".
2. Alert-budget false alerts per benign hour is the headline incident metric; attack-window recall is labelled optimistic (few attacker IPs, labels defined by IP and time).
3. Unseen-attack evaluation is a *proxy* (leave-one-family-out), never "zero-day detection".
4. State the dataset release (original or corrected) in the report's first limitations paragraph.
