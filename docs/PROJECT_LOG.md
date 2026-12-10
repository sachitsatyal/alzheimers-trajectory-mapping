# Alzheimer's Trajectory Mapping (TARCC ABC) — Project Log

Complete record of the project from environment setup to the current state.
Purpose: (1) brief a new Claude conversation in this Project, (2) personal study reference,
(3) source material for the paper's Data, Method and Results sections.

**Version 3.19 — last updated: 10 December 2026.** (Version history: Section 19.)
**Status:** preprocessing done; model built and selected (J3); Aim 1 and Aim 2 results in hand; ablation study
complete; two professor meetings held (9 and ~20 October); next work = making the ABC (function–behavior–cognition)
relationships clear (Section 13); Aim 3 not started.

---

## How this log is maintained

- This file is the single source of truth. It lives in the claude.ai Project ("TARCC Project") and should also be
  committed to the repository as `docs/PROJECT_LOG.md`.
- **After every major decision**, add an entry to the **Decision Log (Section 16)** using the template there, and update
  any section whose facts changed (results tables, configuration, open items). Change the "Last updated" date.
- Major decision = anything that changes the data pipeline, the model, the evaluation, the reported results, the aims
  or the paper plan. Small code fixes go in git commit messages, not here.
- Numbers are on the **validation split** unless stated. The **test split has not been used**.
- **Versioning:** every update after a decision raises the version (minor = new decision/result, e.g. 1.1 → 1.2;
  major = new phase or aim, e.g. 1.x → 2.0) and adds one line to the **Version History (Section 19)**.
  Claude keeps the Project copy (`claude/PROJECT_LOG.md`) current after every decision from 28 Oct 2026 onward;
  the repository copy (`docs/PROJECT_LOG.md`) is refreshed from it and committed.

---

## 0. How to use this file in a new conversation

Upload or paste this file and say what you want to do next. Key facts a new thread needs:
- Base model = **J3 configuration** (`configs/default.yaml`), runs `J3_s1`, `J3_s2`, `J3_s3`.
- The paper draft (TARCC_ABC_4.pdf) is an **outline, not a specification**; many parts were redesigned (Section 6).
- Rules: decisions on the **validation** split; **test split used once**, at the end; design choices confirmed with
  **3 seeds**; architecture choices are **config switches**; differences count as real only if > ~2 SD of seed noise.
- Work happens on a Windows remote workstation without admin rights (Section 2).
- Working style: incremental steps, one at a time, each with a short description; explanations in plain language.

---

## 1. Aims

| Aim | Goal | Status |
|---|---|---|
| **Aim 1** | Patient-level **progression subtypes** that a new patient can be assigned to (from baseline, refined per visit) | Done: 3 subtypes, consensus across seeds, replicated on held-out patients; precision (PPV) of early identification still to add |
| **Aim 2** | Next-visit **forecasting** of function (PSMS, IADL), behavior (NPI-Q severity, count) and cognition (MMSE), with uncertainty and per-domain category attention; plus the **ABC map** (how the domains influence each other) | Forecasting beats baselines on all 5 outcomes; ABC map shows a robust cognition → function link; other links weak → being addressed (Section 13) |
| **Aim 3** | **What-if simulation**: change a modifiable input and project trajectories | Not started; which inputs are modifiable is an open question for the professor |

The project started as "ABC trajectory mapping": it must address how the **A**ctivities of daily living (function),
**B**ehavior and **C**ognition domains influence each other, not only forecast them. The professor's team is focused
on this relationship part.

---

## 2. Environment and tooling

**Workstation**
- Baylor-managed Windows workstation `DRJG-Resh01.baylor.edu`, reached via Windows Remote Desktop
  (Display → Full Screen; "Smart sizing" for windowed mode).
- **No admin rights**: installers asking for admin fail. Everything is installed per user.
- GPU: NVIDIA GeForce RTX 5090 (32 GB), driver 610.62, CUDA 13.3. Needs PyTorch CUDA 12.8+ wheels.

**Installed (per user)**
- Git: **Portable Git** (`C:\Users\sachit_satyal\Tools\PortableGit`), `cmd` folder added to the user PATH via
  "Edit environment variables for your account".
- VS Code: **.zip** version in `Tools\VSCode` with an empty `data` folder (portable mode); extensions Python + Jupyter.
- uv 0.12.21 (PowerShell install script, per user).
- Python 3.12.14 via `uv python install 3.12` (a system Python 3.12.3 in `C:\Python312` exists; not used).
- PyTorch 2.11.0+cu128, NumPy 2.5.3, pandas 3.0.6, scikit-learn, SciPy, PyYAML, tqdm, matplotlib, openpyxl;
  dev: pytest, ipykernel.
- Windows Firewall prompt when starting a Jupyter kernel: click Cancel (local kernel works without it).

**Project**
- Folder `C:\Users\sachit_satyal\alzheimers-trajectory-mapping` (renamed from `tarcc-abc`).
- Public GitHub repo (verified 7 Nov 2026) `sachitsatyal/alzheimers-trajectory-mapping`, branch `main`, git identity uses the GitHub
  noreply email.
- Python package `alzheimers_trajectory_mapping`, src layout.
- PyTorch index in `pyproject.toml`:
  ```toml
  [[tool.uv.index]]
  name = "pytorch-cu128"
  url = "https://download.pytorch.org/whl/cu128"
  explicit = true
  [tool.uv.sources]
  torch = [{ index = "pytorch-cu128" }]
  ```
- `uv.lock` committed; `uv sync` recreates the environment exactly.

**Repository layout**
```
configs/        default.yaml (model + training), feature_map.csv (every variable's category/rules)
data/           raw/ (TARCC files), processed/ (tensors)          -- git-ignored
docs/           preprocessing_decisions.md, model_decisions.md, PROJECT_LOG.md
notebooks/      exploration only                                  -- git-ignored
outputs/        runs/<name>/ (config, log.jsonl, best.pt, evals), figures/, consensus_*.csv  -- git-ignored
scripts/        preprocess, baselines, train, evaluate, diagnose, seeds, abc_map,
                subtypes, consensus, ablations, plot_subtypes
src/alzheimers_trajectory_mapping/   package modules (Section 15)
tests/          pytest suite (76 tests)
```

**.gitignore** keeps patient data out: `data/`, `outputs/`, `*.csv` (except `!configs/*.csv`), `*.xlsx`, `*.sav`,
`*.sas7bdat`, `*.pt`, `*.ckpt`, `.env`, `notebooks/`, `*.ipynb`. `.gitattributes`: `* text=auto`.
Lesson: the `*.csv` rule silently excluded `configs/feature_map.csv` until the `!configs/*.csv` exception was added.

---

## 3. Data

**Files**: `TARCC_Main_Data.xlsx` (14,655 rows × 949 columns, one row per visit), `TARCC_Codebook.xlsx`
(2020-08-13 version, 946 variables), `TARCC_ABC_Feature_List.xlsx` (curated ABC measures with tiers).

**Structure**
- 3,670 patients (`PATID`), visit number `VISIT`; no duplicate (PATID, VISIT) rows.
- 1–13 visits per patient (median 3) → T_max = 13; ~800 patients have one visit (no forecast pairs).
- Visit date `A1_EVENTDATEX`: parses for all rows, strictly increasing within patient; 2007-01-23 to 2018-01-31.
- Gaps between visits: median 1.00 y, min 0.10, max 5.73.
- `AGE` = visit year − birth year → age predictor.
- `A1_EID`, `DATA_ORDER`: row IDs (dropped). `A1_INMDS`: enrolled in NACC Minimum Data Set (administrative, dropped).
- `STUDYID`: 3,011 values; ~580 groups contain 2–4 PATIDs. They are **different people** (birth year matches in 1.4%
  of groups, sex 51%, enrollment overlap 58%), probably related participants (not confirmed; ask TARCC).
  → splits are grouped by STUDYID.
- Cohort size 3,670 matches the published Texas Harris Alzheimer's Research Study count.

**Column matching** (`codebook.py`): data uses UPPERCASE; `PROTEOMICS_` → `PROTEO_`, punctuation → `_`; manual renames:
C1_C1DATX→C1_DATEX, I1_INDTECONTX→I1_INDATECONTX, APOE_GENOTYPE_DIGIT→APOE_GENOTYPE_DIGITS,
PROTEOMOICS_TP→PROTEOMICS_TP, RBM_ALPHA_F→RBM_ALPGA_F, MISC_TARC_PAT→PATID. 943 of 946 codebook variables matched.

**Special codes** (parsed per variable): missing, not applicable, below detection, above detection.
- Proteomics: −999999 below detection, −888888 above, −777777 and 0 missing.
- Quanterix: −333 below, −555 above, −999/−888/−444 missing.
- "88 = None reported" (secondary race) is a real answer, not missing.
- Non-assay visits are filled with codes, not blanks → codes converted before any statistic.

---

## 4. Outcomes (K = 5; `outcomes.py`)

| Outcome | Domain | Range | Worse is | How it is computed | Cleaning rule |
|---|---|---|---|---|---|
| PSMS (self-care) | A function | 6–30 | higher | `F1_PSMSTOTSCR`, sum of 6 items (toileting, feeding, dressing, grooming, walking, bathing) | total 0 = form not done → missing (523 visits); outside 6–30 → missing |
| IADL (Lawton) | A function | 8–31 | higher | `F2_IADLTOTSCR`, sum of 8 items (phone, shopping, cooking, housekeeping, laundry, transport, medication, money) | missing unless all 8 items valid and total = item sum (2,483 missing in total); not prorated |
| NPI-Q count | B behavior | 0–12 | higher | number of the 12 symptoms present | missing if informant code 0 (form not done) or any item "unknown" (524 visits) |
| NPI-Q severity | B behavior | 0–36 | higher | sum of severities (1–3) of present symptoms | as count, plus missing if a "yes" lacks a valid severity (527 missing) |
| MMSE | C cognition | 0–30 | lower | `C1_MMSE` | 0 kept only if CDR global ≥ 2 (117), else missing (15) |

- ~521 **partial visits**: forms F1, F2, B5 not done but stored as zeros (PSMS = 0, IADL = 0, NPI informant 0, all NPI
  items "No"); MMSE present at 520 of them. These forms are also masked on the predictor side.
- Floor effects: PSMS 74.3% at floor, IADL 61.0%, NPI-Q 48.8% at 0, MMSE 0.8% at 0.
- Outcomes are never imputed; unobserved → outcome mask µ = 0 (not trained or scored at that visit).
- In the model, outcomes are shifted to 0…n_k (e.g. IADL 0–23) for the beta-binomial; reported numbers are in original points.

---

## 5. Predictors: feature map, quality audit, transforms, tensors

**Categories** (`configs/feature_map.csv`, one row per variable with category, transform, reason, `extra_missing`,
`range_override`, `rule`):

| Category | Variables | Model inputs |
|---|---|---|
| Static (embeddings) | 5: sex, race, Hispanic, handedness, APOE ε4 count | 5 tables |
| Demographic | 4 (age, education, AMNART, WAT) | 4 |
| Clinical | 73 (medical history, vitals, diagnosis, medication flags, decline onset/duration, 2 combined flags) | 73 |
| Biomarker | 168 + 3 "years since assay" | 171 |
| Genomic | 4 (APOE ε2, mother/father dementia, siblings with dementia) | 4 |
| Social | 6 | 26 (one-hot) |
| Caregiver | 11 | 19 (one-hot) |
| ABC history | 31 (CDR boxes/global, GDS-30, neuropsych scaled scores, independence, decline reports, too-impaired, + 5 outcomes at visit t) | 31 |
| **Total** | | **328** |

Key mapping decisions: APOE ε4 only static (ε2 + family history in Genomic); medications reduced to yes/no flags;
medical history 0/1/2 → "any history"; totals not items (CDR sum dropped: sum of boxes); CCR revisions, E1 exit forms,
P1 sample logistics, IDs, dates, free text dropped; X1 risk-factor form dropped (discontinued; duplicated by A5 history
and B1 vitals).

**Quality audit** (`quality.py`; 363 mapped predictors; flags: EMPTY, LOW_COVERAGE, NEAR_CONSTANT, OUT_OF_RANGE,
COVERAGE_CHANGES_BY_YEAR, ZERO_PATTERN_BY_YEAR). Decisions:
- 21 dropped for no/low coverage (<10% of patients), incl. 7 Proteomics markers never measured.
- Near-constant: kept if ≥30 patients have the rare value; combined D1_ANY_VASC (VASC + POS_VASC) and
  ANY_PARKINSONISM (A5_PD + A5_PDOTHR + D1_PARK); always-zero diagnoses dropped.
- Codebook coding ≠ data: A42 vitamin E stored 0/1 (Now/Ever descriptions swapped); A43 anti-dementia medication
  confirmed 1 = yes via diagnosis; A41_PMEDS dropped (codes contradict medication use); I1_INHowContact uses "2 - phone".
- Binary conversions: `binary` {0,1}; `binary_12` {1→1, 2→0}; `ever_present` {0→0; 1,2,8→1}; anything else → missing.
- Informant form not done (relationship 0) at 636 visits → all informant inputs masked.
- Logical fills: packs/day = 0 for never-smokers (4,919 visits); informant contact = daily when living with the patient (8,855 visits).
- Year rules (tests introduced/stopped; zeros on the inactive side → missing): Clock from 2010; AMNART from 2011 (then
  carried forward: premorbid); Animal fluency before 2010; VR I/II and siblings in 2007; X1 decline reports from 2013.
- Also dropped: I1_INRACE, X1_DeclineAgePhy, X1_PhyEstDur, C1_TAPS (undocumented), X1_BMIgt30, CDR sum.

**Transforms** (`transforms.py`, deterministic, no data statistics): codes, ranges, rules, binary/one-hot, derived
flags, informant/never-smoker rules, year rules. **Biomarkers are placed only at the panel's assay visit (`_tp`) and
carried forward, never backward**; "years since assay" added per panel. Panel coverage: Proteomics 2,193 patients (60%),
Quanterix 1,882 (51%), RBM 594 (16%). APOE ε4 unknown for 285 patients (7.8%).

**Split and tensors** (`sequences.py`, `scripts/preprocess.py`):
- Split by STUDYID, stratified by baseline dementia, seed 42: **train 2,567 / val 552 / test 551 patients**;
  visits 10,223 / 2,196 / 2,236; forecast pairs 7,656 / 1,644 / 1,685.
- Balance: demented at baseline 36/35/37%; women 62.3/59.4/61.3% (A1_SEX coded 1 = male, 0 = female; sex not
  stratified because balance verified).
- Standardization and detection-limit fills (below → training min, above → training max) fit on training visits only;
  missing → 0 with mask 0.
- Tensors per split (`data/processed/*.npz`): X, M (N × 13 × 328), tau (t_abs, Δt), dt_next, Y (shifted to 0..n_k),
  MU, PI (padding), S (static indices, 0 = missing), PATID, STUDYID; `meta.json` (columns, category blocks, outcome
  ranges, standardizer).

**Preprocessing in five steps (as presented):** 1 codebook matching and special codes → 2 outcome scoring with
not-done forms → 3 per-variable quality audit → 4 cleaning rules (year rules, biomarkers forward only) → 5 sequences
(family-grouped split, train-only scaling, one sequence per patient). Biggest catch: ~520 visits stored skipped forms
as zeros, which would have read as "perfectly healthy".

---

## 6. Model: final architecture and how it evolved

### 6.1 Final base model (configuration "J3")
Updated architecture figure: `architecture_v2` (PNG/JPG/PDF/SVG, 6 panels a–f; replaces the paper draft's figure).

1. **Visit encoder** (`encoder.py`, panel b): one affine encoder per category over [values; masks] → token,
   **LayerNorm per token**, fusion attention with a global query, + Time2Vec(t_abs, Δt), + summed static embeddings.
2. **History encoder** (`history.py`, panel c): 3-layer pre-norm causal transformer (4 heads, d = 128) + final
   LayerNorm. Causal mask: visit i sees only visits j ≤ i. Output h̃_t per visit.
3. **Posterior** (panel d): diagonal Gaussian q(z_t | history) = N(μ_t, σ_t²), μ and log σ² linear in h̃_t
   (log-variance clamped [−10, 5], bias init −2). Samples z⁽ˢ⁾ = μ + σ ⊙ ε⁽ˢ⁾ (8 in training; 32 by default in
   evaluation, see Section 7).
4. **Latent blocks**: z = [z_S (4), z_A (8), z_B (8), z_C (8)] = 28 numbers. Blocks get their meaning only from the
   wiring: each decoder reads only its own block. S reduced 8 → 4 after testing (S was unused either way; S = 4 pushed
   more information into A/B/C with equal or better CRPS). 8 per domain is a design choice (not yet tuned).
5. **Patient-level subtypes** (`subtypes.py`, panel d): one discrete subtype c per patient (J = 3), fixed over time.
   Membership network π(c | visit 1) assigns new patients; online posterior P(c | visits so far) ∝ π(c) Π p(y | c)
   uses only past transitions. Training marginalizes exactly over c, temperature annealed 5 → 1. Each subtype has a
   learned 16-d embedding e_c. Subtypes **emerge** from training: the three dynamics settings specialize on the
   patients they explain best; names are assigned afterwards from observed progression.
6. **Coupled dynamics** (`dynamics.py`, panel e): dz/dr = Δt · f_θ(z, e_c), r ∈ [0, 1], RK4 with 8 steps over the
   actual gap (longer gap ⇒ more change). Per block: dz_S/dt = f_S(z_S, e_c); dz_D/dt = f_D(z_D, z_S, e_c) +
   Σ W_{D←D'}(c) tanh(z_D'); W starts at 0 with a group-lasso penalty. Velocity penalty discourages jumpy paths.
   SDE variant available (no gain).
7. **Decoders** (`decoders.py`, panel f): each domain decoder reads **only its own block**; attention query from the
   latent block (not from h̃); category attention over the visit's tokens **excluding ABC history**; **anchor** = own
   outcomes' last observed value, presence and age; output = beta-binomial per outcome (p, κ), parameterized as change
   from the anchor: logit p = logit((y_last + 0.5)/(n + 1)) + MLP.
8. **Loss** (`loss.py`): per patient, log p(Y) = T·logsumexp_c[(log π(c | visit 1) + Σ_t ℓ_t(c))/T]
   + β·KL (closed form vs N(0, I)) + λ_v·velocity penalty + λ_W·group lasso on W; normalized by forecast positions.
   Missing outcomes are skipped (never imputed).
9. **Training** (`train.py`): AdamW; every next visit of every training patient is a prediction task (all positions at
   once, enforced causal by the mask); β rises to **kl_max = 0.01** over 20 epochs; early stopping on validation after
   annealing, patience 10. ≈ 567k parameters; ~9 s/epoch alone; a full run ≈ 15 minutes.

### 6.2 Departures from the paper draft and why
| Paper draft | Now | Reason |
|---|---|---|
| Per-visit mixture-of-Gaussians prior on z (soft subtypes per visit) | Patient-level discrete subtype that conditions the dynamics | Draft subtypes recovered disease stage and did not affect forecasts; Aim 1 needs categories for new patients |
| Single latent state | Blocks S/A/B/C with cross-domain coupling W | Needed for an ABC map |
| Decoder query from history h̃ | Query from the latent block | h̃-based query was a side channel that bypassed z (posterior collapse) |
| Decoders read all of z | Each decoder reads only its own block | Otherwise behavior/cognition blocks went unused |
| Decoders see all categories | ABC history excluded from decoder attention | Forces past scores through z (candidate to revert: Section 11) |
| Forecast the level | Forecast change from the last observed value (anchor) | z alone could not carry exact scores; models lost to LOCF |
| KL weight β → 1 | β ≤ 0.01 (kl_max) | β = 1 and 0.1 collapse the latent state |
| Monte Carlo KL to mixture prior | Closed-form KL to N(0, I) | Lower-variance gradients |
| Per-visit objective | Patient-level likelihood summed exactly over subtypes + coupling lasso | Follows from patient-level subtypes |
| J selected 2–6 | J = 3 chosen by seed sweep | Section 9 |

The draft's architecture figure panels a–c still match; panels d, e, f and the objective were redrawn (`architecture_v2`).

### 6.3 Chronology of experiments (what failed and why)
1. **smoke** (3 epochs): pipeline works on GPU.
2. **base_v1** (paper-like): active latent units 32 → 0 by epoch 4 → posterior collapse.
3. Diagnosis: decoder attention query built from h̃ let the decoder read history directly. Redesign: coupled blocks,
   z-based queries, log-variance init −2.
4. **coupled_v1**: collapsed again. **coupled_fb** (free bits 0.1): units "active" but worse forecasts.
5. **LOCF baselines**: models appeared to lose on function and behavior.
6. **coupled_det** (no KL): still appeared to lose → **anchor** added.
7. **coupled_anchor**: collapsed; still "lost" on the training-log MAE.
8. **Key realization**: training-log MAE used the predictive **mean**; on floor-heavy scores the correct point forecast
   is the **median**. Built `evaluate.py` (median MAE, RMSE, NLL, CRPS, coverage, baselines on identical positions).
   With fair evaluation the models **beat both baselines on every outcome**.
9. **kl_max sweep**: 0.1 collapsed; **0.01 kept 25–28 of 32 units active and was best** → adopted.
10. **Latent usage** (shuffle blocks across patients): z used; A used by function; **B and C unused**.
11. **Own-block decoders**: all domain blocks used; **S = 4 best (ownS4)**; S itself then unused.
12. Learned coupling W tiny (0.006–0.06) → ABC map measured by history influence instead (Section 8).
13. J sweep → **J = 3** (Section 9). 14. Ablations (Section 11).

---

## 7. Forecasting results (Aim 2), validation split

**Base J3, 3 seeds (mean):**

| | PSMS (6–30) | IADL (8–31) | NPI-Q sev (0–36) | NPI-Q count (0–12) | MMSE (0–30) |
|---|---|---|---|---|---|
| CRPS, our model | 0.498 | 0.851 | 1.245 | 0.771 | 1.145 |
| CRPS, probabilistic LOCF | 0.639 | 1.286 | 1.408 | 0.850 | 1.414 |
| Error reduction (CRPS) | 22% | 34% | 12% | 9% | 19% |
| MAE (median), our model | 0.681 | 1.175 | 1.694 | 1.062 | 1.602 |
| MAE, plain LOCF | 0.729 | 1.624 | 1.757 | 1.087 | 1.893 |
| 90% interval coverage | 0.961 | 0.939 | 0.931 | 0.934 | 0.942 |

Seed-to-seed SD of CRPS ≈ 0.005–0.024. Largest gains: IADL, PSMS, MMSE; NPI-Q modest (behavior fluctuates).
90% intervals slightly conservative (93–96%). Context: typical MMSE decline 1–3 points/yr and test–retest variation
1–2 points, so ~1 point CRPS is near the test's own noise.

**How the numbers are computed (for the Methods section):**
- Every validation patient (552) and every next visit with an observed score (no sampling of patients or visits);
  each outcome has its own count because missing scores are skipped.
- Model forecast at each position: posterior samples of z (**32 by default** in `scripts/evaluate.py`;
  `samples_test: 100` in the config is not used by this script), each run through ODE + decoder, beta-binomials
  averaged over samples, then mixed over subtypes with the **online** posterior (only visits before the forecast).
  No future information enters a forecast.
- Baseline at the same positions: **probabilistic LOCF** = last observed score + empirical distribution of
  visit-to-visit changes from training pairs (clipped to range). **Plain LOCF** = last score (used for MAE).
- CRPS per forecast (for a discrete score: Σ_k (F(k) − 1[y ≤ k])²; equals |error| for a point forecast), averaged over
  all positions (so patients with more visits contribute more), then averaged over 3 trained models.
  Error reduction = (baseline − model)/baseline.
- Coverage: share of real scores inside the model's central 90% interval.

---

## 8. ABC map (Aim 2): Granger-style history influence

**Method** (`diagnostics.history_influence`, `scripts/abc_map.py`), technically **grouped permutation importance** on
the trained model (no retraining):
1. Score all validation forecasts (CRPS) with intact inputs.
2. For one domain, replace each patient's history of that domain's input columns (values and masks) with another
   patient's: **the whole visit sequence at once, with one partner per patient** (visit 1 from partner's visit 1,
   visit 2 from partner's visit 2, …). Pairing is a random permutation **within each batch of 32 patients**, one
   permutation (seed 0). If the partner has fewer visits, the extra visits become "missing".
   All other inputs (other domains, age, timing, static) stay the patient's own.
3. Re-score; % CRPS increase per outcome = row of the map. Repeat on 3 trained models.

Domain assignment of history inputs (`DOMAIN_INPUTS`): A = past PSMS/IADL, independence, CDR community affairs /
home & hobbies / personal care; B = past NPI-Q, GDS-30; C = past MMSE, CDR memory/orientation/judgment, neuropsych
tests, clock, CERAD, animal fluency, too-impaired, decline reports. Unassigned: CDR global, literacy problems.

**Result (ownS4 J = 4 models, 3 seeds, mean ± sd % CRPS increase):**

| history ↓ / forecast → | PSMS | IADL | NPI-Q sev | NPI-Q count | MMSE |
|---|---|---|---|---|---|
| A function | 3.0±2.2 | 8.1±3.5 | 0.9±0.2 | 1.1±0.2 | 1.0±0.4 |
| B behavior | ≈0 | ≈0 | 25.2±3.9 | 16.0±1.8 | 0.5±0.5 |
| C cognition | **8.8±0.8** | **18.2±3.6** | 2.5±0.8 | 3.5±1.1 | 16.8±2.3 |

**Robustness:**
- Without CDR boxes in the cognition group: C → A unchanged (8.1±0.4, 18.0±3.3); C → B disappears (0.7/0.8%) → it
  came from CDR ratings; not reported.
- MMSE only: C → A 2.5±1.1 / 4.0±0.8 → about a quarter; the detailed neuropsych tests carry most of the effect.

**Robust finding:** cognition history → future function is strong (larger than function's own history beyond the
anchor), mostly via detailed neuropsychological tests beyond MMSE; consistent with cognitive decline preceding
functional loss. Function → others ~1%; behavior self-contained. Within-gap coupling W ≈ 0.

**Phase 1 step 1 — per-subtype maps with random and diagnosis-matched shuffles (28 Oct 2026)**
Code: `abc_groups.py`, `scripts/abc_map_groups.py` (shuffle over the whole val split; "matched" = partner has the same
baseline diagnosis; 10 repeated shuffles per model; J3_s1–s3; consensus subtypes from `outputs/consensus_val.csv`;
results in `outputs/abc_maps/`). Mean ± sd across 3 models of % CRPS increase; * = mean > 2 sd.
Val patients: stable 233, steady decliner 207, behavior-escalating 112; normal 231, dementia 194, MCI/other 127.
Forecasts: PSMS 1,642, IADL 1,429, NPI-Q sev 1,641, count 1,642, MMSE 1,644.

Matched shuffle, all patients (primary result):

| history ↓ / forecast → | PSMS | IADL | NPI-Q sev | NPI-Q count | MMSE |
|---|---|---|---|---|---|
| A function | 2.4±1.0* | 5.8±0.3* | 1.5±0.8 | 1.8±1.0 | 1.3±0.4* |
| B behavior | 0.4±0.5 | −0.3±0.3 | 21.2±3.6* | 13.1±1.5* | 0.7±1.0 |
| C cognition | 5.6±2.7* | 8.5±0.9* | 3.3±1.4* | 4.1±1.6* | 16.2±2.0* |

Random shuffle, all patients: C → A 6.6±2.9* / 12.0±2.5*; C → B 4.4±1.2* / 5.7±1.6*; A → A 2.2* / 6.9*; B → B 24.9* / 14.7*.

Matched shuffle per subtype (key cells; full tables in `outputs/abc_maps/summary_val_main.csv`):

| Link | Stable | Steady decliner | Behavior-escalating |
|---|---|---|---|
| C → function (PSMS / IADL) | 5.9* / 6.7* | 6.3 / 9.8* | 4.6* / 8.7* |
| C → behavior (sev / count) | **12.5* / 14.7*** (sd 6–7) | 0.3 / 0.9* | 2.1* / 1.4* |
| A → behavior (sev / count) | **7.2* / 7.8*** | 0.6 / 0.6 | 0.0 / −0.3 |
| A → MMSE | 1.0* | 1.6* | 1.3 |
| B → function / cognition | ≈0 | ≈0 | ≈0 (PSMS 0.7*) |
| B → B (sev / count) | 18.9* / 11.2* | 29.0* / 22.7* | 15.3* / 4.9 |

Findings:
1. **Cognition → function is robust**: present in every subtype and after diagnosis matching (IADL 8.5%, larger than
   function's own history 5.8%). Matching reduced it from 12.0% to 8.5%: about 30% of the earlier effect was shared
   disease stage; the rest is within-stage information.
2. **New, subtype-specific links**: in **stable** patients, past function and cognition predict future behavior
   (7–15%). Hidden in the overall average. Caution: stable patients have very low NPI-Q (mean 0.8), so a small absolute
   change is a large %; seed sd is large; CDR boxes are included in C (CDR previously explained C → B). To check:
   `--variant no_cdr` and absolute CRPS changes.
3. Behavior does not predict function or cognition in any subtype. In behavior-escalating patients, behavior's own
   history helps less (count 4.9%, n.s.): their symptoms change in ways their past does not predict.
4. Function → cognition small but consistent (~1–1.6%).
5. Weak C → B overall (3–4%, significant in this run with CDR included).

**Phase 1 step 2 — same analysis without CDR boxes (`--variant no_cdr`, 28 Oct 2026)**
Matched shuffle, % CRPS increase (with CDR → without CDR):

| Link | With CDR | Without CDR | Verdict |
|---|---|---|---|
| C → function, all (PSMS / IADL) | 5.6* / 8.5* | **5.5* / 8.4*** | robust |
| C → IADL per subtype (stable / steady / behavior-esc.) | 6.7* / 9.8* / 8.7* | **6.9* / 9.7* / 8.1*** | robust in all |
| C → behavior, stable (sev / count) | 12.5* / 14.7* (sd 6–7) | **9.5* / 10.6*** (sd ~3) | survives |
| A → behavior, stable (sev / count) | 7.2* / 7.8* | **3.7* / 4.2*** | survives, halved |
| C → behavior, steady / behavior-esc. | 0.3 / 2.1* | 0.2 / 0.5 | none |
| C → behavior, all | 3.3* / 4.1* | 2.0* / 2.3* | small; driven by stable patients |
| A → MMSE, all | 1.3* | 0.8 (n.s.) | came from CDR boxes; not claimed |
| B → function / cognition | ≈0 | ≈0 | none |

Current ABC picture: **cognition → function** strong and robust everywhere; **cognition and function → behavior only
in the stable (mostly cognitively normal) subtype**; behavior → others none; function → cognition none after removing CDR.
Pending: absolute-change check for the stable-group behavior links (low NPI-Q, mean 0.8, makes % changes large);
`--absolute` option added to `scripts/abc_map_groups.py` (also outputs intact CRPS and change in CRPS points).

**Phase 1 step 3 — absolute changes (no_cdr, matched, `--absolute`, 28 Oct 2026)**
Increase in CRPS points when a domain's history is scrambled (mean ± sd over 3 models); intact CRPS in brackets.

| Link | All | Stable | Steady decliner | Behavior-escalating |
|---|---|---|---|---|
| C → IADL | 0.071* [0.85] | 0.046* [0.66] | 0.094* [0.97] | 0.086* [1.07] |
| A → IADL (own history) | 0.051* | 0.033* | 0.066* | 0.062* |
| **Ratio C / own (IADL)** | **1.4** | **1.4** | **1.4** | **1.4** |
| C → PSMS | 0.027* [0.50] | 0.014 [0.27] | 0.037* [0.56] | 0.036* [0.85] |
| C → NPI-Q sev | 0.025* [1.25] | 0.050* [0.53] | 0.003 | 0.012 |
| A → NPI-Q sev | 0.008 | 0.020* | 0.001 | −0.002 |
| B → NPI-Q sev (own history) | 0.263* | 0.099* | 0.373* | 0.402* |
| C → MMSE (own history) | 0.194* [1.15] | 0.176* [0.98] | 0.209* | 0.205* |

Findings:
1. Cognition history is worth **1.4× function's own history** for forecasting IADL, identically in all three subtypes:
   the most consistent quantitative result so far.
2. Stable-subtype C → behavior is real (consistent across models) but small in points (+0.05 NPI-Q severity on a 0–36
   scale); it is about **half** of what behavior's own history contributes in those patients (0.099). Reported as a
   secondary finding with this framing; function → behavior in stable patients is smaller still (+0.02, ~20% of own).
3. Absolute changes are comparable within an outcome (column), not across outcomes (different scales).

**Phase 1 step 4 — cross-lagged regression (classical check; run 28 Oct 2026)**
`cross_lagged.py`, `scripts/cross_lagged.py`. For consecutive visit pairs (gap 0.5–2 y), each outcome's change to the
next visit is regressed on the three domain levels now (function = IADL, behavior = NPI-Q severity, cognition = MMSE;
z-scored, oriented so positive = worse; MMSE negated), the outcome's own level, age, baseline diagnosis and gap.
OLS with patient-clustered (CR1) standard errors, t-test with G − 1 df; Bonferroni threshold for 15 tests p < 0.0033.
Run on train (all + each subtype) and val (replication). Coefficient = points of worsening per 1 SD worse level.
Note: own-domain coefficients (e.g. function → IADL change) are usually negative (regression to the mean / ceiling)
and are not comparable to the scramble test's own-history effect; the cross-domain cells are the comparison.

Results (coefficient = points of worsening per 1 SD worse level now; SDs: IADL 6.1, NPI-Q sev 3.9, MMSE 5.5;
train 7,603 pairs / 1,997 patients; val 1,637 / 432). Cross-domain cells, all patients:

| Link | Train | Val | Scramble test (matched, no CDR) | Agree? |
|---|---|---|---|---|
| Cognition → PSMS / IADL | +0.44*** / +0.55*** | +0.36*** / +0.56** | 5.5% / 8.4% (1.4× own) | **yes** |
| Behavior → function / cognition | +0.02 / +0.17*** (IADL), +0.02 (MMSE) | +0.04 / +0.07, −0.10 | ≈0 | yes (IADL train only, not replicated) |
| Cognition → behavior (sev) | +0.10 | 0.00 | 2.0% (stable only) | roughly (weak) |
| **Function → behavior** (sev / count) | **+0.41*** / +0.27*** ** | **+0.72** / +0.38*** ** | 0.7% / 0.8% (stable 3.7% / 4.2%) | **no** |
| **Function → cognition** (MMSE) | **+1.10*** ** | **+1.44*** ** | 0.8% (n.s.) | **no** |

Per subtype (train): cognition → function significant in all three; cognition → NPI-Q sev only in steady decliners
(+0.49***, not replicated in val +0.32). Own-domain cells negative as expected (regression to the mean).

Interpretation of the disagreements: the regression uses one score per domain at one visit; the scramble test uses the
model, which sees the full history and all neuropsych tests. Likely explanations: (1) **measurement proxy** — IADL
(money, medications, phone) is cognitively demanding and can stand in for cognitive severity that MMSE alone misses;
(2) **between-person vs within-person** — a standard cross-lagged regression mixes stable differences between people
("sicker people decline faster everywhere") with within-person dynamics (Hamaker et al. 2015 critique).
Tests planned (D21): within/between-person decomposition and richer domain measures.

**Phase 1 step 5 — extended cross-lagged regression (run 28 Oct 2026)**
Four specifications in `scripts/cross_lagged.py`: single (IADL / NPI-Q sev / MMSE), single_within, composite
(function = mean z of IADL and PSMS; cognition = mean z of MMSE and a neuropsych composite: mean of available oriented
test z-scores, ≥ 2 tests; tests flipped if they correlate negatively with worse MMSE; behavior = NPI-Q severity), and
**composite_within (primary)**: each predictor split into the patient's own average (between-person) and deviation
from it (within-person). Output: agreement table of all 10 cross-domain links across specifications, the
between-person part, and the primary specification per subtype. Caveat: patient average uses all of that patient's visits.

Results. Neuropsych composite: 13 tests (clock, CERAD delay/total, animal fluency, digit span, Trails A/B, logical
memory I/II, visual reproduction I/II, Boston naming, COWAT), all scaled so higher = better and flipped (r with worse
MMSE −0.49 to −0.69). Composite available for 7,594 / 7,603 train pairs.

Cross-domain coefficients, all patients (train → val; points of worsening per 1 SD worse):

| Link | single | composite | composite_within (primary) | Scramble test |
|---|---|---|---|---|
| Cognition → PSMS | +0.44*** → +0.36*** | +0.38*** → +0.33*** | **+1.23*** → +1.37*** ** | yes (5.5%) |
| Cognition → IADL | +0.55*** → +0.56** | +0.66*** → +0.74*** | **+1.64*** → +1.37*** ** | yes (8.4%, 1.4× own) |
| Function → MMSE | +1.10*** → +1.44*** | +0.67*** → +0.81*** | **+1.67*** → +1.80*** ** | **no** (0.8%, n.s.) |
| Function → NPI-Q sev | +0.41*** → +0.72** | +0.08 → +0.48* | +0.05 → +1.17*** | ≈0 (stable 3.7%) |
| Cognition → NPI-Q sev | +0.10 → 0.00 | +0.30*** → +0.21 | +0.59** → +0.07 | small (stable only) |
| Behavior → function / MMSE | IADL +0.17*** → +0.07 | IADL +0.17*** → +0.10 | ≈0 → ≈0 | ≈0 |

Per subtype (composite_within, train): cognition → PSMS/IADL significant in all three (PSMS +0.73 / +1.15 / +2.47;
IADL +0.95 / +2.22 / +1.59); function → MMSE significant in all three (+2.19 / +1.73 / +1.19).

Reading:
1. **Robust in both methods, all specifications, both splits:** cognition → function; behavior → nothing.
2. **Function → behavior and cognition → behavior: not replicated** across splits (significant in one split only) →
   no robust link.
3. **Function → cognition: robust in the regression, absent in the scramble test** — the one real disagreement.
   Candidate explanations: (a) the regression knows only current levels; worse function may mark a person who is in a
   declining phase (a proxy for cognitive slope), while the model sees cognition's full history and slope, so function
   adds nothing unique there; (b) within-person estimates can carry a shared time trend (later visits = worse in both
   domains) and the patient mean uses future visits. Test (D22): add each domain's previous change (t−1 → t) and years
   since enrollment to the regression.

**Phase 1 step 6 — history-adjusted regression (run 28 Oct 2026)**
`scripts/cross_lagged.py` section "HISTORY-ADJUSTED": adds each domain's previous slope (points/year from visit t−1 to t:
IADL, PSMS, NPI-Q severity, MMSE, neuropsych composite) and years since entry, i.e. what the deep model already knows.
Pairs need three consecutive visits (gaps 0.5–2 y). Columns compared on the same subset: composite, composite + history,
within, within + history; plus all terms of the MMSE-change model and per-subtype results.
Output: `outputs/cross_lagged_<split>_history.csv`. Decisive cell: function → MMSE.

Results (history subset: train 4,327 pairs / 1,332 patients; val 935 / 284). Composite levels, same subset,
without → with history covariates (train | val):

| Link | Train | Val | Verdict |
|---|---|---|---|
| Cognition → PSMS | +0.34*** → +0.30*** | +0.40*** → +0.36** | survives history |
| Cognition → IADL | +0.61*** → +0.48*** | +0.76*** → +0.71*** | survives history |
| **Function → MMSE** | +0.69*** → **+0.53*** ** | +0.60** → **+0.22 (n.s.)** | shrinks 23% / 63%; weak |
| Cognition → NPI-Q sev | +0.30*** → +0.25** | +0.18 → +0.30 | small, same direction in both |
| Cognition → NPI-Q count | +0.15*** → +0.13** | +0.12 → +0.17 | small, same direction in both |
| Function → NPI-Q sev | −0.10 → −0.26* | +0.48* → +0.27 | inconsistent sign: none |
| Behavior → function / MMSE | IADL +0.15* → +0.14*; MMSE ≈0 | ≈0 | none (not replicated) |

MMSE-change model with history (train | val): cognition level +1.40*** | +1.29***; MMSE previous slope −0.48*** |
−0.68***; IADL previous slope +0.23** | +0.40**; neuropsych previous slope +0.10** | +0.20*; years since entry
+0.08* | +0.22**; function level +0.53*** | +0.22 (n.s.). Recent IADL decline still predicts MMSE decline a little.

**Phase 1 conclusion — consolidated ABC map**

| Link | Status | Evidence |
|---|---|---|
| **Cognition → function** | **Robust** | Scramble (1.4× own history, every subtype) + regression (all 4 specifications, history-adjusted, both splits, all subtypes) |
| Function → cognition | Weak / possible | Regression only; shrinks with history (train +0.53***, val +0.22 n.s.); scramble ≈0 |
| Cognition → behavior | Weak / possible | Regression composite +0.13 to +0.30 (train significant, val same direction); scramble small, stable subtype only |
| Function → behavior | None | Inconsistent sign across splits; scramble ≈0 overall |
| Behavior → function / cognition | **None** | Both methods ≈0 |

Within-person coefficients are larger and noisier (patient mean uses future visits); the **history-adjusted composite
level model is the primary regression result**.

**Interpretation and limits (for the paper):**
- This is **directed predictive influence (Granger-style), not causation**: hidden common causes (neuropathology),
  test sensitivity/timing, unmeasured factors (medications, caregivers) and model dependence remain possible.
- Validity: same model, only the patient–history link broken; realistic replacement values; past only; diagonals
  behave as expected; consistent across seeds and robust to removing CDR.
- Limits: correlated domains (information leaks through other inputs → underestimates); unrealistic combinations
  (→ may overestimate); **the anchor is not scrambled** (own last score still given → diagonal, especially
  function → function, understated); single permutation; random pairing across diagnoses ("sicker overall" effect).

**Why most links look weak** (analysis 23 Oct): (1) one-visit horizon (~1 year) leaves little change to explain
beyond the own last score; (2) domains overlap (sicker patients worse everywhere); (3) the shared encoder lets
cross-domain information enter each block directly, so W is redundant and the lasso drives it to 0; (4) NPI-Q is noisy;
(5) some asymmetry may be real (cognition → function direction). Plan to address: Section 13.

---

## 9. Progression subtypes (Aim 1)

**Choice of J** (3 seeds each): CRPS equivalent for J = 2, 3, 4. J = 3 recovers the same three subtypes in every
seed; J = 2 merges the behavior-escalating group into general decliners; J = 4 splits steady decliners inconsistently.
ARI between seeds: J2 0.38–0.63, J3 0.41–0.45, J4 0.33–0.55 → soft phenotypes on a continuum.

**Consensus** (`consensus.py`): labels matched across seeds (Hungarian algorithm on shared patients), probabilities
averaged. Seeds agree with consensus for 82–88% of patients (ARI 0.56–0.67). Names from observed progression.

| Subtype | Share train / val | NPI-Q sev /yr | IADL /yr | PSMS /yr | MMSE /yr | Baseline profile |
|---|---|---|---|---|---|---|
| Stable | 41% / 42% | −0.2 | +0.4 / +0.5 | +0.2 / +0.3 | −0.4 | youngest (~68), 64% normal, NPI-Q 0.8, MMSE 27.4, APOE ε4 0.32 |
| Steady decliner | 40% / 37% | ≈0 | +1.1 / +0.8 | +0.7 / +0.5 | −1.2 / −1.1 | ~72 y, 50% dementia, NPI-Q 3.2, MMSE 24.7, ε4 0.43 |
| Behavior-escalating | 19% / 20% | **+1.3 / +1.0** | **+2.0 / +1.8** | **+1.4 / +1.2** | **−2.0 / −1.6** | ~72 y, 56% dementia, **NPI-Q 6.5**, MMSE 23.9, ε4 0.44 |

(For PSMS, IADL, NPI-Q higher = worse.) Train counts: 1,054 / 1,025 / 488; val 233 / 207 / 112.
- Within diagnosis (train): MCI behavior-escalating NPI-Q +1.5/yr vs −0.4 in others, MMSE −0.9; dementia
  behavior-escalating MMSE −3.1/yr vs −1.8/−2.2, PSMS +2.4. In normal patients the behavioral rise (+0.8 train) did
  **not** replicate in val (+0.1) → claimed for MCI and dementia only.
- Behavior-escalating patients start with the highest symptom burden yet worsen (opposite of regression to the mean).

**Early identification of new patients** (val, ≥5 visits, n = 212; chance ≈ 33%):

| Visits seen | Overall | Stable recall | Steady recall | Behavior-escalating recall |
|---|---|---|---|---|
| 1 | 49% | 69% | 40% | 23% |
| 2 | 56% | 78% | 35% | 50% |
| 3 | 60% | 79% | 37% | 61% |
| 4 | 68% | 83% | 45% | 80% |

Caveats: per-year contrasts partly circular (subtypes defined from trajectories); evidence = val replication, seed
stability, within-diagnosis consistency, early predictability. Precision (PPV) still to add.

**Visualization:** `scripts/plot_subtypes.py` (written 9 Oct, tested on synthetic data; real figures not yet produced):
Figure 1 = mean observed MMSE, IADL, NPI-Q severity by years since enrollment per subtype with 95% CI (all patients
and MCI-at-entry); Figure 2 = same for J = 2, 3, 4, colored by overlap with J = 3 subtypes (dashed = second subtype
mapping to the same color). Saves aggregated CSVs only. Caption caveat: observed means among patients still followed
(dropout bias). Validated color-blind-safe palette: stable #1baf7a, steady #2a78d6, behavior-escalating #eb6834.

---

## 10. Evaluation methodology (for the paper)
- Point forecast for MAE = predictive **median**; RMSE uses the mean; probabilistic: NLL, **CRPS** (main metric),
  90% interval coverage and width.
- Predictive distribution = mixture of beta-binomials over posterior samples and subtypes, weighted by the **online**
  subtype posterior (only past visits).
- Baselines on identical positions: plain LOCF and probabilistic LOCF.
- Training: every next visit of every training patient is a task, from past visits only (causal mask). Split is by
  patient (family group), not by time.
- "Active units" (KL > 0.01 per dimension) does not prove use; use the **shuffle tests** (`diagnose.py`).
- Comparisons across configurations use 3 seeds; differences > ~2 SD of seed noise treated as real.

---

## 11. Ablation study (complete)
`scripts/ablations.py`, 16 variants × 3 seeds vs base J3. % change in CRPS vs full model (+ = worse without the part,
− = better), * = beyond 2 SD of run-to-run spread. Full-model CRPS 0.499 / 0.850 / 1.244 / 0.771 / 1.144.

| Variant | PSMS | IADL | NPI sev | NPI cnt | MMSE |
|---|---|---|---|---|---|
| **Inputs removed** | | | | | |
| Past ABC scores | +2.4 | +8.2* | +1.0 | +1.0 | +9.8* |
| Missing-data masks | +0.5 | +4.1* | +0.8 | +1.4 | +3.1* |
| Clinical | −1.2 | +0.7 | −1.0 | −1.5 | −1.7* |
| Biomarkers | −4.4 | −2.1 | −2.0 | −1.8 | −0.2 |
| Demographic | +1.7 | −0.3 | −0.1 | +0.2 | +0.5 |
| Genomic | −1.0 | −0.5 | +0.3 | +0.3 | −0.6 |
| Social | −1.5 | −0.8 | +1.0 | +0.7 | −0.2 |
| Caregiver | −1.2 | −1.6 | −0.3 | −0.2 | −0.9 |
| **Architecture changed** | | | | | |
| Decoders read past scores (paper_context) | −3.5 | −4.2* | −0.3 | −0.1 | −1.8* |
| No change-from-last (anchor) | +2.3 | +1.3 | −2.0 | −1.8 | +1.7 |
| No ODE | −2.2 | −2.7 | +1.3 | +1.2 | −0.9 |
| Stochastic ODE (SDE) | −1.5 | −1.3 | +0.8 | +1.1 | +0.4 |
| One subtype | −1.4 | −1.4 | −1.5 | −0.6 | −0.6 |
| Deterministic state | +0.2 | +0.4 | −0.6 | 0.0 | +1.3 |
| No coupling W | −0.1 | +0.2 | −0.7 | −0.6 | +0.6 |
| No Time2Vec | 0.0 | −1.1 | +0.4 | +0.5 | +2.2 |

Conclusions:
- One-step accuracy comes from **past ABC scores** and **missing-data masks**.
- ODE, subtypes, stochastic state, coupling, time encoding, and demographic/genomic/social/caregiver/biomarker
  categories: no measurable effect on next-visit accuracy → justified by Aims 1 and 3 (subtypes, simulation), not
  one-step accuracy. Kept for possible value at longer horizons and for Aim 3 (e.g. caregiver as a modifiable factor).
- **paper_context** (decoders also attend to ABC history) improves IADL/MMSE by 2–4%. Not adopted yet: first check with
  `diagnose.py` that latent blocks are still used (risk of a shortcut that bypasses z).
- Biomarkers slightly better removed (n.s.); RBM covers only 16% of patients.

---

## 12. Presentations and deliverables

| Date | Deliverable | Content |
|---|---|---|
| 8–9 Oct 2026 | Slides "ABC Trajectory Mapping — Progress Update" (14 slides) and Docs report "ABC Trajectory Mapping: Progress Report on Aims 1 and 2" (both claude.ai artifacts) | High-level results for the 9 Oct professor meeting |
| 19 Oct 2026 | Slides "ABC Trajectory Mapping — Methods and Results" (17 slides) | Overview, 5-step preprocessing, cohort and outcome ranges, architecture diagram, changes from the draft, forecasting, ABC map, ablation summary, full ablation table, subtypes, subtype per-year chart, within-diagnosis, early identification, caveats, next steps, questions |
| 20 Oct 2026 | `architecture_v2` figure (PNG, JPG 2800×1336, PDF, SVG) | Paper-style 6-panel architecture updated to the current model |
| 30 Oct 2026 | Weekly report (Project doc `claude/reports/weekly_2026-10-30.md`) | Status of last week's 8 ideas; Phase 1 results; Phase 2 first results; current ABC map |
| 28 Oct 2026 | Phase 1 ABC summary, 3 slides: Project doc `claude/slides/ABC_map_Phase1_slides.md` (text version; PowerPoint `ABC_map_Phase1.pptx` built, not storable in project docs) | ABC network diagram with key numbers; two-method evidence table; robustness, limits, Phase 2 |
| 9 Nov 2026 | Slides "How Function, Behavior and Cognition Relate" (12 slides, claude.ai Slides artifact) for the 10 Nov meeting | ABC map, C–B levels/co-decline, direction (forward vs reverse), prediction 1–3 visits and onset, robustness, onset curves (risk-set), apathy → dementia diagnosis, multi-year forecasts and scramble per horizon, claims, next steps |
| 9 Oct 2026 | `scripts/plot_subtypes.py` | Subtype trajectory figures (to run on the workstation) |

Questions raised for the professor: which inputs are modifiable for Aim 3; one paper or two (methods paper, e.g.
CHIL 2027, plus clinical subtype paper, e.g. Alzheimer's & Dementia: DADM); request NACC access for external validation;
meaning of STUDYID.

**NACC** (external validation candidate): National Alzheimer's Coordinating Center (Univ. of Washington, NIA-funded),
Uniform Data Set from ~30+ ADRCs, >45,000 participants (verify current numbers). TARCC forms follow the UDS. Mapping
issues: MMSE replaced by MoCA in UDS v3 (2015) → conversion table; function measured by FAQ instead of PSMS/IADL;
NPI-Q and CDR identical. Free data request with a data use agreement.

---

## 13. Current plan: making ABC relationships clear (decided 28 Oct 2026)

Goal: the professor's team focuses on how function, behavior and cognition influence each other. Principle: design the
model so links **can** appear and are measured fairly; a link that stays near zero after these changes is a finding,
not a failure. Choices (e.g. lasso strength) are made on validation accuracy, not on link size.

| Phase | Work | Est. time |
|---|---|---|
| 1. Quick checks (current model, no retraining) — **done 28 Oct (D17–D23)** | ABC map per subtype; diagnosis-matched scramble; 10 repeated shuffles for error bars; classic cross-lagged panel model as independent statistical check | 2 days |
| 2. Domain-separated encoders | Block A built only from function inputs, B from behavior, C from cognition, S from context (demographic, clinical, biomarker, genomic, social, caregiver), so cross-domain information must pass through W → **W becomes the ABC map**; weaker/tuned lasso; W per subtype; optional nonlinear coupling read via ∂f_A/∂z_C | 7 days |
| 3. Multi-year forecasts | Forecast 1, 2, 3 visits ahead by rolling the ODE without re-encoding; scramble test at 2–3 years (also needed for Aim 3) | 4 days |
| 4. Validation | Synthetic data with known links (does the model recover them?); 5 seeds with confidence intervals; agreement of 3 methods (W, scramble at multi-year, cross-lagged model); optional NPI-Q symptom clusters (mood / agitation / psychosis) | 5 days |

Final deliverable: ABC network figure (A, B, C nodes, arrows sized by strength, one panel per subtype, with CIs).
Other pending improvements: block-size sensitivity (4/4/4/4, 4/8/8/8, 4/16/16/16, 0/8/8/8); scramble only the most
recent vs older visits (how far back influence reaches).

---

### 13.1 Cognition → behavior, symptom-level tests (pre-specified 9 Nov 2026, D27)

Why: the thesis committee notes that the literature has plenty of evidence that cognition and behavior are linked; our
tests (one-year change in **total** NPI-Q beyond its own history) found only a weak link. The two are not in conflict:
most published evidence is (a) between-person ("people with worse cognition have more symptoms"), (b) about specific
symptoms (psychosis, apathy, agitation), (c) over longer follow-up, or (d) about new-onset symptoms. Total NPI-Q mixes
symptoms that move in different directions, is noisy over one year, and is 0 at 48.8% of visits.

Code: `behavior_groups.py`, `scripts/behavior_groups.py`, `tests/test_behavior_groups.py` (5 tests);
`cross_lagged.visit_pairs` gained `lag=` (default 1, unchanged). NPI-Q items are read from the raw file
(`data/raw/TARCC_Main_Data.xlsx`, cached as `data/processed/npi_items.csv`) with the same validity rules as the
outcome, aligned to tensor positions by visit rank; the script stops unless the item total equals the model's
NPIQ_SEV at >99% of visits.

**Symptom groups (EADC-NPI four factors, Aalten et al. 2007):** psychosis = delusions, hallucinations, night-time
behavior; hyperactivity = agitation, elation, disinhibition, irritability, motor disturbance; affective = depression,
anxiety; apathy = apathy, appetite. Total (ALL12) reported for comparison.

**Pre-specified analyses** (cognition = MMSE + neuropsych composite, function = IADL + PSMS composite, both z-scored,
worse = higher; patient-clustered SEs; per 1 SD worse cognition):
1. Levels: group severity now ~ cognition now + age (adjusted version: + function). The literature's claim.
2. Change: group severity change to the next visit ~ cognition + function + own level + age + diagnosis + gap;
   **primary = with history covariates** (D23 rule) plus the group's own previous slope; also 2 and 3 visits ahead.
3. Onset (discrete-time hazard, pooled logistic regression): group absent at t → present at t+1 ~ cognition + function
   + covariates; secondary: + recent MMSE and neuropsych decline. Odds ratios per 1 SD worse.
4. Slopes (two-stage parallel process): patient behavior slope ~ MMSE decline slope + baselines + age (≥ 3 visits).
5. Between-person part of total NPI-Q, from the existing composite_within regression.

**Hypotheses, written before running:** cognition → psychosis, apathy, hyperactivity positive; cognition → affective
weak or absent (comparison group). **Rules:** Bonferroni for 4 groups (p < 0.0125) on training patients; a link is
**confirmed** if it also has the same sign and p < 0.05 in validation patients; every analysis is reported, including
null results; no new groupings or outcomes are added after seeing results without a new decision entry.
If symptom groups show the link, next is the scramble test and ABC map on those groups (idea 8), then multi-year
model forecasts (Phase 3).

**Results (run 9 Nov 2026).** Alignment check: raw item total = model NPIQ_SEV at 100% of visits (train 9,850,
val 2,119). Visits with any symptom (train): psychosis 22%, hyperactivity 33%, affective 31%, apathy 26%, any 49%.
Pairs: lag 1/2/3 = 7,603 / 5,640 / 4,037 train; 1,637 / 1,205 / 860 val. Cognition coefficients per 1 SD worse
(train → val; † = p < 0.0125; **C** = confirmed by the pre-specified rule: † in train and same sign with p < 0.05 in val):

| Analysis | Psychosis | Hyperactivity | Affective | Apathy | Total NPI-Q |
|---|---|---|---|---|---|
| Levels (+ age) | +0.39† → +0.32† **C** | +0.80† → +0.65† **C** | +0.37† → +0.37† **C** | +0.41† → +0.34† **C** | +1.97† → +1.68† **C** |
| Levels + function | +0.15† → −0.01 | +0.42† → +0.16 | +0.24† → +0.15 | +0.22† → +0.12 | +1.03† → +0.42 |
| Change, 1 visit | +0.06* → +0.05 | +0.12† → +0.06 | +0.07† → +0.10 | +0.07† → −0.03 | +0.30† → +0.21 |
| Change, 1 visit + history (primary) | +0.06* → +0.03 | +0.12† → +0.11 | +0.06* → +0.18† | +0.03 → −0.04 | +0.26† → +0.33 |
| Change, 2 visits | +0.08† → +0.11 | +0.19† → +0.16 | +0.07* → +0.20† | +0.05 → +0.02 | +0.37† → +0.49* **C** |
| Change, 3 visits | +0.10† → +0.05 | +0.18† → +0.13 | +0.11† → +0.19* **C** | +0.10† → +0.01 | +0.47† → +0.39 |
| Onset (OR) | 1.26† → 1.07 | 1.46† → 1.16 | 1.42† → 1.54† **C** | 1.32† → 1.27 | 1.51† → 1.29 |
| Slopes (pts/yr per SD faster MMSE decline) | +0.11† → +0.08† **C** | +0.13† → +0.11 | +0.08† → +0.09† **C** | +0.10† → +0.08† **C** | +0.41† → +0.35† **C** |

Spearman r (MMSE decline slope vs behavior slope): train 0.14–0.22, val 0.13–0.32 (1,557 / 339 patients).
Onset + recent decline: previous-interval MMSE/neuropsych slopes add nothing (OR 0.94–1.10 train; val ≈1, apathy
0.78* opposite sign) → the **level** of impairment, not last year's speed, predicts new symptoms.
Between-person part, total NPI-Q change: +0.23** → +0.29* (confirmed).
Function → behavior (same models): levels + function † in both splits for all groups; onset of psychosis OR 1.19† →
1.50† (confirmed); change of apathy +0.07† → +0.18† (lag 1, not history-adjusted); history-adjusted ≈0 in train.

**Reading:**
1. **The committee's claim is confirmed:** worse cognition goes with more symptoms of every type (levels, both splits),
   and patients whose cognition declines faster also worsen faster behaviorally (slopes; 3 of 4 groups + total).
2. **Prediction forward in time:** in training patients worse cognition predicts worsening of every group at 1, 2 and 3
   visits and new symptoms (OR 1.26–1.51 per SD), all Bonferroni-significant. Replicated in validation for total
   NPI-Q at 2 visits and for affective symptoms (3 visits, onset; also † at 1 visit with history and 2 visits).
   Other validation estimates have the same sign but are not significant (validation has ~1/5 of the pairs).
3. Effects are **small**: +0.1–0.5 NPI-Q points per SD per 1–3 years; onset odds +26–51% per SD.
4. **Overlap with function:** with function in the model, cognition's level association halves (train) and is not
   significant in validation; function predicts behavior levels as strongly. The behavior link is with overall
   cognitive-functional severity, not specifically cognition.
5. **Pre-specified specificity hypothesis not supported:** affective symptoms (the expected null) are linked as
   strongly as the others and replicate best; the link is general across symptom groups.
6. Consistent with Phase 1: the earlier "weak" verdict came from requiring one-year total NPI-Q change beyond
   behavior's own history and from validation power; the direction was always positive.

### 13.2 Strengthening checks (pre-specified 9 Nov 2026, D29)
Code: `behavior_checks.py`, `scripts/behavior_checks.py`, `tests/test_behavior_checks.py` (3 tests);
`behavior_groups.change_model/onset_model` gained `extra=` covariates and a standardized scale (`dep_sd`);
the visit table keeps the NPI-Q informant. Raw cache: `data/processed/behavior_raw_v2.csv`.
Figure: `outputs/figures/onset_aligned_<split>.png` (+ aggregated CSV).

1. **Direction.** Forward (cognition → group change) vs reverse (group level → MMSE change, same covariates:
   cognition and function composites, own MMSE level, age, diagnosis, gap; lag 1 with history = primary; lag 2),
   compared as standardized coefficients (coefficient / SD of the outcome's change). Plus conversion to dementia:
   non-demented visits, P(demented at next visit) ~ each behavior group + cognition + function + age + gap.
   **Hypothesis:** reverse effects ≈ 0 for every group (as for total NPI-Q → MMSE in Phase 1) and smaller than the
   forward effects. Open (no direction stated): behavior → dementia conversion (mild behavioral impairment literature
   reports it); any replicated reverse effect is reported and weakens the directional claim.
2. **Sensitivity** of the forward effects (lag 1 + history, lag 2, onset):
   (a) + anti-dementia medication now, DSM depression and other psychiatric diagnosis, psychiatric history, and
   psychotropic flags parsed from prescription names A–D (antipsychotic, antidepressant, anxiolytic/hypnotic; partial
   capture: at most 4 names per visit; no name recorded → 0); (b) pairs with the same NPI-Q informant at both visits;
   (c) within baseline diagnosis (normal, MCI/other, dementia).
   **Rule:** robust if the estimate keeps its sign and ≥ 50% of its size under (a) and (b). Within diagnosis
   (exploratory): larger in MCI/dementia than in normal would indicate dose-response.
3. **Onset-aligned curves.** MMSE at visits −3…+2 around the first visit with each symptom group (cases: absent at ≥ 1
   earlier visit) vs matched never-symptom patients (same baseline diagnosis, ≥ k+1 visits, aligned at the same visit
   number). Reported: case − control MMSE one visit before onset, change over the two visits before, change into onset
   (Welch t-tests). Expectation from D28: cases worse in **level** before onset, without a faster prior decline.

**Results (run 9 Nov 2026; train → val).**

*1. Direction (standardized per 1 SD; forward = cognition → group change; reverse = group → MMSE change):*

| | Psychosis | Hyperactivity | Affective | Apathy | Total |
|---|---|---|---|---|---|
| Forward, lag 1 + history | +0.069* → +0.026 | +0.091† → +0.080 | +0.066* → +0.192† | +0.033 → −0.042 | +0.095† → +0.113 |
| Forward, lag 2 | +0.083† → +0.099 | +0.121† → +0.096 | +0.068* → +0.187† | +0.051 → +0.018 | +0.117† → +0.143* |
| Reverse, lag 1 + history | +0.012 → −0.055 | +0.021 → +0.006 | −0.022 → −0.044 | +0.002 → −0.037 | +0.008 → −0.038 |
| Reverse, lag 2 | +0.019 → −0.046 | +0.016 → −0.004 | −0.032 → −0.016 | +0.013 → −0.053 | +0.007 → −0.036 |

Reverse effects: none significant in either split (raw −0.19 to +0.06 MMSE points per SD). **Hypothesis supported:**
behavior does not predict faster cognitive-test decline; cognition predicts behavior.

Conversion to dementia (non-demented visits; events 88/4,544 train, 24/955 val), OR per 1 SD of behavior, adjusted for
cognition and function: psychosis 1.31† → 1.24; hyperactivity 1.25† → 0.95; affective 1.15 → 1.08; **apathy 1.24† →
1.38* (confirmed)**; total 1.30† → 1.19. Cognition OR ≈ 2.5 and function 1.2–1.6 in both splits. Reading: behavior
(mainly apathy) predicts receiving a dementia **diagnosis**, consistent with the mild-behavioral-impairment literature,
although it does not predict MMSE decline. Possible reasons: the consensus diagnosis uses clinical judgment that sees
behavior and function; behavior may mark non-memory neurodegeneration. Few validation events (24).

*2. Sensitivity:*
- Medications: the prescription-name fields are almost empty (names recorded at 7.0% / 6.1% of visits; psychotropics
  ≈ 0%) → **psychotropic adjustment not achieved**; the "meds" models adjust for anti-dementia medication, DSM
  depression and psychiatric history only (D1_OTHPSY not an input). Under this adjustment and with same-informant
  pairs (89% of pairs), every forward estimate keeps its sign and ≥ 75% of its size (e.g. total lag 1 + history
  +0.26 → +0.22 meds, +0.28 same informant; onset ORs 1.26–1.51 → 1.24–1.41; val affective +0.18 → +0.19 / +0.21)
  → **robust by the pre-specified rule**.
- Within baseline diagnosis (coefficients per 1 SD **within** the stratum, so scales differ between strata):
  normal: small but significant in train (total +0.10† lag 1, +0.17† lag 2; onset ORs 1.32–1.51†), ≈ 0 in val except
  onset of apathy 1.48† and affective 1.41*; MCI/other: ≈ 0 or negative, n.s. in both (700 / 179 pairs);
  dementia: largest point estimates (total +0.32 → +0.88* lag 1; +0.44* → +1.23† lag 2; hyperactivity +0.30† train;
  affective +0.44† / +0.48† val). Pattern: cognition → behavior worsening is strongest in dementia; symptom onset
  is predicted mostly among cognitively normal patients (most at-risk pairs are there; 158 / 45 in dementia).

*3. Onset-aligned MMSE (case − matched control):*

| Group | One visit before onset | Change over the 2 visits before | Change into onset |
|---|---|---|---|
| Psychosis | −1.01** → −1.50 (p 0.07) | −0.45 (p 0.05) → −0.17 | −0.16 → −0.25 |
| Hyperactivity | −0.82** → −0.13 | −0.17 → +0.04 | **−0.42* → −1.34**** |
| Affective | −0.55 → −0.87 | −0.37 → +0.07 | −0.01 → −0.56 |
| Apathy | −0.30 → +0.05 | −0.19 → +0.19 | −0.90*** → −0.06 |

Cases: 464 / 439 / 464 / 512 train; 114 / 90 / 102 / 111 val. Reading: patients who develop **psychosis** already
have ~1–1.5 points lower MMSE beforehand (both splits same direction); **hyperactivity** appears together with an extra
cognitive drop (both splits); no group shows a clearly faster decline before onset (as in D28).
**Superseded by D31:** these used "never-symptom" controls, which condition on the future (biased).

*3 (primary, risk-set controls, D31; case − control, train → val; cases 464/439/464/512 → 114/90/102/112):*

| Group | One visit before onset | Change over the 2 visits before | Change into onset |
|---|---|---|---|
| Psychosis | −0.83* → −0.83 (n.s.) | −0.54* → +0.24 | −0.32 → +0.11 |
| Hyperactivity | −0.69* → 0.00 | −0.10 → +0.89 | **−0.46* → −1.51**** |
| Affective | −0.91** → −0.40 | −0.57* → +0.35 | +0.07 → −0.87* |
| Apathy | −0.67* → −0.07 | −0.43* → −0.02 | −0.52** → −0.08 |

Reading: in training patients, every symptom group appears in people whose MMSE is ~0.7–0.9 points lower one visit
before, and (except hyperactivity) who declined ~0.4–0.6 points faster over the preceding interval. Validation (≈ 1/5
of cases) does not replicate the pre-onset differences (same sign for level in psychosis/affective only).
**Replicated in both splits: hyperactivity appears together with an extra MMSE drop** (−0.46 → −1.51), robust to the
control definition. The faster pre-onset decline in training is unadjusted for level, so it does not contradict D28
(prior slope adds nothing once the current level is in the model).

### 13.3 Phase 3: multi-year forecasts (pre-specified 9 Nov 2026, D32)
Code: `horizons.py`, `scripts/horizons.py`, `tests/test_horizons.py` (5 tests). Runs: J3_s1–s3 (base model),
validation split. Step 1 uses the trained models **without retraining**.

**Forecast at horizon h** (h = 1, 2, 3 visits ahead): made at origin visit t from information up to t only —
z_t from the causal encoder; the ODE integrated once over the whole gap t_abs[t+h] − t_abs[t] (RK4 steps × h);
decoders with visit t's context tokens and the anchor (last observed scores up to t); subtype weights from the
online posterior (transitions before t). Visits t+1…t+h−1 are never read (tested). h = 1 reproduces `evaluate.py`.
**Baselines on the same forecasts:** probabilistic LOCF with the training change distribution **at the same
horizon** (CRPS, coverage); LOCF and a personal linear trend from the last two observed scores (MAE).
**Scramble test per horizon:** diagnosis-matched, no-CDR domain inputs, 5 repeats, % and CRPS points.

**Hypotheses:** (H1) the model beats probabilistic LOCF in CRPS at h = 2 and 3 on all five outcomes, with the gain
growing with h for function and cognition; (H2) 90% coverage stays within 85–95%; (H3) cognition → function grows
with h, and cognition → behavior exceeds 2 sd at h ≥ 2 (as in the regression, Sections 13.1–13.2); behavior →
cognition stays ≈ 0.
**Decision rule:** if H1 fails at h ≥ 2 or coverage < 85%, step 2 = retrain with a multi-horizon objective (targets
1–3 visits ahead in training; config switch; 3 seeds) and repeat. Caveats: one-step-trained decoders are used for
longer gaps (extrapolation); patients with ≥ t+3 visits are a selected (longer-followed) group, so horizons are
compared with baselines on identical forecasts, not with each other.

**Results (run 9 Nov 2026; J3_s1–s3, validation; forecasts h1/h2/h3 ≈ 1,640 / 1,210 / 860; median gap 1.0 / 2.0 /
3.0 years).** h = 1 reproduces the Section 7 numbers exactly.

| Outcome | CRPS gain vs prob. LOCF h1 / h2 / h3 | MAE model vs LOCF at h3 | Coverage h1 / h2 / h3 |
|---|---|---|---|
| PSMS | 22.1 / 27.1 / 27.5% | 1.01 vs 1.27 | 0.96 / 0.93 / 0.92 |
| IADL | 33.9 / 38.4 / 37.6% | 1.73 vs 2.73 | 0.94 / 0.91 / 0.89 |
| NPI-Q severity | 11.6 / 9.6 / 4.7% (sd 4.0) | 2.03 vs 1.96 | 0.93 / 0.91 / 0.90 |
| NPI-Q count | 9.3 / 9.8 / 7.9% | 1.27 vs 1.30 | 0.94 / 0.92 / 0.91 |
| MMSE | 19.1 / 25.5 / 28.9% | 2.03 vs 2.76 | 0.94 / 0.92 / 0.90 |

Personal linear trend is worse than LOCF on every outcome and horizon (noisy two-point slopes).
**H1 supported:** the model beats horizon-matched probabilistic LOCF at 2 and 3 visits on all five outcomes (NPI-Q
severity at h3 only marginally: 4.7 ± 4.0%; median MAE slightly worse than LOCF); gains grow with horizon for MMSE
(19 → 29%) and PSMS (22 → 28%), plateau for IADL (34 → 38%). **H2 supported:** coverage 0.89–0.96, drifting from
slightly conservative to nominal. → Pre-specified rule does not require multi-horizon retraining for accuracy.

Scramble test per horizon (matched, no CDR, 5 repeats; % CRPS increase / change in CRPS points; * = > 2 sd):

| Link | h1 | h2 | h3 |
|---|---|---|---|
| C → IADL | 8.2* / 0.070* | 7.4* / 0.083* | 4.4* / 0.059* |
| C → PSMS | 5.9* / 0.029* | 6.6* / 0.043* | 4.3* / 0.034* |
| A → IADL (own) | 5.3* / 0.045* | 6.6* / 0.074* | 7.6* / 0.102* |
| C → NPI-Q sev | 2.0* / 0.025* | 0.2 / 0.002 | −0.4 / −0.006 |
| C → NPI-Q count | 2.3* / 0.018* | 0.2 / 0.002 | −0.5 / −0.005 |
| A → MMSE | 0.8 | 1.2 | 0.9 |
| B → A / C | ≈ 0 | ≈ 0 | ≈ 0 (MMSE −0.7, i.e. none) |
| B → B (own) | 20.9* / 0.260* | 16.1* / 0.227* | 12.0* / 0.178* |
| C → C (own) | 16.7* / 0.191* | 14.0* / 0.183* | 13.2* / 0.197* |

**H3 not supported in the model:** cognition → function stays significant at every horizon but does not grow (ratio
to function's own history falls 1.6 → 1.1 → 0.6); cognition → behavior is present only one visit ahead and vanishes
at 2–3 visits, unlike the regression (13.1). Behavior → others ≈ 0 (supported).
Likely reasons: the models were trained only for one-step forecasts, so nothing taught the dynamics to carry
cross-domain information over 2–3 years (the shared encoder puts cognition information into z at visit t, but the ODE
was never asked to propagate it); the regression cognition → behavior effect is small (~0.1 SD) and may be below
what 5 scramble repeats can detect; the model's own behavior forecasts barely beat LOCF at 3 years.

**Step 2 results: multi-horizon models MH_s1–s3 (D34; run 9 Nov 2026, validation).** Training ~47 s/epoch on the
GPU, best epochs 20/21/21 (first annealed epochs), coupling total 2.6–3.4 (J3 ≈ 0).

CRPS, J3 → MH (mean over 3 seeds; ✓ = MH better by > 2 sd of seed noise):

| Outcome | h1 | h2 | h3 |
|---|---|---|---|
| PSMS | 0.498 → 0.503 (+1.0%) | 0.652 → 0.668 (+2.5%) | 0.790 → 0.762 (−3.5%) |
| IADL | 0.850 → 0.854 (+0.5%) | 1.122 → 1.046 (−6.8%) ✓ | 1.345 → 1.189 (−11.6%) ✓ |
| NPI-Q severity | 1.245 → 1.269 (+1.9%) | 1.408 → 1.420 (+0.9%) | 1.491 → 1.420 (−4.8%) |
| NPI-Q count | 0.771 → 0.788 (+2.2%) | 0.856 → 0.864 (+0.9%) | 0.932 → 0.897 (−3.8%) |
| MMSE | 1.145 → 1.140 (−0.4%) | 1.299 → 1.259 (−3.1%) | 1.493 → 1.338 (−10.4%) ✓ |

Gain vs horizon-matched probabilistic LOCF at h3: IADL 45% (J3 38%), MMSE 36% (29%), PSMS 30% (28%), NPI-Q count 11%
(8%), NPI-Q severity 9% (5%). Coverage 0.91–0.97 at every horizon (J3 at h3: 0.89–0.92).
**D34 adoption rule:** MH improves h2–h3 beyond 2 sd for IADL (h2, h3) and MMSE (h3) and no outcome is clearly worse
at h3, but one-step loss is +2.2% for NPI-Q count (limit 2%) and +1.9% for NPI-Q severity → rule **narrowly not met**
for replacing J3 everywhere.

Scramble test per horizon on MH (matched, no CDR, 5 repeats; % CRPS increase / CRPS points; * = > 2 sd):

| Link | h1 | h2 | h3 | J3 (h1 / h2 / h3, %) |
|---|---|---|---|---|
| C → IADL | 14.5* / 0.124* | 18.8* / 0.197* | 17.5* / 0.208* | 8.2 / 7.4 / 4.4 |
| C → PSMS | 6.8* / 0.034* | 9.7* / 0.065* | 12.8* / 0.097* | 5.9 / 6.6 / 4.3 |
| A → IADL (own) | 6.9* / 0.059* | 9.0* / 0.094* | 9.4* / 0.112* | 5.3 / 6.6 / 7.6 |
| **C → NPI-Q severity** | **3.8* / 0.048*** | **4.1* / 0.059*** | **4.7* / 0.066*** | 2.0 / 0.2 / −0.4 |
| **C → NPI-Q count** | **4.2* / 0.033*** | **4.7* / 0.040*** | **5.3* / 0.048*** | 2.3 / 0.2 / −0.5 |
| A → MMSE | 0.6* | 1.0* | 0.5* | 0.8 / 1.2 / 0.9 |
| B → MMSE | 1.3 | 1.8 | 1.2 | ≈ 0 |
| B → PSMS / IADL | 1.4* / 1.0* | 1.4 / 0.7 | 0.0 / 1.0 | ≈ 0 |
| A → NPI-Q | ≈ 0 | ≈ 0 | ≈ 0 | ≈ 0 |
| B → B (own, sev) | 34.4* | 34.1* | 38.0* | 20.9 / 16.1 / 12.0 |
| C → C (own) | 17.2* | 19.0* | 22.6* | 16.7 / 14.0 / 13.2 |

Reading: trained to forecast 2–3 years ahead, the model's own map **agrees with the statistics**: cognition →
function strong and growing with horizon (≈ 2× function's own history in CRPS points); **cognition → behavior small
but significant at every horizon and growing (3.8 → 4.7% severity, 4.2 → 5.3% count)**; behavior → cognition ≈ 0 at
every horizon (direction preserved); function → cognition small (0.5–1.0%); function ↔ behavior ≈ 0; behavior →
function small at h1 only. H3 (D32) is supported by the multi-horizon model, not by the one-step model.
Not selected on link size: the training option and the adoption rule were fixed before these runs (D34).

### 13.4 All six links under one rule (pre-specified 13 Nov 2026, D36)
Why: cognition ↔ behavior received targeted checks (13.1–13.2); the other links were judged by the general methods
only. Before closing the relationship analysis, every directed link is judged by the same rule.
Code: `all_links.py`, `scripts/all_links.py`, `tests/test_all_links.py` (2 tests). Inputs: processed tensors,
consensus files, `data/processed/behavior_raw_v2.csv` (informant), MH scramble files (13.3).

- **Statistics:** cross-lagged regression with composite levels (function = IADL + PSMS, behavior = NPI-Q severity,
  cognition = MMSE + neuropsych), other domains, own level, age, diagnosis, gap; **1 visit ahead + history covariates
  (primary)** and 2 visits ahead; standardized = coefficient / SD of the outcome change; train and val in one run.
- **Primary outcome per target:** function = IADL, behavior = NPI-Q severity, cognition = MMSE (PSMS, NPI-Q count shown).
- **Sensitivity (train, primary analysis):** same NPI-Q informant at both visits (proxy for the same caregiver
  reporting function and behavior); + anti-dementia medication, depression diagnosis, psychiatric history.
- **Model:** multi-horizon model (MH_s1–s3) scramble test, % CRPS increase at 1/2/3 visits, > 2 sd flagged.
- **Direction:** forward vs reverse for each pair of domains on the standardized scale (2 visits).

**Rule (written before running):** stats = train p < 0.05/12 (6 links × 2 horizons) and validation same sign with
p < 0.05, at 1 visit (+history) or 2 visits; model = MH scramble > 2 sd at ≥ 2 of 3 horizons; checks = train estimate
keeps its sign and ≥ 50% of its size with same informant and with medication/psychiatric adjustment.
**Robust** = stats + model + checks; **Supported** = (stats or model) + checks; **Weak** = any train p < 0.05 or one
model horizon; **None** otherwise. Results feed the final ABC map figure; the relationship analysis then closes and
work moves to Aim 3.
**Expectations:** cognition → function Robust; cognition → behavior Supported or Robust; function → cognition Weak;
behavior → cognition, function → behavior, behavior → function None.

**Results (run 13 Nov 2026).** Pairs: train lag 1 / lag 2 / same informant = 7,603 / 5,640 / 6,737; val 1,637 / 1,205 /
1,447. Covariates found: anti-dementia medication, depression diagnosis, psychiatric history. Primary outcome,
standardized (train → val; † = p < 0.05/12 in train):

| Link | 1 visit + history | 2 visits | Same informant / + meds (train) | MH model % h1/h2/h3 | Verdict |
|---|---|---|---|---|---|
| **Cognition → function** (IADL) | +0.228† → +0.325*** | +0.273† → +0.398*** | +0.231 / +0.227 | 14.5* / 18.8* / 17.5* | **Robust** |
| **Cognition → behavior** (NPI-Q sev) | +0.092** → +0.104 | +0.118† → +0.141* | +0.100 / +0.078 | 3.8* / 4.1* / 4.7* | **Robust** |
| Function → cognition (MMSE) | +0.211† → +0.084 | +0.202† → +0.125 | +0.200 / +0.187 | 0.6* / 1.0* / 0.5* | Supported (small) |
| Behavior → function (IADL) | +0.065* → +0.048 | +0.062* → +0.009 | +0.065 / +0.076 | 1.0* / 0.7 / 1.0 | Weak |
| Function → behavior (NPI-Q sev) | −0.095* → +0.092 | −0.039 → +0.123 | −0.107 / −0.115 | 0.5 / −0.2 / −0.2 | Weak (sign flips) |
| Behavior → cognition (MMSE) | +0.009 → −0.040 | +0.007 → −0.036 | +0.008 / +0.020 | 1.3 / 1.8 / 1.2 | None |

Secondary outcomes agree: cognition → PSMS +0.188† → +0.234** and +0.245† → +0.313***, model 6.8* / 9.7* / 12.8*;
cognition → NPI-Q count +0.123† → +0.146* (2 visits), model 4.2* / 4.7* / 5.3*.
Direction (2 visits): cognition → function +0.273 → +0.398 vs function → cognition +0.202 → +0.125 (n.s. in val);
cognition → behavior +0.118 → +0.141 vs behavior → cognition +0.007 → −0.036; function ↔ behavior ≈ 0 both ways.

**Against the expectations:** cognition → function Robust (as expected); cognition → behavior Robust (upper end of
expectation); behavior → cognition None (as expected). Three deviations, reported as the rule gives them:
function → cognition is **Supported** (expected Weak) only through the model: a tiny but consistent effect (0.5–1.0%,
> 2 sd at all horizons) while the regression does not replicate in validation; behavior → function and function →
behavior are **Weak** (expected None) because of training-only p < 0.05; function → behavior changes sign between
splits and behavior → function is ~0.06 SD, so neither is interpreted as a link.

**Final ABC map:** cognition is the upstream domain. Cognition → function (strong) and cognition → behavior (small)
are robust; function → cognition is small; behavior influences neither function nor cognition; function and behavior
do not influence each other. Predictive (Granger-style), not causal.

---

## 14. Open items
1. **ABC relationship plan** (Section 13) — Phase 1 scramble analyses (D17–D19) and cross-lagged regression (D20) done; **Phase 1 complete (D17–D23)**; Phase 2 started: domain-separated encoder (D24); W nonzero but carries ≈0 forecast information at one-step horizon (D25, D26); next: free-W vs no-W comparison (pending). **Cognition → behavior symptom-level tests (D27, D28, Section 13.1)**: done; strengthening checks done (D29, D30, 13.2): cognition → behavior directional and robust; apathy predicts dementia conversion; link confirmed at the level and slope scale and for total NPI-Q at 2 visits, affective at 3 visits/onset.
2. paper_context check (latent usage) → adopt or not.
3. Run `plot_subtypes.py` on the workstation and add real figures to the deck.
4. Stronger baselines: GRU and linear model.
5. Precision (PPV) for early subtype identification; baseline predictors of membership (odds ratios).
6. Aim 3 what-if simulation: decide modifiable inputs; roll forward in ~1-year steps; frame as model-based scenarios.
7. Final evaluation on the **test split, once**, after freezing all choices.
8. Paper rewrite (Method, evaluation, related work: latent class trajectory models / lcmm, SuStaIn; limitations).
9. Smaller: IADL "not applicable" masking by sex; STUDYID meaning; RBM panel value; slightly conservative calibration;
   silence pandas warning in ablation summary and the J = 1 std warning; consider `--samples 100` in evaluate.py for
   final numbers.

---

## 15. Code modules and commands

| Module | Role |
|---|---|
| `codebook.py` | Load codebook, match names, classify special codes |
| `outcomes.py` | Build the five outcomes, flag not-done forms |
| `quality.py` | Per-variable quality audit |
| `transforms.py` | Apply every feature-map decision → clean inputs per visit |
| `sequences.py` | Split, standardize, time inputs, pad, save tensors |
| `data.py` | PyTorch dataset/loader |
| `encoder.py` | Category tokens, fusion, Time2Vec, static embeddings |
| `history.py` | Causal transformer, Gaussian posterior |
| `subtypes.py` | Patient-level subtypes, membership, online posterior |
| `dynamics.py` | Coupled ABC latent dynamics (RK4/SDE/none), interaction map |
| `decoders.py` | Domain decoders, anchor, beta-binomial |
| `model.py` | Full model (with `perturb` hook) |
| `loss.py` | Patient-level objective and diagnostics |
| `train.py` | Training loop, schedules, checkpoints |
| `evaluate.py` | Distribution-aware evaluation and baselines |
| `diagnostics.py` | Latent-block usage, history influence (ABC map), `shuffle_inputs` |
| `subtype_analysis.py`, `consensus.py` | Aim 1 analyses |

```powershell
uv run pytest -q                                             # 76 tests
uv run python scripts\preprocess.py                          # raw -> data/processed
uv run python scripts\baselines.py val                       # LOCF / train-mean baselines
uv run python scripts\train.py --name RUN [--set key=value ...]
uv run python scripts\evaluate.py --name RUN [--samples 32]  # CRPS, MAE, coverage vs baselines
uv run python scripts\diagnose.py --name RUN                 # which latent blocks are used
uv run python scripts\seeds.py --name NAME [--set ...]       # 3 seeds, mean/sd
uv run python scripts\abc_map.py --names R1 R2 R3 [--variant main|no_cdr|scores_only]
uv run python scripts\subtypes.py --names R1 R2 R3
uv run python scripts\consensus.py --names J3_s1 J3_s2 J3_s3 --split train|val
uv run python scripts\ablations.py --part k --of 3 | --summarize
uv run python scripts\plot_subtypes.py [--split train|val]   # subtype figures -> outputs/figures/
```
PowerShell: quote overrides with spaces, e.g. `"model.latent_blocks={S: 4, A: 8, B: 8, C: 8}"`.

**Final configuration (`configs/default.yaml`)**
Model: d 128; encoder 3 layers, 4 heads, ff 256, dropout 0.2; Time2Vec k 16; latent_blocks {S: 4, A: 8, B: 8, C: 8};
velocity hidden 128; RK4 8 steps; decoder hidden 64, dropout 0.2; samples_train 8 (samples_test 100 in config, but
evaluate.py default is 32); n_subtypes 3; subtype embedding 16; membership hidden 64; kappa_min 0.01; token_norm true;
category_dropout 0.0; use_masks true; use_time2vec true; drop_categories []; deterministic false; dynamics ode;
decoder_exclude_categories [ABC_HISTORY]; decoder_uses_history false; coupling true; posterior_logvar_init −2.0;
decoder_anchor true; decoder_reads_shared false.
Training: seed 42; batch 32; AdamW lr 3e-4, weight decay 1e-4; grad clip 1.0; max 100 epochs, patience 10; velocity
penalty 1e-3; KL anneal 20 epochs to kl_max 0.01; subtype temperature 5 → 1 over 20 epochs; free_bits 0.0;
coupling_penalty 1e-3.

---

## 16. Decision Log

Chronological record of major decisions. Dates are approximate where marked (~).

**Template for new entries**
```
### D<n> — <short title> (<date>)
- Context: what problem or question led to this
- Options considered: ...
- Decision: what we chose
- Evidence: numbers / test that supported it (runs, seeds, split)
- Consequences: what changed in code, config, results, paper
```

### D1 — Per-user tooling on the workstation (~mid Sep 2026)
- Context: no admin rights; installers failed.
- Decision: Portable Git, VS Code zip in portable mode, uv + Python 3.12, PyTorch cu128 index; GitHub private repo.
- Consequences: environment reproducible with `uv sync`.

### D2 — Data hygiene rules (~late Sep 2026)
- Context: codebook codes/names did not match data; zeros used as filler for not-done forms.
- Decision: decode special codes per variable; not-done forms → missing (outcomes and predictors); year rules; biomarkers
  placed at assay visit and carried forward only; outcomes never imputed.
- Evidence: ~520 partial visits with all-zero forms; year-dependent zero patterns.
- Consequences: Sections 3–5; `docs/preprocessing_decisions.md`.

### D3 — Split by STUDYID, stratified by baseline dementia, 70/15/15 (~late Sep 2026)
- Context: STUDYID groups link different (probably related) people.
- Decision: grouped split, seed 42; scaling fit on training only; sex not stratified (balance verified).

### D4 — Paper draft treated as outline; patient-level subtypes (~early Oct 2026)
- Context: draft subtypes were per-visit clusters of z (likely disease stage); Aim 1 needs categories for new patients.
- Decision: one discrete subtype per patient conditioning the dynamics; membership from visit 1, Bayes updates;
  exact marginalization; N(0, I) prior.

### D5 — Coupled ABC latent blocks (~early Oct 2026)
- Context: project goal is the ABC relationship map.
- Decision: z = S/A/B/C blocks with subtype-specific coupling W and group lasso.

### D6 — Fixes for posterior collapse (~early Oct 2026)
- Context: latent state unused (active units → 0) in base_v1, coupled_v1, coupled_anchor.
- Decision: decoder queries from latent blocks (remove h̃ side channel); ABC history excluded from decoder attention;
  log-variance init −2; anchor (forecast change from last observed); kl_max = 0.01.
- Evidence: kl_max 0.01 kept 25–28 active units and best CRPS; kl 0.1 collapsed.

### D7 — Fair evaluation protocol (~early Oct 2026)
- Context: training-log MAE (predictive mean) made models look worse than LOCF.
- Decision: `evaluate.py` with median MAE, CRPS as main metric, coverage, LOCF and probabilistic LOCF on identical
  positions; online subtype posterior for forecasts.
- Evidence: under fair evaluation models beat both baselines on all outcomes.

### D8 — Own-block decoders with S = 4 (ownS4) (~early Oct 2026)
- Context: B and C blocks unused when decoders read the shared block.
- Decision: decoder_reads_shared false; latent_blocks S4/A8/B8/C8.
- Evidence: 3 seeds, CRPS equal or better than base on all outcomes; all domain blocks used.

### D9 — ABC map via history influence (scramble test) (~6 Oct 2026)
- Context: learned W ≈ 0; shared encoder lets cross-domain info bypass W.
- Decision: measure the map by shuffling each domain's past inputs across patients (Granger-style).
- Evidence: cognition → function 8.8% / 18.2% (3 seeds), robust without CDR; Section 8.

### D10 — J = 3 subtypes (~6–7 Oct 2026)
- Evidence: CRPS equal for J = 2/3/4; J = 3 recovers the same three profiles in every seed; J = 2 merges
  behavior-escalating; J = 4 unstable split. Consensus across seeds adopted (Section 9).

### D11 — Ablation conclusions (8 Oct 2026)
- Decision: keep full model; ODE/subtypes justified by Aims 1/3; paper_context is a candidate pending latent-usage check;
  keep all data categories for now (no significant harm; possible value for long horizons and Aim 3).
- Evidence: Section 11.

### D12 — Subtype visualization approach (9 Oct 2026)
- Decision: observed mean trajectories by years since enrollment with 95% CI, all patients + MCI-at-entry; J = 2/3/4
  comparison colored by overlap with J = 3 (`scripts/plot_subtypes.py`).

### D13 — Presentation framing (9 and 19 Oct 2026)
- Decision: high-level results for the professor; ABC map stated as predictive influence, not causation; baseline
  labeled probabilistic LOCF; caveats slide (one cohort, partly circular subtype contrasts, prediction ≠ cause,
  baselines limited, validation numbers only).

### D14 — Architecture figure updated (20 Oct 2026)
- Decision: redraw the draft's 6-panel figure to match the current model (`architecture_v2`); panels a–c unchanged.

### D15 — Correction: number of evaluation samples (28 Oct 2026)
- Context: explanations stated forecasts average 100 posterior samples.
- Finding: `scripts/evaluate.py` defaults to `--samples 32`; config `samples_test: 100` is not used by it.
- Decision: report "32 samples" unless runs were made with `--samples 100`; consider 100 for final test-set numbers.

### D16 — Plan to make ABC relationships clear (28 Oct 2026)
- Context: professor's team focuses on function–behavior–cognition relationships; current map shows only
  cognition → function robustly.
- Decision: four-phase plan (Section 13): quick checks → domain-separated encoders (W = ABC map) → multi-year
  forecasts → validation (synthetic recovery, seeds, three-method agreement).
- Decision: document everything in this log, with a Decision Log entry after each major decision.

### D17 — Diagnosis-matched, per-subtype ABC map as the primary scramble analysis (28 Oct 2026)
- Context: Phase 1 step 1; original map shuffled across all patients within batches (mixes disease stage) and averaged over subtypes.
- Decision: report the **matched** shuffle (same baseline diagnosis, whole val split, 10 repeats, 3 J3 models) as the
  primary map; random shuffle as a secondary; maps per consensus subtype.
- Evidence: Section 8 (Phase 1 step 1). Cognition → function survives matching in every subtype; stable-subtype
  function/cognition → behavior links found, pending CDR and absolute-change checks.
- Consequences: new `abc_groups.py`, `scripts/abc_map_groups.py`, tests (80 total). Next: `--variant no_cdr` run.

### D18 — No-CDR matched map is the primary ABC map (28 Oct 2026)
- Context: CDR boxes are clinician ratings that mix domains; earlier they created a spurious C → B link.
- Decision: report the **no_cdr, diagnosis-matched** map as primary (with-CDR and random as sensitivity analyses).
  Drop function → cognition (n.s. without CDR). Stable-subtype C/A → behavior links kept as provisional until the
  absolute-change check.
- Evidence: Section 8, Phase 1 step 2.
- Consequences: `abc_groups.group_change` now also returns `intact_crps` and `abs_change`; script options
  `--schemes`, `--absolute`; result files `outputs/abc_maps/<run>_<split>_<variant>[_scheme]_v2.csv`.

### D19 — How the ABC map is reported (28 Oct 2026)
- Context: % changes inflate effects where baseline error is small (stable patients' NPI-Q).
- Decision: report each link both as % CRPS increase and as absolute change, and express cross-domain links relative
  to the outcome's own-history effect (e.g. C → IADL = 1.4 × A → IADL). Stable-subtype C → behavior kept as a
  secondary, small effect (≈ half of behavior's own history).
- Evidence: Section 8, Phase 1 step 3.
- Consequences: Phase 1 scramble analyses complete; next: cross-lagged panel model (independent statistical check).

### D20 — Classical cross-lagged regression as the independent check (28 Oct 2026)
- Context: Phase 1 step 4; the professor's team should see the ABC links with a familiar statistical method.
- Options: random-intercept mixed model (statsmodels, new dependency) vs OLS with patient-clustered standard errors.
- Decision: OLS with patient-clustered (CR1) SEs, no new dependency; mixed model as a possible sensitivity check later.
  Domains represented by one score each (IADL, NPI-Q severity, MMSE); a neuropsych composite for cognition is a
  follow-up (the scramble test showed most C → A information is beyond MMSE).
- Consequences: new `cross_lagged.py`, script, 3 tests (83 total).

### D21 — Resolve regression vs scramble disagreement before Phase 2 (28 Oct 2026)
- Context: both methods agree on cognition → function (strong, replicated) and behavior → others (none); the regression
  additionally shows function → cognition and function → behavior, which the scramble test does not.
- Decision: extend the regression with (a) **within-person vs between-person** split of each predictor (patient mean +
  deviation from it), and (b) **richer domain measures** (cognition = MMSE + neuropsych composite; function = IADL + PSMS
  composite) before starting Phase 2. Links are reported as robust only if both methods agree.
- Evidence: Section 8, Phase 1 step 4.

### D22 — Consolidated ABC links and test of the function → cognition disagreement (28 Oct 2026)
- Context: extended regression (Phase 1 step 5).
- Decision: treat **cognition → function** and **behavior isolated** as established (two methods, four specifications,
  two splits). Treat function/cognition → behavior as not established. Before Phase 2, test whether function → cognition
  survives adding each domain's previous change and time since enrollment (history-adjusted regression).
- Evidence: Section 8, Phase 1 step 5.

### D23 — Phase 1 closed; consolidated ABC map; primary regression specification (28 Oct 2026)
- Decision: ABC map = cognition → function robust; function → cognition and cognition → behavior weak/possible;
  function → behavior and behavior → others none. Primary regression = composite levels + history covariates
  (within-person version reported as sensitivity because the patient mean uses future visits).
- Evidence: Section 8, Phase 1 steps 1–6 (two methods, two splits, three subtypes).
- Consequences: Phase 2 (domain-separated encoders, W as the ABC map) starts with explicit targets: recover a strong
  W(A←C); check whether W(C←A) and W(B←C) are small but nonzero; W(·←B) ≈ 0.

### D24 — Phase 2 step 1: domain-separated encoder design (28 Oct 2026)
- Context: with one shared encoder, each latent block is inferred from all inputs, so cross-domain information bypasses
  the coupling W (learned ≈ 0). Phase 2 makes W the model's own ABC map.
- Decision: new config switch `model.encoder_mode: shared | domain_separated` (default shared = current J3 model).
  In domain_separated mode (`domain_encoder.py`):
  - S block: existing visit encoder over context categories only (demographic, clinical, biomarker, genomic, social,
    caregiver) + static + time, own causal transformer (width d = 128).
  - A, B, C blocks: each from its own ABC-history inputs only ([values; masks] → linear → LayerNorm + Time2Vec → own
    causal transformer, width `domain_d` = 64, `domain_layers` = 2, 4 heads) → own Gaussian posterior.
  - Domain inputs assigned with `domains.py` (`domain_input_variant`, default "main": CDR boxes by content); CDR global
    and literacy are not used (S drives all domains and must not carry domain scores).
  - Subtype membership reads a linear summary of all four streams at visit 1 (a coarse, 3-category shared path).
  - Decoders unchanged (own block, anchor, context tokens without ABC history).
- Known remaining shared paths: subtype (3 categories); clinical diagnosis in S (cognition-related → would make
  W(A←C) conservative).
- Checks: tests prove cognition inputs reach only block C, and that function forecasts change with cognition inputs
  only when W(A←C) ≠ 0. Domain constants moved to `domains.py` (diagnostics re-exports them).
- New script `scripts/w_map.py` prints W norms per run/subtype. Planned runs: P2_sep (coupling_penalty 1e-3),
  then lasso 1e-4 and 0, 3 seeds each; read the map from W and from the scramble test.

### D25 — First domain-separated run (P2_sep, 1 seed): W is now used (28 Oct 2026)
- Run: `train.py --name P2_sep --set model.encoder_mode=domain_separated`; 799,967 parameters; ~9.8 s/epoch;
  best epoch 32 of 43. Streams: A 6 inputs, B 3 (GDS-30, NPI-Q sev/count), C 20; unused: CDR global, literacy.
- Accuracy (val CRPS, P2_sep vs J3 3-seed mean): PSMS 0.497 vs 0.499; IADL 0.877 vs 0.850 (+3%); NPI-Q sev 1.217
  vs 1.244 (−2%); count 0.759 vs 0.771; MMSE 1.126 vs 1.144. Still beats probabilistic LOCF on all five; coverage
  0.93–0.96. Subtype sizes 35/41/25%.
- W norms (mean over subtypes): **A←C 0.238**, B←A 0.207, B←C 0.097, A←B 0.092, C←A 0.083, C←B 0.028.
  Coupling total rose throughout training (0.38 → 2.45) instead of staying ≈ 0 as with the shared encoder.
- Reading: the strongest learned link is cognition → function, as in Phase 1. Function → behavior (0.21) is the
  second largest although Phase 1 found it inconsistent. W norms are in latent units, not forecast effects.
- Decision: confirm with 3 seeds (P2sep_s1–s3), then read the map functionally with the matched scramble test on
  these models (cross-domain effects can now only flow through W or the subtype), and with W per seed.

### D26 — Domain-separated model, 3 seeds: W is nonzero but carries almost no forecast information (28 Oct 2026)
- Accuracy (P2sep_s1–s3, val CRPS mean ± sd vs J3): PSMS 0.502±0.006 vs 0.499; **IADL 0.880±0.007 vs 0.850 (+3.5%,
  consistent)**; NPI-Q sev 1.232±0.005 vs 1.244; count 0.765±0.001 vs 0.771; MMSE 1.129±0.016 vs 1.144.
  Coverage 0.94–0.97.
- W norm (mean over subtypes, mean ± sd over seeds): A←C 0.240±0.069, B←A 0.212±0.064, A←B 0.174±0.015,
  B←C 0.103±0.021, C←A 0.101±0.028, C←B 0.052±0.019. Ranking not stable across seeds (seed 3: B←A > A←B > A←C).
- Matched scramble test on these models (% CRPS increase, all patients): **C → IADL 0.6±0.2% (0.006 points)**,
  C → PSMS 0.4%, C → NPI-Q 0.2%, A → B/C ≈ 0, B → A/C ≈ 0; own-domain effects large (A → IADL 13.6%, B → NPI-Q sev
  23.7%, C → MMSE 26.7%). Compare J3 (shared encoder): C → IADL 8.4% (0.071 points).
- Reading: once cognition can reach function only through W, almost none of it does; the IADL forecast loses about
  the information the shared encoder took directly from cognition (+0.03 CRPS). W norms are not effects: W acts only on
  the change within one interval, through tanh(z), and is held back by the velocity penalty (1e-3) and the lasso (1e-3).
- Decision: test whether a freer W can carry the link: (1) P2sepW0 = coupling_penalty 0, velocity_penalty 1e-4;
  (2) P2sepNoW = coupling off (no cross-domain path at all). 3 seeds each. The IADL gain from NoW → W0 is the
  cross-domain information that flows through W; if W0 recovers J3's IADL accuracy, the W map becomes meaningful.

### D27 — Pre-specified cognition → behavior tests with NPI-Q symptom groups (9 Nov 2026)
- Context: the committee points to strong literature evidence for cognition → behavior; our one-year total NPI-Q tests
  found only a weak link (D23, D26).
- Options considered: multi-year model forecasts (Phase 3, expensive); symptom groups; onset models; longer lags;
  linked slopes; between-person association.
- Decision: run the cheap classical designs first, pre-specified in Section 13.1 (EADC-NPI four groups; levels, change at
  lag 1/2/3 with history adjustment as primary, onset, slopes, between-person); fixed hypotheses (psychosis, apathy,
  hyperactivity linked; affective as comparison); Bonferroni across 4 groups; replication in validation required; all
  results reported. Multi-year model forecasts after this.
- Consequences: new `behavior_groups.py`, script, 5 tests (96 total); `visit_pairs(lag=)`. Raw NPI-Q items read from the
  raw TARCC file (not model inputs).

### D28 — Cognition → behavior: results of the pre-specified tests (9 Nov 2026)
- Evidence: Section 13.1 results (train and val).
- Decision: update the ABC map: **cognition → behavior = confirmed as association and co-progression** (levels, slopes,
  between-person) and **predictive in training, partly replicated** (total NPI-Q at 2 visits; affective at 3 visits and
  onset); small effects; shared with functional severity; not symptom-specific (affective hypothesis failed and is
  reported as such). Recent cognitive decline adds nothing beyond the current level for symptom onset.
- Wording for the committee/paper: "worse cognition is associated with more neuropsychiatric symptoms of every type,
  faster cognitive decline accompanies faster behavioral worsening, and worse cognition predicts new symptoms and
  worsening over 1–3 years (strong in training patients, same direction in held-out patients); effects are small and
  overlap with functional impairment." Not causal.
- Not done (would be post hoc): pooled train+val estimates; per-subtype symptom-group results. Any such analysis is
  labeled exploratory. The test split remains untouched for the final evaluation.

### D29 — Strengthening checks before multi-year model forecasts (9 Nov 2026)
- Context: D28 confirmed cognition → behavior as association/co-progression and partly as prediction; open questions:
  direction, confounding by medications/informants, severity, and held-out power.
- Decision: run the pre-specified direction, sensitivity and onset-aligned analyses (Section 13.2) on train and val.
  Then Phase 3 (multi-year forecasts with the deep model, Section 13): forecast 1, 2, 3 visits ahead from the history
  up to visit t only, compare with baselines per horizon, repeat the scramble test per horizon. Test split stays
  untouched; NACC request to be started in parallel for external replication.
- Consequences: new `behavior_checks.py`, script, 3 tests (99 total).

### D30 — Results of the strengthening checks (9 Nov 2026)
- Evidence: Section 13.2.
- Decision: the ABC map states **cognition → behavior** (directional: reverse ≈ 0 in both splits; robust to available
  medication/psychiatric adjustment and to informant changes; strongest in dementia) with the caveat that **behavior,
  especially apathy, predicts conversion to a dementia diagnosis** without predicting MMSE decline. Psychosis onset is
  preceded by lower cognition; hyperactivity onset coincides with a cognitive drop.
- Limitation recorded: psychotropic medications cannot be adjusted for in TARCC (prescription names essentially
  unrecorded); ask TARCC whether medication class data exist.
- Next: Phase 3 (multi-year model forecasts and scramble test per horizon), plan to be logged before coding.

### D31 — Correction: onset-aligned controls by risk-set sampling (9 Nov 2026)
- Context: the training figure showed control MMSE **rising** after visit 0 (to ~27 at +2) and a V shape in every
  panel. Cause: D29 controls had to be symptom-free at **every observed visit, including future ones**; patients who
  stay well and keep attending are selected as healthy (conditioning on the future; also changing composition across
  the x-axis). This exaggerates case–control differences, especially after onset.
- Decision: controls are sampled from the **risk set** (same baseline diagnosis, observed and symptom-free at every
  visit up to and including the matched visit k, ≥ 1 earlier observed visit; later visits unrestricted, so future cases
  may serve as controls = incidence-density sampling). Figure adds a second row: within-patient MMSE change from
  visit −1 (removes level differences and reduces composition effects); points shown only with n ≥ 20. The
  "never" controls are still printed for comparison only. Rerun done: results in Section 13.2 (replace D30's
  onset-curve statements: only the hyperactivity–cognitive-drop link replicates; pre-onset differences are
  training-only).
- Consequences: `onset_aligned(controls="risk_set" | "never")`, 1 new test (100 total).

### D32 — Phase 3 starts: multi-year forecasts from the trained model (9 Nov 2026)
- Context: cognition → behavior and cognition → function effects grow at 2–3 visits in the regression (13.1);
  Aim 3 (what-if simulation) needs multi-year rollouts; one-step forecasts are dominated by the last score.
- Decision: step 1 = evaluate J3 models at horizons 1–3 without retraining, against horizon-matched baselines, and
  repeat the scramble test per horizon (Section 13.3, hypotheses H1–H3, decision rule for multi-horizon training).
- Note: the public GitHub repo is at "Project log v2.0"; Phase 2 and behavior-analysis files must be pushed.
- Consequences: new `horizons.py`, script, 5 tests (105 total).

### D33 — Phase 3 step 1 results; proposal for multi-horizon training (9 Nov 2026)
- Evidence: Section 13.3. Multi-year forecasting works without retraining (H1, H2 supported): up to 3 years ahead,
  CRPS 28% (PSMS), 38% (IADL), 29% (MMSE), 8% (NPI-Q count) and 5% (NPI-Q severity) below horizon-matched
  probabilistic LOCF. The model-based ABC map does not reproduce the regression's longer-horizon cognition → behavior
  link (H3 not supported); cognition → function holds at all horizons.
- Proposal (not pre-specified by D32's rule, motivated by H3): step 2 = multi-horizon training (loss on visits
  t+1…t+3 from origin t), so the dynamics must carry information across years; selected on validation CRPS at h2–h3,
  never on link size; then repeat the horizon evaluation and scramble. Approved 9 Nov (D34).

### D34 — Multi-horizon training (Phase 3 step 2) (9 Nov 2026)
- Context: discussed whether it is worth it given the cognition → behavior evidence. Agreed assessment: the
  statistical evidence (13.1–13.2) already supports "cognition and behavior are linked; cognition predicts later
  behavioral worsening, not the reverse; small effect, overlapping with function"; its weakness is replication power
  (test split at the end, NACC), not modeling. Multi-horizon training is justified by **Aim 3** (multi-year rollouts)
  and long-horizon accuracy (behavior barely beats LOCF at 3 years); cognition → behavior is a **secondary readout**
  (estimated ~30% chance the model-based link becomes clear). After tomorrow's meeting the focus moves on from C → B.
- Decision: `training.horizons` (default [1] = unchanged) and `training.horizon_weight` (0.5). With [1, 2, 3], each
  batch also forecasts 2 and 3 visits ahead from every origin (ODE over the whole gap, RK4 steps × h); extra term =
  weight × mean NLL of visit t+h mixed over subtypes with the patient's detached responsibilities from the one-step
  objective (the patient-level subtype likelihood itself is unchanged, so no observation is double-counted there).
  Early stopping on validation one-step loss + the same weighted horizon terms ("select").
- Runs: `seeds.py --name MH --set "training.horizons=[1, 2, 3]"` (MH_s1–s3), then `horizons.py --names J3_s1 J3_s2
  J3_s3 MH_s1 MH_s2 MH_s3 [--scramble]`. Adopt MH if CRPS at h2–h3 improves beyond 2 sd of seed noise without
  losing more than 2% at h1; never selected on link size; all results reported.
- Consequences: `loss.compute_loss` returns `resp` in stats; `horizons.horizon_forward/horizon_nll`; `train.py`
  multi-horizon terms and selection; 2 tests (107 total).

### D35 — Multi-horizon model results: two models for two jobs (9 Nov 2026)
- Evidence: Section 13.3 step 2.
- Decision (proposed, for confirmation): keep **J3** as the reference for **one-step** (next-visit) results, because the
  pre-specified rule is narrowly not met (NPI-Q count +2.2% at h1); use **MH** for **multi-year** forecasts, the
  multi-horizon ABC map and Aim 3, where it is clearly better (IADL −12%, MMSE −10% CRPS at 3 years) and better
  calibrated. Report both in the paper; the dual use is stated, not hidden.
- ABC map: the model-based map now independently supports cognition → behavior (small, all horizons, growing),
  consistent with Sections 13.1–13.2; cognition → function strengthened; behavior → cognition none.
- Caveats: one validation split; 5 scramble repeats; best epochs at the first annealed epoch in all seeds (horizon
  terms worsen as subtypes separate; candidate follow-up: longer patience or horizon weight 0.25).

### D36 — One pre-specified table for all six ABC links, then close the relationship analysis (13 Nov 2026)
- Context: question whether the cognition-focused checks should be repeated for the other links. Assessment: the
  general methods already covered all six; three links are null under every method, so repeating the full symptom-level
  battery would add multiple-testing noise. The checks that transfer (same-scale direction, informant and medication
  sensitivity, multi-horizon model map) are applied to all six links under one rule (Section 13.4).
- Decision: run `scripts/all_links.py`; adopt its verdicts for the final ABC map; then move to Aim 3.
  Optional and not planned: IADL item-level analysis (why cognition predicts IADL more than PSMS).
- Consequences: new `all_links.py`, script, 2 tests (109 total).

### D37 — Final ABC map; relationship analysis closed (13 Nov 2026)
- Evidence: Section 13.4 (one pre-specified rule over all six links, two splits, sensitivity checks, multi-horizon
  model).
- Decision: adopt the 13.4 verdicts as the final ABC map: cognition → function Robust; cognition → behavior Robust
  (small); function → cognition Supported (small, model-only replication); behavior → function and function →
  behavior Weak (not interpreted as links); behavior → cognition None. Close the relationship analysis; remaining
  confirmation is the test split (once, at the end) and NACC.
- Next: final ABC network figure (paper), then Aim 3 (what-if simulation with the multi-horizon model, D35).

### D38 — Paper with Aims 1 and 2 only; Aim 3 deferred (23 Nov 2026)
- Context: the professor asked for a strong paper covering Aims 1 and 2 now; Aim 3 (what-if simulation) extends it later.
- Decision: write the paper from current validation results. Draft = Claude Doc "Paper Draft: TARCC ABC Trajectories
  (Aims 1–2)" (https://claude.ai/artifact/EG7zwF1Wu2HBEvumKXtPQd): title/abstract, introduction, related work, data,
  model, evaluation protocol, results (next-visit, multi-year J3/MH, subtypes, six-link ABC map, ablations), discussion,
  limitations, conclusion, figure/table plan. J3 reported for one-step, MH for multi-year (D35).
- Before submission (TODO in the draft): stronger baselines (GRU, linear mixed model, gradient boosting); lcmm subtype
  comparison and PPV; figures 2–4; test split once; venue, author list and TARCC approval.

### D39 — Stronger baselines for the paper (10 Dec 2026)
- Context: reviewers will ask whether simpler models do as well; ablations showed next-visit accuracy comes mostly
  from past scores and masks, which any sequence model sees. Step 0 done first: all November code, README and log
  pushed to GitHub (commits 7d59be6, 221c384); subtype figure made (`subtypes_J3_train.png` main, `_val` supplement).
- Decision: three baselines on exactly the same forecasts as J3/MH (1–3 visits ahead, validation; test untouched):
  (1) gradient boosting (scikit-learn HistGradientBoostingClassifier, one model per outcome × horizon, probability of
  every score value; inputs: origin-visit inputs with missing = NaN, last value/age/slope of every outcome, time, gap,
  static; early stopping on 15% of training patients); (2) linear mixed model per outcome (random intercept + slope
  in years, fixed effects time, age at entry and their interaction; maximum likelihood written in NumPy/SciPy, no
  statsmodels; posterior predictive given observations up to t, discretized); (3) GRU (2 layers, d = 128, same
  inputs, anchor and beta-binomial output as our model, trained on horizons 1–3 with weights 1/0.5/0.5, early
  stopping on validation loss). 3 seeds for GBM and GRU. Mixed model kept regardless of venue.
- Consequences: `strong_baselines.py`, `gru_baseline.py`, `scripts/strong_baselines.py`, 7 tests (116 total);
  outputs in `outputs/baselines/`. Results: D40.

### D40 — Baseline results; pre-specified improvement attempt (paper_context on the multi-horizon model) (10 Dec 2026)
- Evidence (validation, same forecasts for every method, mean over 3 seeds; CRPS J3 / MH / GBM / GRU / LMM / LOCF-prob):
  next visit PSMS 0.498 / 0.503 / 0.504 / 0.519 / 0.732 / 0.639; IADL 0.850 / 0.854 / **0.829** / 0.939 / 1.270 / 1.286;
  NPI-Q sev 1.245 / 1.269 / **1.238** / 1.271 / 1.347 / 1.408; count 0.771 / 0.788 / **0.758** / 0.783 / 0.818 / 0.850;
  MMSE 1.145 / **1.140** / 1.169 / 1.265 / 1.319 / 1.414. Three visits ahead: PSMS 0.790 / 0.762 / **0.696** / 0.759;
  IADL 1.345 / 1.189 / **1.141** / 1.287; NPI-Q sev 1.491 / 1.420 / 1.370 / **1.331**; count 0.932 / 0.897 / 0.862 /
  **0.849**; MMSE 1.493 / **1.338** / 1.491 / 1.467. Coverage 0.89–0.97 for all. Full table:
  `outputs/baselines/comparison_val.csv`.
- Reading: our models tie the strong baselines at the next visit and are clearly best only for MMSE at 2–3 visits
  (≈ 9% below the best baseline); gradient boosting is best for function, the GRU for behavior at 2–3 visits; the
  mixed model is weakest (normal distribution on floor-heavy scores). The paper can no longer claim the most accurate
  forecasts.
- Decision: one improvement attempt identified before these results (D11 ablation: decoders that also read ABC history,
  `model.decoder_exclude_categories=[]`, improved IADL −4.2%, MMSE −1.8% in J3), applied to the multi-horizon model:
  runs MHPC_s1–s3 = MH + paper_context. **Rule, fixed before running:** MHPC replaces MH if (a) IADL CRPS at h = 2 or
  h = 3 improves by more than 2 × the larger seed sd of MH and MHPC, and no outcome at any horizon is worse by more than
  2 × that sd; and (b) the latent state is still used: shuffling each domain block (`diagnose.py`) raises its own
  outcomes' CRPS by ≥ 5% on average over seeds. If MHPC also stays within 2% of J3 at h = 1 on every outcome (D34 rule),
  it replaces J3 too (one model for the paper). If adopted, downstream analyses (horizons, scramble per horizon, six-link
  table model column, subtype consensus, figures) are rerun on MHPC. If not, the paper reports competitive accuracy and
  is framed around subtypes, the ABC map and multi-year cognition (option 1).

### D41 — paper_context not adopted (rule not met); paper framed as competitive accuracy (10 Dec 2026)
- Evidence (MHPC_s1–s3 vs MH_s1–s3, validation CRPS mean (sd)): MHPC is better or equal on every outcome and horizon,
  e.g. IADL h2 1.002 (0.026) vs 1.046 (0.028), h3 1.139 (0.055) vs 1.189 (0.042); PSMS h3 0.690 vs 0.762; NPI-Q sev h3
  1.394 vs 1.420; MMSE h3 1.328 vs 1.338. Rule (a): IADL gain 0.044 at h2 and 0.050 at h3 is below 2 × the larger sd
  (0.056 and 0.110) → **not met**. Rule (b): own-block shuffle increase, mean over seeds: A (PSMS/IADL) ≈ 3%,
  B (NPI-Q) ≈ 2%, C (MMSE) ≈ 0.4%; seed 2 ≈ 0 for every block (MH: A 15–47%, B 11–36%, C 15–19%) → **not met**:
  with direct access to past scores the decoders bypass the latent state, as feared in D11.
- Decision: keep J3 (one step) and MH (multi-year). MHPC reported as an ablation: small, non-significant accuracy gains
  at the cost of an unused latent state (no meaningful dynamics, subtypes or model-based ABC map). Paper framing
  (option 1): accuracy **competitive with strong baselines** (J3 within 3% of the best baseline CRPS on every outcome
  at the next visit; MH best for MMSE at 2–3 visits, 9% below the best baseline at 3 visits; GBM best for function,
  GRU for behavior at 2–3 visits); contributions = one probabilistic model that also gives early subtype assignment,
  multi-year forecasts and the ABC map.

### D42 — Step 2: subtype benchmark (10 Dec 2026)
- Context: Aim 1 needs (a) precision of early identification, (b) what at enrollment predicts membership, and
  (c) a comparison with the standard statistical method for trajectory subgroups.
- Decision (all on J3_s1–s3 consensus subtypes; test split untouched):
  (a) early identification after 1–4 visits (validation patients with ≥ 5 visits): accuracy, recall and precision
  (PPV) per subtype, confusion matrices;
  (b) logistic regressions on enrollment characteristics (age, sex, APOE ε4, diagnosis, baseline PSMS, IADL, NPI-Q
  severity, MMSE; continuous per SD): steady decliner vs stable, behavior-escalating vs stable, behavior-escalating vs
  steady decliner; odds ratios with 95% CI in training patients; "replicated" = p < 0.05 with the same sign in
  validation. Descriptive (the membership network reads visit 1 by design).
  (c) latent class mixed model (as R lcmm::hlme with mixture; written in NumPy): J classes with class-specific
  quadratic trajectories in years since entry for PSMS, IADL, NPI-Q severity and MMSE, random intercept per patient
  and outcome, shared variances, EM with 10 random starts, fitted on training patients; J = 2–4 compared by BIC; J = 3
  compared with our subtypes (ARI, cross-tabulation, progression per class, early identification).
- Expectations: our behavior-escalating PPV lower than recall at 1 visit (small group), rising with visits; LCMM
  classes mainly ordered by severity (stable / decliner / fast decliner), partial agreement with ours (ARI 0.2–0.5).
- Consequences: `subtype_benchmark.py`, `scripts/subtype_benchmark.py`, 4 tests (120 total).

### D43 — Step 2 results: subtype precision, enrollment predictors, latent class mixed model (10 Dec 2026)
- Early identification (val, ≥ 5 visits, n = 212), recall / PPV after 1 → 4 visits: behavior-escalating 23 / 50% →
  80 / 76% (20 → 46 flagged); stable 69 / 52% → 83 / 68%; steady decliner 40 / 43% → 45 / 63% (mostly confused with
  stable). Accuracy 49 → 68%; balanced recall 44 → 69%.
- Enrollment odds ratios (train, 95% CI; val): the only replicated predictor is baseline NPI-Q severity per SD:
  behavior-escalating vs stable 3.80 (3.02–4.80; val 4.01), vs steady decliner 1.88 (1.63–2.16; val 1.77), steady vs
  stable 2.66 (2.12–3.36; val 2.35). Train only: age and IADL (steady vs stable), dementia / MCI at entry. APOE ε4: none.
- Latent class mixed model (PSMS, IADL, NPI-Q sev, MMSE; quadratic; random intercepts): BIC 181,283 / 175,548 /
  172,991 for J = 2 / 3 / 4 (keeps falling). J = 3 classes ordered by speed: stable 67%, moderate 17%, fast 16% (MMSE
  −3.6, PSMS +3.2 per year); NPI-Q rises similarly in both declining classes (+0.6, +0.8/yr). Agreement with our
  subtypes ARI 0.12 train / 0.11 val; LCMM puts 58% of our steady decliners in its stable class and spreads our
  behavior-escalating patients over all classes. LCMM classes are easier to identify early (balanced recall 53 → 84%
  vs ours 44 → 69%; fast-class recall 43 → 79%, PPV 46 → 100%).
- Decision: report all three in the paper (Results, Table "early identification: ours vs LCMM", Discussion):
  severity classes answer "how fast", our subtypes add "in which domain" (a rising-symptom course the LCMM does not
  isolate); limitation: our subtypes are harder to identify early. Step 2 complete.

### D44 — Step 3: synthetic test of the scramble method, pre-specified (10 Dec 2026)
- Context: the model half of the ABC map rests on the scramble test; we need to show it finds links that exist and
  no links that do not, under realistic data (same patients, visit times, missingness, correlated domains).
- Design (`synthetic.py`, `scripts/make_synthetic.py`): semi-synthetic data. Real patients, visit times, masks,
  non-ABC inputs and static covariates are kept; the five outcomes and all ABC-history inputs are regenerated from
  simulated latent severities (function A, behavior B, cognition C), started at each patient's real baseline (so the
  domains are correlated at entry as in TARCC) and evolved over the real gaps:
  dd_D = (0.15 + 0.08 d_D + Σ W[D←D'] d_D') dt + 0.20 dW. Scores are quantile-mapped through the real training
  distribution (real floor effects); history inputs are noisy domain proxies; CDR boxes mix cognition and function
  (0.7/0.3) as in reality. Two datasets: **links** (W[A←C] = 0.35, W[B←C] = 0.12 per SD per year; nothing else) and
  **null** (no cross-domain links).
- Procedure: exactly the real pipeline: multi-horizon model (MH config) with 3 seeds per dataset (SYNL_s1–s3,
  SYNN_s1–s3); diagnosis-matched no-CDR scramble test at 1–3 visits, 5 repeats (`scripts/horizons.py --scramble`).
- Rule, fixed before running (same flag as the real map): a link is detected when the % CRPS increase of its primary
  outcome (IADL, NPI-Q severity, MMSE) exceeds 2 SD across models at ≥ 2 of 3 horizons. **Pass** = in the links data
  C→A and C→B detected and the four absent links not detected, with C→A larger than C→B; in the null data none of
  the six cross-domain links detected. Own-domain effects are reported as a sanity check. A failure is reported as such
  and qualifies the model-based ABC map in the paper.
- Consequences: `synthetic.py`, `scripts/make_synthetic.py`, `scripts/synthetic_check.py`, 2 tests (122 total).

### D45 — Step 3 results: synthetic test NOT PASSED; what it shows (10 Dec 2026)
- Synthetic scores resemble the real ones (at floor: PSMS 70% vs 74%, IADL 58% vs 62%, NPI-Q 49% vs 49%; MMSE mean
  23.2 vs 25.1, somewhat more spread).
- Links data (planted C→A 0.35, C→B 0.12), % CRPS increase h1/h2/h3 (* > 2 SD over 3 models): C→A 7.7* / 11.9* / 9.7
  (recovered); C→B 3.8 / 3.8 / 3.6 (consistent size but not > 2 SD: **missed**); B→C 0.7* / 0.6* / 0.7 (**false
  positive**, < 1%); A→B 1.2* at h1 only; others ≈ 0.
- Null data (no links): C→A 6.3 / 5.0* / 3.0 and C→B 2.3 / 1.9* / 1.7 (each flagged at one horizon only, so "absent"
  by the rule, but clearly non-zero); A→B 1.5 / 1.6* / 1.3* (**false positive**, < 2%).
- Result by the pre-specified rule: 9 of 12 decisions correct → **NOT PASSED**.
- Reading: (1) the scramble test measures predictive information, not directed influence. With correlated domains and
  noisy measurements, another domain's history helps estimate a patient's latent state, so cognition history improves
  function forecasts by 3–6% even when no link exists; this artefact is largest for the most informative domain
  (cognition: many tests). (2) Strong links stand well above it (planted C→A 8–12%; real C→A 15–19% in MH, about
  3× the null level). (3) Weak links are at the edge of detection with 3 models: planted C→B (0.12) gives 3.6–3.8%,
  the same as the real C→B (3.8–4.7%), but only about twice the null artefact (1.7–2.3%). (4) Spurious links are
  small (< 2%).
- Consequence for the paper: the model-based map needs the null reference. Real cognition → function is far above it;
  real cognition → behavior is consistent with a weak real link but cannot be separated from the artefact by the
  model alone, so its support rests on the statistics (regression replication, direction, onset). Before changing
  any verdict: step 3b = run the full six-link rule (regression + model + checks, `scripts/all_links.py`) on both
  synthetic datasets, to see whether the combined procedure that produced the real verdicts gets the truth right.

### D46 — Step 3b: the full six-link rule on the synthetic data, pre-specified (10 Dec 2026)
- Context: D45 showed the model-only scramble test misses a weak link and has a 3–6% shared-severity background. The
  real verdicts came from the combined D36 rule (regression in both splits + model + informant/medication checks).
- Procedure: `scripts/all_links.py` unchanged except an output tag, run on data/synthetic_links (model runs
  SYNL_s1–s3) and data/synthetic_null (SYNN_s1–s3); real informant and medication covariates (non-ABC inputs are real).
- Rule, fixed before running: a verdict is correct when a planted link is rated Robust or Supported and an absent link
  Weak or None. **Pass** = all 12 correct. Also reported: the regression part alone and the model part alone.
- Use: pass → keep the real verdicts and report D45/D46 as calibration of the procedure; regression shows C→B in the
  null data → the paper drops "predicts" for cognition → behavior and claims association, co-progression and the
  one-way direction only; any other failure is reported and the affected verdicts qualified.
- Consequences: `scripts/all_links.py --tag`, `scripts/synthetic_links_check.py`.

### D47 — Step 3b results: regression 12/12, full rule 10/12; revised reading of the ABC map (10 Dec 2026)
- Evidence (`outputs/synthetic_links_check.csv`): the regression criterion (stats rule) is correct in 12 of 12 cases —
  it detects planted C→A and the weak planted C→B and no absent link in either dataset (in particular no C→B in the
  null data). The model test alone: 9 of 12. The full D36 rule: 10 of 12 → **NOT PASSED**; both errors are model-only
  "Supported" verdicts (links data B→C; null data A→B; < 2% effects).
- Decision (revision informed by D45–D46, stated as such in the paper): a link is claimed only when the regression
  criterion holds; the model test is supporting evidence read against the synthetic null background. Under this
  reading the synthetic verdicts are 12/12. Real map: cognition → function Robust (regression + model, 15–19% vs null
  3–6%); cognition → behavior Robust (regression replicated at 2 visits; model 3.8–4.7% = size of the planted weak
  link); **function → cognition (model only, 0.5–1.0%) no longer interpreted as a link**; others Weak/None.
  Cognition → behavior keeps "predicts" (regression validated on the null data).
- Paper updated: methods paragraph on the semi-synthetic calibration, Results paragraph and Table "calibration on
  semi-synthetic data", footnote on function → cognition in the six-link table, ABC figure without the dashed arrow,
  Discussion sentence, contribution 4, limitation (ix). Step 3 complete.
- Note: the all_links console tables did not print when piped through Tee-Object (Windows console encoding of the
  "†"/"→" characters); results were written to CSV before printing. Later scripts set PYTHONIOENCODING=utf-8.

### D48 — Step 4: subgroup accuracy, pre-specified (10 Dec 2026)
- Question: is forecast quality similar across sex, Hispanic ethnicity (a strength of TARCC), race (White / Black /
  other; codebook codes), education at entry (≤ 12, 13–15, ≥ 16 years), age at entry (< 70, 70–79, ≥ 80), APOE ε4
  carrier status and baseline diagnosis? Many groups are compared, so flags are descriptive, not tests.
- Procedure (`subgroups.py`, `scripts/subgroups.py`; validation patients): next visit with J3_s1–s3 and three visits
  ahead with MH_s1–s3; per-forecast CRPS averaged over seeds; per subgroup and outcome: CRPS, reduction vs
  probabilistic LOCF with 95% bootstrap interval over patients (1,000 resamples), 90% coverage; groups with < 20
  patients not reported.
- Flag, fixed before running: a subgroup × outcome cell is flagged when its CRPS reduction is below half the overall
  reduction for that outcome, or its 90% coverage is outside 0.85–0.97. Flags are reported, not acted on.
- Consequences: 2 tests (124 total).

### D49 — Step 4 first results; language and living situation added (10 Dec 2026)
- First run (validation; CRPS reduction vs probabilistic LOCF, 95% CI; coverage): accuracy broadly similar across
  sex, education, age, APOE and race (only White ≥ 20 patients: Black 16, other 19 → not reportable). Main
  difference: **IADL in Hispanic patients** at the next visit 16% [5, 27] vs non-Hispanic 38% [32, 44] (flagged;
  intervals do not overlap); at 3 visits 29% [14, 44] vs 48% [36, 58]. MMSE gains equal (19% vs 19%; 35% vs 37%).
  Coverage below 0.85–0.97 only in dementia at 3 visits (0.84–0.86). Other flags in small groups with wide intervals
  (MCI/other IADL; 13–15 years of education NPI-Q; women and APOE ε4 carriers NPI-Q at 3 visits). 6 of 85 and 9 of 85
  cells flagged.
- Addition (after the first run, at the user's request; descriptive): primary language (English / Spanish) and living
  situation (alone / with others) at entry, from the social one-hot inputs, plus an ethnicity × language table, to see
  whether the Hispanic IADL gap follows language of testing or ethnicity.

---

## 17. Glossary (plain language)
- **CRPS**: average "points off" of a probabilistic forecast, giving credit for putting probability near the truth;
  equals absolute error for a single-number forecast. Lower is better.
- **LOCF / probabilistic LOCF**: "same as last time" / "last score plus the typical change everyone has".
- **Posterior collapse**: the model learns to ignore its latent state and uses shortcuts; forecasts can still look fine.
- **Latent state / blocks**: 28 hidden numbers summarizing a patient at a visit (S shared, A function, B behavior,
  C cognition), each block given meaning by which decoder reads it.
- **Neural ODE**: a learned "speed and direction" rule that moves the latent state forward over the actual time gap.
- **Anchor**: the last observed score; decoders predict the change from it.
- **Scramble test (grouped permutation importance)**: swap one domain's history between patients and measure how much
  forecasts worsen.
- **Granger-style influence**: X's past helps predict Y's future beyond Y's own past; predictive, not causal.
- **ARI**: agreement between two groupings (1 = identical, 0 = chance).
- **Online posterior**: subtype probabilities using only visits seen so far.
- **Pre-specification**: writing down analyses, outcomes and success rules before seeing results, so a positive finding
  cannot be the product of trying many versions.
- **Discrete-time hazard (onset) model**: logistic regression on visit-to-visit transitions among people without the
  symptom yet; odds ratio = how much a predictor raises the odds of the symptom appearing by the next visit.

---

## 18. Lessons learned
- Codebooks can be wrong: codes, descriptions and ranges must be checked against the data.
- "0" was used as filler for not done / not asked / not applicable; check zeros by year and by form.
- Biomarkers measured once must be placed at the assay visit and carried forward only.
- Posterior collapse hides behind good-looking forecasts; check that the latent state is actually used.
- Any path that lets the decoder read history directly (even attention queries) can bypass the latent state.
- Fair evaluation matters: the median for MAE, CRPS for distributions, baselines on identical positions.
- Confirm design choices with several seeds before adopting them.
- A shared encoder makes explicit coupling (W) redundant; to read relationships from the model, information paths must
  be separated by design.
- Check stated defaults against the code (evaluation sample count).
- In `--set` overrides write small numbers with a decimal point (`0.0001`, `1.0e-4`): YAML reads `1e-4` as text,
  which crashed the loss (P2sepW0, 28 Oct).
- Check the device before long runs: MH_s1 (9 Nov) silently trained on the CPU (~370 s/epoch, GPU idle) and slowed the
  workstation; `torch.cuda.is_available()` was True again after re-login. `seeds.py` now prints the device, stops if
  no GPU is visible (`--allow-cpu` to override) and prints one line per epoch; run it with `$env:PYTHONUNBUFFERED="1"`
  and `| Tee-Object outputs\<name>_train.log` so progress survives a dropped Remote Desktop connection. Disconnect,
  do not sign out: signing out ends the run. Multi-horizon training on the GPU: ~49 s/epoch (vs ~9 s one-step).

---

## 19. Version History

| Version | Date | Change |
|---|---|---|
| 1.0 | 28 Oct 2026 | Full log through 28 Oct: ablations, presentations, architecture v2, evaluation details, ABC plan, decision log D1–D16, glossary |
| 1.1 | 28 Oct 2026 | Added versioning rules and this history; from now on the log is updated after every decision |
| 1.2 | 28 Oct 2026 | Phase 1 step 1 results: per-subtype ABC maps, random vs diagnosis-matched shuffles (Section 8); decision D17 |
| 1.3 | 28 Oct 2026 | Phase 1 step 2: no-CDR maps; stable-subtype behavior links survive; function → cognition dropped; absolute-change option (D18) |
| 1.4 | 28 Oct 2026 | Phase 1 step 3: absolute changes; C → IADL = 1.4× own history in every subtype; reporting rule (D19) |
| 1.5 | 28 Oct 2026 | Phase 1 step 4: cross-lagged regression implemented (D20); results pending |
| 1.6 | 28 Oct 2026 | Cross-lagged results: cognition → function confirmed; function → cognition/behavior only in regression; plan D21 |
| 1.7 | 28 Oct 2026 | Extended cross-lagged regression implemented (within/between, composite measures; 85 tests); results pending |
| 1.8 | 28 Oct 2026 | Extended regression results: cognition → function and isolated behavior established; function → cognition disagreement; plan D22 |
| 1.9 | 28 Oct 2026 | History-adjusted regression implemented (86 tests); results pending |
| 2.0 | 28 Oct 2026 | Phase 1 complete: history-adjusted results, consolidated ABC map, primary specification (D23) |
| 2.1 | 28 Oct 2026 | Phase 1 summary slides added to project resources |
| 2.2 | 28 Oct 2026 | Phase 2 step 1: domain-separated encoder implemented behind a switch (D24); first run pending |
| 2.3 | 28 Oct 2026 | First domain-separated run: accuracy ≈ J3, W used, strongest link A←C (D25) |
| 2.4 | 28 Oct 2026 | 3 seeds + scramble on separated model: W nonzero but ≈0 forecast effect; IADL +3.5% worse; plan W0/NoW (D26) |
| 2.5 | 30 Oct 2026 | Weekly report saved to project; YAML number lesson; W0/NoW results pending |
| 2.6 | 9 Nov 2026 | Cognition → behavior symptom-group analyses pre-specified and implemented (Section 13.1, D27); repo now public |
| 2.7 | 9 Nov 2026 | Symptom-group results: cognition → behavior confirmed (levels, slopes, 2-visit total, affective); D28 |
| 2.8 | 9 Nov 2026 | Direction, sensitivity and onset-aligned checks pre-specified and implemented (Section 13.2, D29); Phase 3 next |
| 2.9 | 9 Nov 2026 | Strengthening results: direction supported, robust to informant/available meds, apathy → dementia conversion, onset curves; D30 |
| 2.10 | 9 Nov 2026 | Correction D31: onset-curve controls by risk-set sampling (never-symptom controls biased) |
| 2.11 | 9 Nov 2026 | Risk-set onset curves: pre-onset differences train only; hyperactivity + cognitive drop replicated |
| 3.0 | 9 Nov 2026 | Phase 3 started: multi-year forecast evaluation and scramble per horizon pre-specified and implemented (13.3, D32) |
| 3.1 | 9 Nov 2026 | Phase 3 step 1 results: model beats baselines up to 3 years; model ABC map per horizon (H3 not supported); D33 |
| 3.2 | 9 Nov 2026 | Multi-horizon training implemented behind a switch (D34); C → B judged sufficiently supported statistically |
| 3.3 | 9 Nov 2026 | Meeting deck for 10 Nov added to deliverables (Section 12) |
| 3.4 | 9 Nov 2026 | Lesson: CPU fallback during MH training; seeds.py device check and progress output |
| 3.5 | 9 Nov 2026 | Multi-horizon results: better at 2–3 years; model map now shows cognition → behavior at all horizons; D35 |
| 3.6 | 13 Nov 2026 | All-six-links table pre-specified and implemented (13.4, D36) |
| 3.7 | 13 Nov 2026 | All-six-links results; final ABC map; relationship analysis closed (D37) |
| 3.8 | 23 Nov 2026 | Paper plan: Aims 1–2 paper drafted (all sections filled), Aim 3 deferred (D38) |
| 3.9 | 10 Dec 2026 | Code pushed; subtype figures; stronger baselines implemented (D39), results pending |
| 3.10 | 10 Dec 2026 | Baseline results (GBM/GRU tie or beat our models except multi-year MMSE); pre-specified paper_context attempt (D40) |
| 3.11 | 10 Dec 2026 | MHPC fails the rule (gain within seed noise; latent state bypassed); competitive-accuracy framing (D41) |
| 3.12 | 10 Dec 2026 | Step 2 subtype benchmark implemented (D42); results pending |
| 3.13 | 10 Dec 2026 | Step 2 results: PPV, enrollment ORs (NPI-Q only replicated), LCMM benchmark ARI 0.11 (D43) |
| 3.14 | 10 Dec 2026 | Step 3 synthetic test of the scramble method pre-specified and implemented (D44) |
| 3.15 | 10 Dec 2026 | Synthetic test not passed: strong link recovered, weak link missed, null artefact 3–6% for C→A (D45) |
| 3.16 | 10 Dec 2026 | Step 3b: full six-link rule on synthetic data pre-specified (D46) |
| 3.17 | 10 Dec 2026 | Regression 12/12 on synthetic data; links require regression; function → cognition dropped (D47) |
| 3.18 | 10 Dec 2026 | Step 4 subgroup accuracy pre-specified (D48) |
| 3.19 | 10 Dec 2026 | Subgroup results: Hispanic IADL gap; language and living situation added (D49) |
