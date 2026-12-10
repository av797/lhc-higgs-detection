# Melis Preprocessing — Full Documentation

This document explains, step by step, what `prepare_data_melis_updated.py` does to the
raw Higgs dataset, all the way from the CSV file to the final saved tensors.

It is written in plain language. Where there is maths, the formula is shown and then
explained in words. **Every stage also explains *why* it is done** — what problem it
solves and why it helps the model — not just "the original did it this way".

The overall goal is to reproduce the **exact same preprocessing** that the original
winning solution (`higgsml`, written in Lisp) used, so the dissertation model is trained
on data prepared the same way and results are comparable.

---

## 0. The big picture (one paragraph)

The raw data is a big table of particle-physics measurements. Many columns are on very
different scales, some values are missing (marked `-999`), and five angle columns are
not useful as direct inputs. This script cleans the data, turns the raw measurements
into **35 model-ready numbers per event** (25 cleaned originals + 10 brand-new
"engineered" physics features), and then prepares **70 slightly different training
splits** (35 repetitions × 2 folds). For each of those 70 splits it also computes its
own normalisation statistics (mean and standard deviation). The final output is one
`.pt` file that stores the un-normalised feature tables plus all 70 sets of statistics.

**Why the whole pipeline exists:** a neural network learns best when its inputs are
clean, on similar scales, and already contain the physics that separates signal from
background. Raw collision data is none of those things. Each stage below fixes one
specific problem so the model can focus on learning the decision boundary instead of
wasting capacity on messy inputs.

---

## 1. The raw data (`higgs.csv`)

The file is a single CSV with **818,238 rows** (one row = one particle collision
"event") and these kinds of columns:

| Column(s) | Meaning in simple terms |
|---|---|
| `EventId` | A unique number for the event (not used as a feature). |
| `DER_*` | "DERived" physics quantities (already computed by the experiment). |
| `PRI_*` | "PRImary" raw measurements of each particle (tau, lepton, MET, jets). |
| `Weight` | How much this event counts when scoring (signal and background are weighted). |
| `Label` | `s` = signal (Higgs boson event), `b` = background (other physics). |
| `KaggleSet` | Which partition the row belongs to (see below). |

**Why this matters:** the columns are a mix of already-computed physics (`DER_*`) and
raw detector measurements (`PRI_*`). Knowing which is which tells us what we can safely
transform and what we must combine first. The `Weight` column matters because the
competition is scored by a weighted significance, not plain accuracy, so the model must
respect those weights.

The `KaggleSet` column splits the file into four groups:

| KaggleSet | Rows | Role |
|---|---|---|
| `t` | 250,000 | **Training** set (has labels + weights). |
| `b` | 100,000 | Test set, public part. |
| `v` | 450,000 | Test set, private part. |
| `u` | 18,238 | "Unused" — **thrown away** by this script. |

**Why drop `u`:** those rows have no usable label/weight for our task, so keeping them
would only add noise and could accidentally leak information. Removing them keeps the
training and test sets clean and honest.

**Why keep train and test separate:** the test set must never influence training or the
normalisation statistics, otherwise the evaluation would be optimistic and meaningless.
Separating them now guarantees the test set stays untouched until final scoring.

### Missing values
In this dataset a **missing measurement is written as `-999`**. The script never feeds
`-999` to the model. Instead it:
1. Remembers *where* the `-999`s were (a "missing mask").
2. Replaces `-999` with `0` so the maths doesn't break.

**Why:** `-999` is not a real value — it is a placeholder. If left in, it would look
like an extreme outlier and would badly distort any mean/std or physics calculation. But
we also can't just silently treat it as `0` and forget it, because `0` is a legitimate
value too. So we keep a **mask** (a true/false map of where data was missing). That mask
lets us *exclude* missing entries from statistics and handle them consistently, instead
of letting fake `-999`s poison the numbers.

---

## 2. Stage-by-stage walkthrough

The script is split into numbered blocks. Here is each block in order, with the reason
it exists.

### Stage 1 — File paths
Works out where the project is, points to `higgs/data/higgs.csv`, and creates an output
folder `higgs/results_melis/` if it doesn't exist.

**Why we do this:** the script should run on any machine without editing hard-coded
paths. Building paths relative to the script location makes it portable, and creating
the output folder automatically means the run won't crash if the folder is missing. This
is about reproducibility and robustness, not the science itself.

### Stage 2 — Load the data and define the splits
- Reads the CSV.
- Drops the `u` rows.
- Splits into `train_data` (250,000) and `test_data` (550,000).
- Sets `NUM_REPETITIONS = 35` (controls how many times we re-split the training set
  later).

**Why we do this:** we need the data in two clearly separated piles (train vs test) so
evaluation is honest. The 35 repetitions exist because a single train/validation split
gives a noisy estimate of performance; repeating the split many times and averaging
(the "bagging" idea) gives a much more stable, trustworthy result and reduces
overfitting to one lucky split.

### Stage 3 — Decide which features the model will see
The model will receive **35 numbers per event**:

- **25 "original" features** — real dataset columns that are kept.
- **10 "engineered" features** — brand-new numbers we calculate ourselves.

**Five columns are deliberately NOT used as direct inputs** (the five angles/phi):

```
PRI_tau_phi, PRI_lep_phi, PRI_met_phi,
PRI_jet_leading_phi, PRI_jet_subleading_phi
```

They are still *used* to build engineered features, but not fed to the model directly.

**Why drop the raw angles:** angles are *circular* — 359° and 1° are physically next to
each other but numerically far apart. A neural network sees them as unrelated numbers,
which makes learning unstable and wastes capacity. The useful information in the angles
is instead captured by the engineered angular features (Stage 6a), which are already
"unwrapped" and scaled. So we keep the information but drop the awkward raw form.

**Why fix the column order:** a consistent, documented order means the saved tensors,
the training code, and any debugging all agree on which column is which. It prevents
silent bugs where a feature is read from the wrong position.

### Stage 4 — Missing values and the log transform list
- `replace_missing_values` turns every `-999` into `0` and records a mask for each
  column (train and test).
- Defines the **14 features** that get a "signed log" transform (listed in Stage 8).
- Defines the helper `signed_log_transform`:

```
signed_log(x) = sign(x) * log(1 + |x|)
```

**Why the signed log:** many of these measurements (energies, momenta, masses) have a
"heavy tail" — most values are small but a few are enormous. If fed raw, those few huge
values dominate the loss and the gradients, making training unstable. The signed log
*compresses* large values (so they stop dominating) while keeping the sign (negative
stays negative) and leaving small values roughly unchanged. This gives the model a
smoother, better-behaved input.

**Why record masks here:** so that later, when we compute statistics or transform
values, we can skip the entries that were originally missing rather than treating the
placeholder `0` as a real measurement.

### Stage 5 — Physics helper functions
Small tools used to build the engineered features:

- **`wrap_angle(angle)`** — wraps any angle difference back into `[-π, π)`.
- **`four_vector(pt, eta, phi)`** — converts `(momentum, angle)` into `(energy, px, py, pz)`.
- **`invariant_mass(v1, v2)`** — the mass of a pair of particles.
- **`transverse_mass(pt1, pt2, phi1, phi2)`** — a mass using only momentum and the angle
  between two particles.

**Why each is needed:**
- *`wrap_angle`* fixes the circular-geometry problem: without it, a small real angle
  difference near the ±180° seam would look like a huge difference and corrupt the
  angular features.
- *`four_vector`* is the standard, physically correct way to combine particles. You
  cannot just add momenta directly; you must add the full four-vectors so energy and
  momentum are combined properly.
- *`invariant_mass`* gives a quantity that does not depend on how the detector is
  oriented — a physically meaningful "mass" that is one of the strongest signals of a
  Higgs decay. This is exactly the kind of high-level feature a raw model would struggle
  to learn from scratch.
- *`transverse_mass`* is a robust fallback for when the full mass is unreliable (e.g.
  missing longitudinal information carried by invisible particles); it still captures
  useful separation power.

### Stage 6 — Build the 10 engineered features
This is the heart of the feature engineering. All calculations use the **original,
untransformed** measurements (the log transform happens later, in Stage 8), so the
physics is computed on real values.

**Why engineer features at all:** the raw columns individually do not directly express
"the thing that makes a Higgs event different from background." By combining particles
into masses and angles, we hand the model the actual discriminating physics. This helps
in three ways: (1) the model converges faster because it starts from meaningful inputs,
(2) it reaches higher accuracy because the key signals are already present, and (3) it
reduces the risk of the model learning spurious correlations from raw numbers.

First, three angle differences are computed (each wrapped and made positive):

```
tau_lep = |wrap(tau_phi - lep_phi)|
tau_met = |wrap(tau_phi - met_phi)|
lep_met = |wrap(lep_phi - met_phi)|
```

**Why absolute wrapped differences:** the *size* of the angle between two particles is
what matters physically, not its direction, and wrapping keeps the value in a sane range.

#### 6a. Four angular features (`extra_radian_1..4`)
These summarise how spread apart the angles are, using fixed centring/scaling constants:

| Feature | Formula | Plain meaning |
|---|---|---|
| `extra_radian_1` | `(min(tau_lep, tau_met, lep_met) - 0.79) / 0.55` | smallest of the three angles |
| `extra_radian_2` | `(min(lep_met, tau_met) - 0.95) / 0.74` | smallest angle involving MET |
| `extra_radian_3` | `(min(tau_lep, tau_met) - 1.37) / 0.86` | smallest angle involving the tau |
| `extra_radian_4` | `(lep_met - 1.735) / 1.02` | the lepton–MET angle itself |

**Why these help:** the geometry of the decay (how the visible particles and the missing
energy are angled relative to each other) differs between signal and background. Taking
the *minimum* angles focuses on the tightest, most signal-like configuration, and the
fixed centring/scaling puts them on a comparable, well-behaved scale.

#### 6b. Five mass features (`extra_mass_1..5`)
Four-vectors are built for the tau, lepton, leading jet and subleading jet.

| Feature | Formula | Plain meaning |
|---|---|---|
| `extra_mass_1` | `(log(1 + invMass(tau, leadingJet)) - 4.76) / 0.66` | tau + leading jet mass |
| `extra_mass_2` | `(log(1 + invMass(tau, subleadingJet)) - 4.74) / 0.67` | tau + subleading jet mass |
| `extra_mass_3` | `signedlog( log(1 + transMass(tau, lepton)) - 4.13 ) / 0.345` | tau + lepton transverse mass |
| `extra_mass_4` | `signedlog( log(1 + transMass(tau, leadingJet)) - 4.18 ) / 0.509` | tau + leading jet transverse mass |
| `extra_mass_5` | `signedlog( log(1 + transMass(tau, subleadingJet)) - 4.05 ) / 0.498` | tau + subleading jet transverse mass |

**Why these help:** the Higgs boson decays into specific particle combinations, so the
combined mass of those particles clusters around a characteristic value for signal, while
background is spread out. These five masses are among the most powerful discriminants
available. The `log(1 + …)` and signed-log compress their heavy tails (same reason as
Stage 4), and the fixed centre/scale standardises them.

> Note: `mass_3/4/5` apply **two** logs — first `log(1 + transverseMass)`, then the
> signed-log on the centred value. This matches the original `der-tr-mass` +
> `encode-extra-mass` behaviour. `mass_1/2` only use a single `log(1 + …)`.

#### 6c. One combined-momentum feature (`extra_modulus`)
Adds the four-vectors of tau + lepton + leading jet + subleading jet, then measures the
size of the total momentum:

```
extra_modulus = log(|total momentum|) - 4.81
```

**Why this helps:** the overall momentum scale / boost of the event is itself informative
about the production process and differs between signal and background. It is a compact
summary of "how energetic the whole event is." A missing jet has momentum `0` (its
`-999` became `0`), so it simply contributes nothing — which is the correct behaviour.

### Stage 7 — Mark which engineered features are missing
If any input a feature depends on was missing, that engineered feature is also treated
as missing (and set to `0`). For example, `extra_mass_1` is missing if the tau **or** the
leading jet's `pt/eta/phi` was missing. The dependency rules are:

- `extra_radian_1/2/3`: missing if **any** of tau/lep/MET phi is missing.
- `extra_radian_4`: missing if lep phi or MET phi is missing.
- `extra_mass_1`: missing if any tau or leading-jet `pt/eta/phi` is missing.
- `extra_mass_2`: missing if any tau or subleading-jet `pt/eta/phi` is missing.
- `extra_mass_3`: missing if tau `pt/phi` or lep `pt/phi` is missing (eta not needed).
- `extra_mass_4/5`: missing if tau `pt/phi` or the relevant jet `pt/phi` is missing.
- `extra_modulus`: missing if any tau or lepton `pt/eta/phi` is missing (jets optional).

All missing engineered values are then **set to `0`**.

**Why propagate missingness:** a feature computed from a missing input is meaningless —
it would be a number built on a fake `0`. If we left it in, the model would treat garbage
as signal. By marking it missing and setting it to `0` (plus keeping the mask), we ensure
the model and the statistics never rely on a value that has no real physical basis. This
keeps the data honest and consistent.

> In practice the tau/lepton/MET angles are never missing in this dataset, so the angular
> masks rarely trigger — but the logic is kept so the behaviour is correct for any input.

### Stage 8 — Signed-log transform on the 14 original features
Now (and only now, after the physics maths is done) the 14 heavy-tailed original features
get the signed-log transform:

```
PRI_jet_leading_pt, PRI_jet_subleading_pt, PRI_tau_pt, PRI_lep_pt,
DER_pt_h, PRI_met, PRI_met_sumet, DER_pt_tot, DER_sum_pt,
DER_mass_jet_jet, DER_mass_vis, DER_mass_MMC,
DER_mass_transverse_met_lep, PRI_jet_all_pt
```

Only **non-missing** values are transformed; missing ones stay `0`.

**Why *after* the engineering:** the engineered features need the *real* physical values
(e.g. the true tau momentum) to compute correct masses and angles. If we log-compressed
the originals first, the physics maths would be wrong. So we do the physics on raw
values, then compress the 14 heavy-tailed columns for the model.

**Why only non-missing:** transforming a placeholder `0` is harmless but pointless, and
skipping keeps the missing entries cleanly at `0` and consistent with the masks.

### Stage 9 — Class weights (global)
The two classes (signal `s` and background `b`) are given weights so each class
contributes the same *total* weight. Computed **once from the full training set**
(250,000 rows):

```
class_weight[class] = 1 / (sum of event weights in that class)
normalisation_weight = event_weight * class_weight[label]
```

**Why balance the classes:** signal events are rare and background events are common. If
left unbalanced, the model (and the statistics) would be dominated by background and
would learn to just predict "background" most of the time. Giving each class equal total
weight forces the model to pay attention to the rare signal, which is exactly what the
weighted significance metric rewards.

**Why from the full training set (not per fold):** class weights are a global property of
the problem (how rare signal is overall). Estimating them from the full training set is
more stable than from a half-fold, and it matches the original. Only the *mean/std*
statistics are computed per fold (Stage 11).

> The original multiplies by an extra overall factor `n/2`, but that factor cancels out
> when computing means and variances, so the relative signal/background weighting is
> identical.

### Stage 10 — Build the base (un-normalised) feature tables
Two big tables are built (PyTorch tensors):

- `X_train_base` — shape `[250000, 35]`
- `X_test_base` — shape `[550000, 35]`

They contain the 25 (log-transformed) originals + 10 engineered features, missing entries
already `0`. **They are NOT yet standardised.** Two boolean "missing" tables (aligned to
the 25 original columns) are also stored.

**Why keep them un-normalised and store once:** standardisation is *fold-specific*
(Stage 11), so we cannot standardise once globally. Rather than storing 70 full copies of
the data (which would be ~8 GB), we store the base tables once and keep the 70 small sets
of statistics separately. This is memory-efficient and mirrors how the original "encoder"
works (it stores statistics and encodes on the fly).

**Why store the masks:** standardisation must skip originally-missing entries; without the
masks we couldn't tell a real `0` from a placeholder `0` later.

### Stage 11 — Per-fold normalisation statistics (the key part)
The training set is split **35 times**; each split makes **2 folds**, giving **70
networks**. For every fold:

- `train_indices` — the half used to train that network (125,000 rows).
- `val_indices` — the other half, used to validate (125,000 rows).
- The two halves never overlap.

For each fold, the script computes the **weighted mean and standard deviation of each of
the 25 original features**, using **only that fold's training half** (missing excluded,
weighted by `normalisation_weight`). These per-fold `means` and `stds` are stored.

**Why per fold (and not global):** each network is trained on a *different* half of the
data. If we used one global mean/std computed from all 250,000 rows, then the validation
half would have influenced the normalisation of the training half — a subtle form of
information leakage that makes validation results look better than reality. Computing
statistics from only the training half of each fold keeps validation truly unseen,
matching the original's fresh-encoder-per-network design and the bagging philosophy.

**Why standardise at all:** features on wildly different scales (some in the thousands,
some tiny) make the loss surface hard to optimise. Standardising to mean 0 / std 1 puts
every original feature on a comparable scale so the network trains stably and quickly.

The 10 engineered features are **not** re-standardised — they already use fixed
constants, so they are identical across folds.

### Stage 12 — Labels and weights as tensors
Converts labels (`0` = background, `1` = signal) and event weights for train and test
into PyTorch tensors.

**Why:** the training loop needs labels to compute the loss, and the weights to compute
the weighted significance (AMS) metric that the competition is scored on. Converting to
tensors once here means training doesn't redo this work.

### Stage 13 — Save everything
Saves one file: `higgs/results_melis/processed_data_melis.pt` (≈ 265 MB).

**Why a single saved file:** it cleanly separates the (slow) preprocessing from the
(many) training runs. You preprocess once, then train 70 networks quickly from the saved
file, and the exact same processed data is reused every time — fully reproducible.

### Stage 14 — Print a summary
Prints tensor shapes, number of folds, class weights, etc.

**Why:** a quick sanity check. If a shape is wrong or the fold count is off, you catch it
immediately instead of discovering it hours later during training.

---

## 3. Final output: what is inside `processed_data_melis.pt`

| Key | Type / shape | What it is |
|---|---|---|
| `X_train_base` | `[250000, 35]` float | Un-normalised training features. |
| `X_test_base` | `[550000, 35]` float | Un-normalised test features. |
| `y_train` | `[250000]` float | Training labels (0/1). |
| `w_train` | `[250000]` float | Training event weights. |
| `y_test` | `[550000]` float | Test labels (0/1). |
| `w_test` | `[550000]` float | Test event weights. |
| `folds` | list of **70** dicts | Per-network split + stats (see below). |
| `num_repetitions` | int | `35`. |
| `feature_columns` | list of 35 names | Final column order. |
| `original_features` | list of 25 names | The 25 original columns. |
| `engineered_features` | list of 10 names | The 10 engineered columns. |
| `removed_features` | list of 5 names | The dropped phi columns. |
| `log_features` | list of 14 names | The signed-log columns. |
| `train_missing_original` | `[250000, 25]` bool | Missing mask for train originals. |
| `test_missing_original` | `[550000, 25]` bool | Missing mask for test originals. |
| `class_weights` | dict `{0: …, 1: …}` | Global class weights. |

Each entry in `folds` is:

| Key | Meaning |
|---|---|
| `repetition` | which of the 35 repetitions (0–34). |
| `fold` | which of the 2 folds (0 or 1). |
| `train_indices` | 125,000 row indices into the training table. |
| `val_indices` | the other 125,000 row indices. |
| `means` | `[25]` per-fold weighted means (original features). |
| `stds` | `[25]` per-fold weighted stds (original features). |

**Why this layout:** storing the base tables once plus small per-fold statistics keeps the
file small and makes it trivial to reconstruct any of the 70 training/validation/test
splits exactly, with no leakage between folds.

---

## 4. How the data is meant to be used at training time

For each of the 70 folds, standardise the 25 original columns with that fold's
`means`/`stds`, leaving the 10 engineered columns untouched. Missing entries stay `0`:

```python
Xtr = data["X_train_base"][fold["train_indices"]].clone()
Xva = data["X_train_base"][fold["val_indices"]].clone()
Xte = data["X_test_base"].clone()

for j in range(25):                       # only the 25 original features
    m, s = fold["means"][j], fold["stds"][j]
    for X, mask in (
        (Xtr, data["train_missing_original"][fold["train_indices"], j]),
        (Xva, data["train_missing_original"][fold["val_indices"], j]),
        (Xte, data["test_missing_original"][:, j]),
    ):
        valid = ~mask
        X[valid, j] = (X[valid, j] - m) / s
# columns 25..34 (engineered) are already at their fixed scale — do not touch
```

**Why apply the *training-half* stats to the validation and test sets too:** the model is
trained on standardised training data, so the validation/test data must be put on the
*exact same scale* using the same numbers — otherwise the inputs the model sees at test
time would be shifted and predictions would be wrong. Using that fold's stats (not
recomputing from val/test) is what keeps evaluation honest.

> Note: `train.py` now implements exactly this loop. Its `normalise_fold(...)`
> function loads `processed_data_melis.pt`, applies each fold's `means`/`stds` to the 25
> original columns (train/val/test), trains one network per fold, and averages the 70
> folds' test predictions into a final ensemble.

---

## 5. Pipeline at a glance

```
higgs.csv (818,238 rows)
   │  drop KaggleSet == 'u'            (remove unusable rows)
   ├── train (t) 250,000 ─────────────┐
   └── test  (b+v) 550,000            │   (keep test untouched)
                                      │
   -999 → 0  (+ remember masks)       │   (stop fake outliers)
   5 phi columns: used, not fed in    │   (avoid circular-angle problems)
   build 10 engineered features       │   (give the model real physics)
   mark missing engineered → 0        │   (no garbage values)
   signed-log on 14 originals         │   (tame heavy tails)
   global class weights               │   (balance rare signal)
   base tables (un-normalised)        │   (store once, save memory)
                                      │
   35 repetitions × 2 folds = 70      │   (bagging: stable estimate)
   per fold: weighted mean/std        │   (no leakage; per-network scale)
   from that fold's 125k train rows   │
                                      │
   save processed_data_melis.pt  ◄────┘   (preprocess once, train many)
```

---

## 6. Key constants reference

| Constant | Value | Where used |
|---|---|---|
| Train rows | 250,000 | `KaggleSet == 't'` |
| Test rows | 550,000 | `KaggleSet in {b, v}` |
| Repetitions | 35 | `NUM_REPETITIONS` |
| Networks (folds) | 70 | 35 × 2 |
| Rows per fold half | 125,000 | `train_indices` / `val_indices` |
| Original features | 25 | fed + standardised per fold |
| Engineered features | 10 | fixed scale |
| Total features | 35 | model input size |
| Log-transformed originals | 14 | Stage 8 |
| Radian constants | 0.79/0.55, 0.95/0.74, 1.37/0.86, 1.735/1.02 | Stage 6a |
| Mass centres/scales | 4.76/0.66, 4.74/0.67, 4.13/0.345, 4.18/0.509, 4.05/0.498 | Stage 6b |
| Modulus offset | 4.81 | Stage 6c |

---

## 7. Fidelity notes (how this matches the original `higgsml`)

These are the points where matching the original matters for a fair, comparable result —
and each is also *why* the original chose that approach:

- **Missing values:** `-999` excluded from stats, left as `0`. ✅ (Stops fake outliers
  from distorting the statistics.)
- **Signed-log:** same 14 features, same `sign(x)·log(1+|x|)` ✅ (Tames heavy tails so
  a few huge values don't dominate training.)
- **Engineered features:** all 10 formulas and constants match the Lisp encoder,
  including the double-log on `extra_mass_3/4/5`. ✅ (Puts the key discriminating physics
  directly in front of the model.)
- **Per-fold normalisation:** statistics recomputed from each fold's in-bag subset only. ✅
  (Prevents validation data from leaking into the training normalisation.)
- **Class weights:** global, from the full training set; relative signal/background
  weighting identical. ✅ (Stops the rare signal from being drowned out.)
- **Feature order:** originals first, then masses, modulus, then radians. ✅ (Keeps every
  stage of the pipeline consistent and debuggable.)