# certified-trigger-tax

Code for the letter **"How Many Collisions Certify a Trigger? The Price of a Guaranteed 10⁻⁵ False-Alarm Rate"**
(S. Sarkar, S. Biswas, K. Mandal, D. Ghosh, D. Sobya; submitted to *IEEE Signal Processing Letters*).

One notebook, `certified_trigger.ipynb` (marimo source: `certified_trigger.py`), reproduces every number, table and
figure in the letter and its supplementary material.

---

## 1. The problem in one paragraph

An anomaly-detection trigger at the Large Hadron Collider keeps an event when its anomaly score exceeds a threshold.
The threshold is chosen so that about one background event in 10⁵ passes (false-alarm rate α = 10⁻⁵). In practice it
is read off the empirical quantile of a finite background sample of size *n*. Only about *nα* events lie above it,
so the realized rate is random. **The usual quantile threshold exceeds the target rate in about half of all
calibrations.**

An *order-statistic* (certified) threshold fixes this. It guarantees the rate with probability 1 − δ for any detector
and any background distribution. The guarantee is not free, though: the certified threshold is stricter, so it keeps
less signal. **This repository measures and predicts that loss, which we call the certification tax.**

## 2. Key quantities

| Symbol | Meaning |
|---|---|
| *n* | number of background events in the calibration sample |
| α | target false-alarm rate (e.g. 10⁻⁵) |
| δ | allowed probability that the true rate exceeds α (we use 0.05) |
| *k*₀ = ⌊*nα*⌋ | nominal rank: the usual empirical-quantile threshold |
| *k*\* | certified rank: the largest *k* with P(Beta(*k*+1, *n*−*k*) ≤ α) ≥ 1 − δ |
| *t_k* | threshold at rank *k* (the (*k*+1)-th largest calibration score) |
| *R*(*u*) | ROC curve: signal efficiency at false-alarm rate *u* |
| ρ | **relative certification tax**: the fraction of signal efficiency lost by using *k*\* instead of *k*₀ |
| γ | ROC elasticity, the log-log slope d ln *R* / d ln *u* near α |

## 3. Main theoretical results

1. **Coupling lemma.** The false-alarm rate of the certified threshold equals that of the nominal threshold
   multiplied by an independent random factor *V* ~ Beta(*k*\*+1, *k*₀−*k*\*). The factor depends only on *n*, α
   and δ, not on the detector or the data.
2. **Theorem 1 (exact price, every *n*).** If the ROC elasticity lies in [γ₁, γ₂], then
   1 − E[*V*^γ₁] ≤ ρ ≤ 1 − E[*V*^γ₂], with equality for power-law ROC tails.
   **For every detector with a concave ROC curve, ρ ≤ (*k*₀ − *k*\*)/(*k*₀ + 1).**
   The bound needs nothing about the detector beyond concavity.
3. **Large samples.** ρ ≈ γ · z₁₋δ / √(*nα*): the tax falls only as the square root of the number of background
   events above threshold.
4. **Theorem 2 (optimality).** No symmetric, unit-invariant, distribution-free calibration rule can pay less. The
   tax is a property of the problem, not of the method.
5. **Prediction from one number.** ρ̂ = 1 − E[*V*^γ], with γ fitted on calibration data. It needs no signal
   efficiency at the certified threshold.
6. **How many collisions.** At α = 10⁻⁵ and δ = 0.05, keeping the tax below 5% needs
   **1.08 × 10⁸ background events** in the concave worst case and **2.8 × 10⁷** for γ = 0.5. The ADC2021
   calibration half has 5.9 × 10⁶, so with that sample the concave bound is 13/59 = **22%**.

## 4. Datasets and detectors

| Domain | Data | Detectors |
|---|---|---|
| Collider trigger | **CMS ADC2021** Level-1 dataset (Zenodo): 13.45 M background events, 19 objects × (pT, η, φ); signals A→4ℓ, LQ, h⁰, h±. 1.5 M train, 0.2 M validate, 11.75 M calibration pool | DNN autoencoder; VAE scored by encoder (Σμ², as in CMS AXOL1TL); LIF spiking AE; **integer spiking AE** (int8 weights, int16 inputs, exact integer score); integer spiking AE on symmetry-canonical inputs. 5 seeds each = 25 models |
| Dijet anomaly search | **LHC Olympics 2020 R&D** (Zenodo 4536377): 1 M QCD dijets; W′→XY (2-prong) and Z′→XY (3-prong) signals; 10 jet features | dense AE, 16-component Gaussian mixture (5 seeds each), heavier-jet mass (untrained) |
| Radar | simulated **CA- and OS-CFAR** in heterogeneous K-distributed clutter (texture ν = 0.5, 2, ∞, independent per cell); Swerling-I targets at 10 and 15 dB; 1.2 × 10⁷ clutter windows | CA ratio, OS ratio (12th of 16 reference cells) |

## 5. Experimental protocol

* Each **calibration draw** splits the background pool at random into a calibration half (*n*) and a test half
  (*m* = *n*), and each signal into halves A and B.
* **Coverage:** count the test-half background events above each threshold and compare with the exact
  Beta-Binomial law.
* **γ** is fitted on the calibration background and signal half A, over twelve log-spaced ranks from the 5%
  quantile of U_{k\*} to the 95% quantile of U_{k₀}.
* **Measured tax:** 1 − R_B(t_{k\*}) / R_B(t_{k₀}) on signal half B. No test background and no efficiency at the
  certified threshold enters the prediction.
* Draws: 100 per ADC2021 model, 200 per LHCO model, 150 per radar detector and clutter shape. δ = 0.05.

## 6. Results

### 6.1 Coverage: the certified threshold holds its rate, the usual one does not

Each row gives the fraction of draws in which the test-half count exceeds *mα*. Ranges are over detectors.

| Data | α | *k*₀ | *k*\* | nominal | certified | exact theory |
|---|---|---|---|---|---|---|
| ADC2021 | 10⁻⁴ | 587 | 547 | 0.48–0.51 | 0.082–0.108 | 0.118 |
| ADC2021 | 10⁻⁵ | 58 | 45 | 0.48–0.50 | 0.086–0.112 | 0.101 |
| ADC2021 | 10⁻⁶ | 5 | 1 | 0.49–0.52 | 0.064–0.082 | 0.062 |
| LHCO | 10⁻³ | 350 | 319 | 0.48–0.53 | 0.106–0.115 | 0.115 |
| LHCO | 10⁻⁴ | 35 | 25 | 0.49–0.53 | 0.102–0.114 | 0.100 |
| LHCO | 3×10⁻⁵ | 10 | 4 | 0.50–0.53 | 0.058–0.065 | 0.059 |
| Radar | 10⁻⁴ | 600 | 559 | 0.47–0.56 | 0.100–0.140 | 0.114 |
| Radar | 10⁻⁵ | 60 | 47 | 0.49–0.55 | 0.087–0.120 | 0.105 |
| Radar | 10⁻⁶ | 6 | 1 | 0.43–0.51 | 0.020–0.073 | 0.035 |

**What it means:** the nominal threshold overshoots in half of all calibrations, at every rate and on every dataset.
The certified threshold overshoots exactly as often as the Beta-Binomial law predicts. The "theory" column is above
δ = 0.05 only because the finite test half adds its own binomial noise; with *m* = *n* it tends to about 0.12.
Across **67 detector-rate tests** (exact binomial, Bonferroni level 0.00075), the smallest p-value is 0.012:
**no test rejects the theory.**

### 6.2 The tax is predicted by one number, γ

| Data | α | *n*α | cells | measured ρ (%) | concave bound (%) | median measured/predicted | error of γ-only (%) | error of first-order (%) |
|---|---|---|---|---|---|---|---|---|
| ADC2021 | 10⁻⁴ | 588 | 20 | 1–8 | 6.8 | 1.02 | 2.4 | 3.1 |
| ADC2021 | 10⁻⁵ | 59 | 20 | 11–32 | 22.0 | 1.02 | 3.3 | 7.8 |
| ADC2021 | 10⁻⁶ | 6 | 20 | 56–97 | 66.7 | 1.15 | 19.3 | 30.0 |
| LHCO | 10⁻³ | 350 | 6 | 7–8 | 8.8 | 0.99 | 6.0 | 6.0 |
| LHCO | 10⁻⁴ | 35 | 6 | 19–36 | 27.8 | 1.05 | 8.1 | 10.4 |
| LHCO | 3×10⁻⁵ | 10 | 6 | 34–94 | 54.5 | 1.13 | 15.3 | 29.3 |
| Radar | 10⁻⁴ | 600 | 12 | 0–6 | 6.8 | 1.01 | 2.1 | 5.8 |
| Radar | 10⁻⁵ | 60 | 12 | 2–24 | 21.3 | 1.03 | 4.6 | 9.5 |
| Radar | 10⁻⁶ | 6 | 12 | 6–52 | 71.4 | 1.09 | 13.1 | 65.1 |

(Selected rates; all **184 model-signal-rate cells** are in Fig. 2 of the letter. Errors are mean absolute log errors.)

**What it means:**
* Over all 184 cells, the median ratio of measured to predicted tax is **1.03**, and the mean error of the γ-only
  prediction is **7.0%**. For the 114 cells with *nα* ≥ 30 the error is **3.9%**.
* The large-sample formula γz/√(*nα*) has a mean error of 16%. Use the exact form at small samples.
* The prediction is weakest at the smallest samples (*nα* ≈ 6, 13–19% error), where one slope has to describe the
  ROC curve over a factor of ten in false-alarm rate.
* Of the 162 cells with γ ≤ 1, all but six stay below the concave bound. Five of the six are at α = 10⁻⁶ on
  ADC2021, where the ROC curve is not concave below the fitting window. Of the 22 cells with γ > 1, 20 exceed the
  bound, as the theory predicts for convex tails.
* The agreement spans ten detector types, three domains and γ from 0.05 to 1.6. **The shape of the ROC curve near α
  sets the price, not the detector or the domain.**
* Gaussian location check (Supplementary S3): for *nα* ≥ 50 the γ-only prediction is within **4%** of the exact
  tax; the large-sample form is off by up to **19%**.

### 6.3 ADC2021 detectors at a certified 10⁻⁵ rate

Certified efficiency (mean ± s.d. over 5 seeds; A→4ℓ in %, other signals in 10⁻³ %), fitted γ and measured tax ρ
on A→4ℓ, and cost per event.

| Detector | A→4ℓ | LQ | h⁰ | h± | γ | ρ (%) | Mult. | Spike adds |
|---|---|---|---|---|---|---|---|---|
| DNN AE | 2.39±0.34 | 31.7±5.1 | 47.2±6.1 | 33.3±4.4 | 0.52 | 13 | 4,768 | 0 |
| VAE (Σμ²) | 3.11±0.26 | 39.5±3.6 | 37.5±4.3 | 33.5±1.7 | 0.75 | 17 | 2,464 | 0 |
| LIF spiking AE | 0.30±0.08 | 6.6±0.3 | 31.9±0.6 | 23.0±1.9 | 1.61 | 32 | 931 | 884 |
| Integer spiking AE | 2.11±0.06 | 25.3±1.4 | 47.6±0.3 | 35.1±0.7 | 0.46 | 11 | 1,824 | 2,607 |
| Integer spiking AE, sym. | 1.68±0.02 | 20.3±1.0 | 48.4±0.7 | 31.8±0.7 | 0.51 | 12 | 1,952 | 2,481 |

**What it means:**
* The encoder-scored VAE is best on A→4ℓ and LQ.
* The integer spiking AE has a score computed in exact integer arithmetic, the form an FPGA would run. It matches
  the dense AE on the h signals and reaches 88% and 80% of it on A→4ℓ and LQ, with 38% of its multiplications.
  Its seed-to-seed spread on A→4ℓ is **5.5× smaller**, which may come from quantization rather than spiking. It
  also has the smallest γ, and so the smallest tax.
* The LIF spiking AE sees only transverse momenta. It has γ > 1 on every signal and pays 26–32%.
* On h±, the tax is larger than the gaps between the four stronger detectors. Five of their six pairwise rankings
  flip in 16–40% of calibration draws. **Compare detectors at their certified thresholds and over many draws.**

### 6.4 Radar: the classical threshold is far off in heterogeneous clutter

The textbook CA-CFAR threshold, derived for exponential clutter, runs **100 to 880 times above its design rate** at
10⁻⁵ in heterogeneous K clutter. A certified rank on recorded clutter holds the rate for any texture law, and
Theorem 1 prices it in advance. These CFAR statistics have γ ≤ 1.1 and lose 2–24% of detections at 10⁻⁵ with
6 × 10⁶ cells.

### 6.5 Practical consequences

* **Calibration budget.** The 10⁷–10⁸ events of a 5% tax at 10⁻⁵ are under three seconds of LHC bunch crossings,
  but days of a zero-bias stream prescaled to ~100 Hz. Halving α doubles the sample needed. The certificate needs
  only the top *k*₀+1 scores, so it can be computed online over a rolling luminosity window.
* **Several triggers.** If *K* triggers must hold their rates jointly, δ becomes δ/*K*; for *K* = 10 the tax
  grows by 57%. If they also share one rate budget, it grows by a further √*K*.
* **Recipe.** (1) compute *k*\*; (2) fit γ on calibration data with a simulated signal; (3) read the expected tax
  from 1 − E[*V*^γ], or bound it by (*k*₀ − *k*\*)/(*k*₀ + 1) for a concave ROC curve. If the tax is too high,
  record more background before fixing the threshold.

## 7. Running the notebook

* Open `certified_trigger.ipynb` in [molab](https://molab.marimo.io) (or run `marimo run certified_trigger.py`)
  and press **Run all**. There are no buttons or settings.
* Data download automatically from Zenodo (ADC2021 and LHC Olympics) with md5 checks. The radar data are simulated.
* **Resources:** about 8 GB RAM and under 4 GB VRAM; roughly 2 to 3 hours on one GPU for the full run (estimate). Every
  finished unit (model × seed, sweep, dataset) is saved, so an interrupted run resumes where it stopped.
* **Quick test on a CPU:** `SMOKE=1 python certified_trigger.py` runs the whole pipeline on small data in a few
  minutes.
* **Optional bucket mirroring:** set `HF_TOKEN` in section 3a to your own Hugging Face token to mirror outputs to a
  bucket. **Never commit a token.** Left empty, the run is purely local.

### Notebook map

| Section | What it does | Paper |
|---|---|---|
| 1–3b | setup, hardware report, configuration, resume, memory plan | – |
| 4–8 | ADC2021 download, loading, fixed split, features, normalization | Sec. IV |
| 9–11 | five detectors, training (5 seeds), scoring, exact integer inference, operation counts | Table I |
| 12–18 | certification library, full-pool certified efficiencies, split study, results bundle | Table I |
| 19 | shared sweep code: *k*\*, draws, γ fit on calibration data | Sec. V |
| 20 | ADC2021 sweep, α = 10⁻⁴ … 10⁻⁶ | Table II, Fig. 2 |
| 21–22 | LHC Olympics download, features, AE / GMM / jet mass, sweep | Table II, Fig. 2 |
| 23 | radar clutter generation, CFAR sweep, classical threshold | Table II, Sec. VI |
| 24 | Gaussian location check | Supplementary S3 |
| 25 | γ-only evaluation, coverage tests, Tables I–II (LaTeX), Figs. 1–2 | all |

Outputs land in `trigger_work/` (scores, checkpoints, `progress.log`) and `trigger_work/paper/` (`tables.tex`,
`fig_n.pdf`, `fig_law.pdf`, `gamma_eval.json`, `paper_numbers.json`).

## 8. Citation

```bibtex
@article{sarkar2026collisions,
  title   = {How Many Collisions Certify a Trigger? The Price of a Guaranteed $10^{-5}$ False-Alarm Rate},
  author  = {Sarkar, Satabarto and Biswas, Subhranil and Mandal, Kaustav and Ghosh, Debojyoti and Sobya, D.},
  journal = {IEEE Signal Processing Letters},
  note    = {submitted},
  year    = {2026}
}
```

Data: CMS ADC2021 (Govorkova et al., *Scientific Data* 2022) and the LHC Olympics 2020 R&D dataset
(Kasieczka et al., Zenodo 4536377).
