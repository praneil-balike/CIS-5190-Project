# CIS 5190 final optimization sprint — 8 December 2026

## Decision

Submit `03` first, then `02`, and keep `01` as Xue's unchanged full-data baseline. The ensemble evidence is encouraging on newly collected URLs, but hidden-grader improvement remains uncertain because this holdout has a different content mix and lacks NBC shopping URLs. The completed packages and exact provenance are below.

| Rank | Directory | Inference | Source checkpoint | New holdout evaluation half accuracy / log loss | Course-mix proxy accuracy | Official evaluator, all 1,966 URLs |
|---|---|---|---|---:|---:|---:|
| 1 | `submission/final_candidates/03/` | L2 logistic stack of MiniLM, TF-IDF and 38k stylometry | Xue `minilm_l12_full_submission4/model.pt` plus `results/stylometric_38k/model.pkl` | 91.45% / 0.2108 | 91.54% | 92.12%, 4.863 ms/example |
| 2 | `submission/final_candidates/02/` | 50/50 full MiniLM and 38k stylometry | Same two checkpoints | 91.15% / 0.2168 | 91.08% | 91.76%, 3.959 ms/example |
| 3 | `submission/final_candidates/01/` | Xue original 50/50 MiniLM and TF-IDF | Exact copy of `minilm_l12_full_submission4` | 88.30% / 0.2885 | 88.40% | 89.62%, 3.204 ms/example |

The first two models corrected 43 and 38 baseline mistakes, respectively, and introduced 12 and 10 new errors on the 983-row evaluation half. Paired bootstrap 95% accuracy-gain intervals versus `01` are +1.73 to +4.58 percentage points for `03` and +1.42 to +4.17 points for `02`; exact McNemar p-values are 0.000033 and 0.000062. These are comparisons to this holdout, not promises about grader accuracy. The all-URL official evaluator score for `03` includes its 983 calibration rows and is therefore **not** the fair performance estimate.

## Checkpoint and regression audit

`submission/minilm_submission2` is the older MiniLM L6 candidate. `submission/minilm_l12_submission3` is MiniLM L12 trained on the original training split. `submission/minilm_l12_full_submission4` is Xue's final L12 checkpoint: the notebook retrains its transformer and TF-IDF branches using original train, validation and local test. Its original ensemble weight is exactly 0.5. The two L12 package sources, tokenizer vocabulary, preprocessing, TF-IDF implementation, mean pooling, class order (`FoxNews`, `NBC`) and probability formula match. The new packages use `submission4`'s **exact** checkpoint; `01` is a byte-for-byte copy of its files. Portable stylometric inference matched its XGBoost reference to 1e-5 on 100 held-out rows, and final package probabilities were separately checked against cached reference probabilities.

The earlier `scripts/build_submission.py` builds from **submission3**. That is a concrete checkpoint-selection error in our previous grader candidates and a plausible contributor to their regression. It is not proof of causality: on the new 1,966-row holdout, submission3's 50/50 accuracy was 90.08% versus submission4's 89.62%, and their probabilities differ substantially. The full checkpoint was trained on original validation and local test; any score from those splits is in-sample and was excluded from final selection. Its diagnostic output is retained only to inspect implementation behavior.

The prior residual and logistic meta models were fit on 70% of validation but some old reports scored all validation rows. Correcting to the disjoint 30% gives, for the old 20k style pipeline, baseline 89.41%, static average 90.61%, logistic stack 91.17%, and residual 91.08% on 1,076 held rows. Original starter examples perform differently from scraped examples; see `calibration_held_reaudit.csv` for source-specific accuracy, log loss, corrected/overturned errors and intervals. Earlier apparent gains were overstated, and their coefficients were calibrated for the train-only checkpoint, so they were not transferred unchanged to submission4.

## Distribution and stylometric experiments

The course starter contains 4,670 rows: Fox is entirely articles; NBC has 1,364 articles and 951 videos/slideshows. The shared 20k training set contains 20,316 rows and only 691 NBC videos/slideshows. The 19,684 new expansion rows contain 6,635 NBC videos/slideshows and 3,207 NBC articles. This can teach a video shortcut that may not match the grader. The new data also contains no NBC `select` category, whereas the course starter has 430 such rows. Headline lengths and category frequencies changed; full counts, periods and vocabulary are in `distribution_audit.json`. The course URLs do not supply reliable dates, so their publication period could not be quantified. There were two near-duplicate original training headlines versus frozen original holdouts at trigram Jaccard ≥0.8; new expansion has zero against those holdouts. The new 1,966-row holdout has zero exact or near-duplicate headlines versus original or expanded training at the same threshold.

The stylometric model uses 126 structural and 18 class-conditional language-model features with cross-fitted training features. The original XGBoost sample weights were not applied to language-model counts. The sprint added weighted LM counts and kept cross-fitting. Controlled variants were trained and measured on the **same** 1,966 new holdout rows:

| Stylometric training | New holdout accuracy | Observation |
|---|---:|---|
| Original 38k expanded, unweighted LM | 90.54% | Best standalone style model tested |
| Expanded, weighted LM and reduced video weights | 89.83% | Weighting hurt here |
| Starter only | 84.84% | Too little coverage |
| Starter plus historical scraped | 83.16% | Hurt |
| Original plus expanded articles, no new videos | 83.32% | Video removal hurt strongly |
| Starter upweighted 4×, expansion 0.8×, videos 0.6× | 90.34% | Near original but no gain |
| Previous shared-20k stylometry | 83.72% | Weak on new data |

The original 38k model has 88.65% accuracy on the frozen validation set versus 88.68% for weighted LM, but both numbers are for a different distribution. We retained 38k because it performed best on the new, truly held-out URLs. The video-heavy expansion **helped this holdout**, while its mismatch with the starter distribution remains a real transfer risk. Results do not establish that the added videos will help the hidden grader.

## Cached ensemble study

The 107-row `ensemble_sweep.csv` records every completed cached-probability experiment with calibration and evaluation scores, log loss, corrected errors, and overturned errors. Its families include 36 style blends, 33 residual shrinkage/cap variants, 12 conditional style blends, 6 TF-IDF weights, 4 calibrations, 4 linear stacks, 3 CNN blends, and 3 conditional residuals. Each sweep uses a stratified 983/983 calibration/evaluation split of the new holdout. The source- and type-specific comparison of finalists is in `selected_comparison.csv`.

Selected family winners on the evaluation half: 38k MiniLM/style blend 91.15%; L2 stack 91.45%; boundary-dependent style blend 90.13%; 2.5% CNN addition 89.73%; MiniLM with 5% TF-IDF 89.73%; temperature calibration 89.62%; best small residual 88.50%; original baseline 88.30%. CNN alone was 82.30%. Residual shrinkage added baseline log odds exactly once and tested alpha 0 through 1 with optional clipping; it did not earn a package. The prior CNN was trained on original validation, so only its new-holdout predictions were used. The stack uses `C=1`, coefficients `[0.4402228195, 0.1200971514, 0.5693165539]` on the three logit probabilities and intercept `0.2224991829`, fit only on calibration rows. The static blend omits TF-IDF inference; both new packages omit unnecessary residual inference. Inference uses portable Python trees and language models, with no XGBoost dependency.

## Package verification and limits

Each final directory contains exactly `model.py`, `model.pt`, `preprocess.py`. The official `course/eval_project_b.py` loaded each checkpoint, called its preprocessing and prediction methods on all 1,966 URLs, preserved row counts and label mapping, and exited successfully on CPU. Checkpoint sizes are 70,934,915 bytes for `01` and 75,681,087 bytes each for `02`/`03`; package hashes are in `package_manifest.json`. The portable export was checked against XGBoost on 100 rows. `package_equivalence.json` records the final 100-row probability comparison against cached selection outputs. None of the packages needs repository files outside its directory at inference.

The 983 evaluation rows informed selection among architectures, so the final ranking has some selection bias. The new holdout is recent, heavily NBC video, and omits NBC shopping content; the hidden grader may differ. Original `test_local` was inspected before this sprint and also trained into submission4, so it is not an untouched test. No hidden-grader scores were observed or optimized during this sprint.
