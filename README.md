# CIS 5190 News Source Classification

**Group ID:** `004941`

**Group Members:** Praneil Balike, Xue Jiang, Wade Parzick

This repository holds the course starter materials for the Fall 2026 CIS 4190/5190 Applied Machine Learning Project B, plus a scraper for collecting additional article URLs. The eventual task is to classify a headline slug as originating from **Fox News** or **NBC News**.

The hidden evaluation input contains only the headline-like final URL segment. The domain, news section, and words containing digits are removed. Training and validation must use the same information; full URLs are useful for deriving labels and collecting data, but their domains must not be model features.

## Repository layout

| Path                       | Contents                                                                    |
| -------------------------- | --------------------------------------------------------------------------- |
| `course/url_train.csv`     | Supplied starter URLs. Keep this source file intact.                        |
| `course/templates/`        | Unimplemented `model.py` and `preprocess.py` examples from the course.      |
| `course/baseline/`         | Supplied tested baseline code and its `model.pt` weights.                   |
| `course/eval_project_b.py` | Supplied local evaluation script.                                           |
| `scripts/scrape_news.py`   | RSS and sitemap scraper for additional Fox News and NBC News article URLs.  |
| `scripts/build_dataset.py` | Builds the shared train/val/test splits from starter and scraped URLs.      |
| `data/`                    | Scraped URLs and the shared splits (see [Using the data](#using-the-data)). |

## Collect additional URLs

The scraper uses Python 3.9+ and the standard library. From the repository root, run:

```bash
python3 scripts/scrape_news.py --exclude course/url_train.csv --output data/url_new.csv
```

This writes a single-column `url` CSV with full article links, excluding URLs already in the starter CSV or existing output. Repeated runs append newly found URLs. The script collects from public RSS feeds and article sitemaps; see its module docstring for limits and options. The output directory is created automatically.

For a publication range, add `--since YYYY-MM --until YYYY-MM` (used for `data/url_2025.csv`).

If requests fail with `CERTIFICATE_VERIFY_FAILED` on macOS (python.org installs), run `/Applications/Python 3.13/Install Certificates.command` once (adjust the version).

## Using the shared data

`data/` holds the cleaned dataset splits (duplicate headlines and headlines with conflicting labels removed); use them as is.

Cleaned data for use can also be found on [Hugging Face](https://huggingface.co/datasets/pbalike/FoxNBCNewsLabeled).

| File                  | Rows   | Contents                                              |
| --------------------- | ------ | ----------------------------------------------------- |
| `url_new.csv`         | 10,000 | Scraped URLs, late 2026                               |
| `url_2025.csv`        | 10,000 | Scraped URLs, Oct 2024 – Nov 2025 (starter period)    |
| `train.csv`           | 20,316 | Starter + scraped                                     |
| `val.csv`             | 3,586  | Starter + scraped                                     |
| `test_local.csv`      | 701    | Held-out starter rows                                 |
| `test_local_urls.csv` | 701    | Same rows, `url` only, for `course/eval_project_b.py` |

Columns: `url, headline, label, source`. `headline` is the model input, which matches the leaderboard's test input formats (see `to_headline` in `scripts/build_dataset.py`). `label` is `FoxNews` or `NBC`. `source` is `starter`, `url_new` or `url_2025`.

```bash
python course/eval_project_b.py --model model.py --preprocess preprocess.py --weights model.pt --csv data/test_local_urls.csv
```

## Rebuild the dataset (if needed/after collecting new data)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir pandas scikit-learn
python scripts/build_dataset.py
```

Commit the new `data/` afterwards so everyone uses the same splits.

## Later submission contract

The leaderboard submission consists of `preprocess.py`, `model.py`, and, if trained weights are used, a compatible PyTorch state dict in `model.pt` or `model.pth`. `prepare_data(csv_path)` must return one input per CSV row in the original order, including hidden rows with no label. Inference runs on CPU under the course runtime limit. The included evaluator can check the final implementation against headline-only inputs.

The course handout and provided evaluator are authoritative for final interface and submission details.

## Stylometric and residual experiments

The `stylometric-residual-ensemble` branch adds a separate, reproducible training pipeline. The original `data/train.csv`, `data/val.csv`, and `data/test_local.csv` are frozen. Do **not** rerun `scripts/build_dataset.py` for these experiments: it recreates split membership. The new scraper writes separate versioned CSVs and a SHA-256 manifest. URL, source, period, and content type are retained for auditing and sample weights; model features use only the reduced headline.

Create a local environment and install training dependencies with `python3 -m venv .venv` and `.venv/bin/pip install -r requirements.txt`. On macOS, XGBoost also needs `brew install libomp`. The submission needs torch, NumPy, SciPy, and scikit-learn, as the existing MiniLM + TF-IDF code does. It does not need XGBoost, a parser, a tokenizer download, or network access during inference. The remote leaderboard's exact installed packages and size limit were not available locally; the course evaluator is the compatibility check completed here.

### Data and models

```bash
.venv/bin/python scripts/audit_distribution.py
.venv/bin/python scripts/expand_dataset.py --output data/expanded_balanced_v1.csv --target-total 40000 --max-sitemaps 30 --since 2024-10 --until 2025-11
.venv/bin/python scripts/freeze_expansion.py
.venv/bin/python scripts/train_stylometric.py --folds 3
.venv/bin/python scripts/train_stylometric.py --folds 3 --expansion data/expanded_train_v1.csv --source-weights '{"expanded_sitemap":0.8}' --type-weights '{"video":0.6}' --output results/stylometric_38k
.venv/bin/python scripts/predict_stylometric.py --model results/stylometric_38k/model.pkl --split data/expanded_holdout_v1.csv --output results/stylometric_38k/independent_holdout_predictions.csv
```

The collector reads public sitemap XML only, checks robots.txt, limits requests and retries, caches XML, resumes from its output, deduplicates normalized headlines, and rejects near matches to frozen holdouts. `--target-total` can be 40000, 60000, 100000, or 200000; availability and balance may constrain the result. The observed NBC sitemap index was available via GET even though HEAD returned 404. It lists dated article, video, and slideshow sitemaps. Fox lists article and video sitemap types. The current 40k expansion has equal publisher counts but overrepresents NBC videos; the example video weight is an experimental correction, not a model feature. The `period` metadata uses sitemap `lastmod` and may be an update date rather than first publication. The new independent holdout keeps headlines with token-trigram Jaccard similarity at least 0.8 in one split.

`scripts/stylometric_features.py` defines 126 structural, lexical, position, morphology, and coarse grammar features. Grammar is heuristic because lowercase punctuation-stripped slugs do not support reliable full parsing. `scripts/language_models.py` trains class-conditional word, character, and abstracted-function-word models with smoothing; its downstream training features are cross-fitted. Selection uses an internal 20% slice of `data/train.csv`, then the chosen architecture is refit on all training rows. The frozen validation and test files are not used for fitting its language models.

### Stacking and submission

```bash
.venv/bin/python scripts/evaluate_existing.py
.venv/bin/python scripts/prepare_meta_inputs.py
.venv/bin/python scripts/train_residual_ensemble.py --input results/residual_ensemble/val_meta.csv
.venv/bin/python scripts/evaluate_existing.py --split data/test_local.csv --output results/residual_ensemble/test_base.csv
MPLCONFIGDIR=/tmp/cis5190-mpl .venv/bin/python scripts/evaluate_ensemble.py
.venv/bin/python scripts/export_payload.py
.venv/bin/python scripts/build_submission.py
.venv/bin/python course/eval_project_b.py --model submission/residual_ensemble/model.py --preprocess submission/residual_ensemble/preprocess.py --weights submission/residual_ensemble/model.pt --csv data/test_local_urls.csv
.venv/bin/python -m unittest discover -s tests -v
```

The 70/30 validation calibration split is a **preliminary** stacking experiment. The original train-only MiniLM checkpoint produces its base predictions; the CNN checkpoint trained on validation and is excluded. No train-set MiniLM predictions are passed off as out-of-fold. Original pretrained MiniLM weights and vocabulary now reside at `pretrained/all-MiniLM-L12-v2/` (ignored by Git). A reduced two-fold, one-epoch OOF run on 4,000 balanced training rows completed using `scripts/generate_oof_predictions.py`, `scripts/train_minilm_fold.py` for folds 0 and 1, `scripts/stitch_oof.py`, and `scripts/fit_oof_meta.py`. It scored 91.13% on validation but only 85.88% on local test, below the 86.59% baseline. It is not the packaged candidate. Full five-fold MiniLM retraining was not completed within the time budget. The packaged preliminary residual uses XGBoost `base_margin`; the portable exporter verifies it is added exactly once. The submitted tree runtime uses only Python and NumPy. The exported model was checked against the training-library outputs and passed the official local evaluator.

### Measured results and limits

| Experiment | Validation accuracy | Starter validation accuracy |
| --- | ---: | ---: |
| 20k independent stylometric model | 88.87% | 81.02% |
| 40k expansion, unweighted | 87.67% | 83.03% |
| 40k expansion, source and video weighted | 88.37% | 84.12% |

The 38,034-row model that excludes the new independent holdout scored 90.54% on that 1,966-row holdout. This holdout comes from the same new sitemap sources, so it is not a grader estimate. On the frozen 701-row local test, the original MiniLM + TF-IDF baseline scored 86.59%; the experimental residual submission scored 87.02% (610 versus 607 correct). The exact McNemar p-value was 0.766 and the paired bootstrap 95% interval for its accuracy gain was -1.43 to +2.28 percentage points. It corrected 24 baseline errors and overturned 21 correct baseline predictions. Its NBC video subset accuracy was lower (80.47% versus 85.16%). These data do not establish a reliable grader improvement. The CNN alone scored 80.74% on local test and was not included in the residual submission.

Detailed metrics, permutation importance, ablations, error examples, calibration plots, and source/content-type comparisons are in `results/`. The notebook `notebooks/stylometric_residual_ensemble.ipynb` gives the experimental narrative. The portable candidate lives in `submission/residual_ensemble/`; the original team submission remains available for comparison. Do not select additional hyperparameters using `data/test_local.csv`.

## Grader candidate packages

`submission/grader_candidates/` contains four independent subfolders. **Each subfolder contains only `model.py`, `preprocess.py`, and `model.pt`**; submit the three files from one subfolder together. None has been submitted to the grader from this repository. All four passed the local course evaluator on frozen validation. Their selection used validation evidence, not new local-test tuning.

| Subfolder | Model | Frozen validation | Starter validation |
| --- | --- | ---: | ---: |
| `01_residual_20k` | Conditional residual with 20k stylometric model | 91.47% | 87.59% |
| `02_logistic_stack_20k` | L2 logistic stack of MiniLM, TF-IDF, and stylometry | 91.44% | 87.41% |
| `03_residual_40k_weighted` | Conditional residual with weighted 40k stylometric model | 90.91% | 86.68% |
| `04_static_blend_40k_weighted` | 60% team baseline + 40% weighted stylometry | 90.85% | 87.04% |

The original team baseline scored 89.77% overall and 86.50% on starter validation. Try the 20k residual and logistic stack first; the two 40k packages test whether the added course-period video data helps on the hidden grader. These are plausible candidates, not guaranteed improvements. Rebuild into a fresh directory with `.venv/bin/python scripts/build_grader_candidates.py --output submission/grader_candidates_rebuilt` after generating the 40k portable payload, and reproduce the comparison with `.venv/bin/python scripts/compare_grader_candidates.py`.
