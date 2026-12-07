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
