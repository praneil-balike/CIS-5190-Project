import csv
import re
from typing import List, Tuple
from urllib.parse import unquote, urlparse


def to_headline(link: str) -> str:
    # Same reduction as the evaluator / scripts/build_dataset.py
    segments = [s for s in urlparse(link.strip()).path.split("/") if s]
    last = unquote(segments[-1]) if segments else ""
    last = re.sub(r"\.(html?|shtml|php)$", "", last, flags=re.IGNORECASE)
    words = [w for w in re.split(r"[-_]+", last) if w and not re.search(r"\d", w)]
    return " ".join(words).lower()


def _label(link: str) -> str:
    host = (urlparse(link.strip()).hostname or "").lower()
    if "foxnews" in host:
        return "FoxNews"
    if "nbcnews" in host:
        return "NBC"
    return ""


def prepare_data(csv_path: str) -> Tuple[List[str], List[str]]:
    # One output per data row, in order; never drops rows.
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if rows and rows[0] and rows[0][0].strip().lower() == "url":
        rows = rows[1:]
    X, y = [], []
    for row in rows:
        link = row[0] if row else ""
        X.append(to_headline(link))
        y.append(_label(link))
    return X, y
