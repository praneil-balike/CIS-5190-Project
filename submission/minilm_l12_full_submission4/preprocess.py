import re
from urllib.parse import unquote, urlparse

import pandas as pd


def to_headline(link):
    """URL or /some-headline -> lowercase headline words, digit-words removed."""
    segments = [s for s in urlparse(str(link).strip()).path.split("/") if s]
    last = unquote(segments[-1]) if segments else ""
    last = re.sub(r"\.(html?|shtml|php)$", "", last, flags=re.IGNORECASE)
    words = [w for w in re.split(r"[-_]+", last) if w and not re.search(r"\d", w)]
    return " ".join(words).lower()


def label_from_url(link):
    """Label from the URL's host: FoxNews, NBC, or "" if none."""
    host = (urlparse(str(link)).hostname or "").lower()
    if "foxnews" in host:
        return "FoxNews"
    if "nbcnews" in host:
        return "NBC"
    return ""


def prepare_data(csv_path):
    """One headline per CSV row, in order; labels are empty for the hidden test set."""
    df = pd.read_csv(csv_path)
    urls = df["url"].fillna("").astype(str)
    X = [to_headline(u) for u in urls]
    y = [label_from_url(u) for u in urls]
    return X, y
