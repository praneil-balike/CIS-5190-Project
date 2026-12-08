"""Resumable, sitemap-only dataset expansion with frozen holdout exclusion.

Only public XML and RSS are fetched. Run conservatively, inspect the manifest,
then train on the separate expansion CSV. Existing split files are never written.
"""
import argparse
import csv
import gzip
import hashlib
import json
import random
import re
import ssl
import time
import urllib.error
import urllib.request
import urllib.robotparser
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import certifi

from audit_distribution import kind
from build_dataset import to_headline
from scrape_news import normalize_url

USER_AGENT = "CIS5190ResearchSitemapReader/1.0"
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
ROOTS = {
    "FoxNews": ["https://www.foxnews.com/sitemap.xml"],
    "NBC": ["https://www.nbcnews.com/sitemap/nbcnews/sitemap-index",
            "https://www.nbcnews.com/sitemap/nbcnews/sitemap-news"],
}


def rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def robots(host):
    url = f"https://www.{host}/robots.txt"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=20, context=SSL_CONTEXT) as response:
        text = response.read(300_000).decode("utf-8", errors="replace")
    parser = urllib.robotparser.RobotFileParser()
    parser.parse(text.splitlines())
    return parser


def fetch(url, cache, robot, delay):
    if not robot.can_fetch(USER_AGENT, url):
        return None
    key = hashlib.sha256(url.encode()).hexdigest()
    location = cache / (key + ".xml")
    if location.exists():
        data = location.read_bytes()
    else:
        time.sleep(delay)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                     "Accept": "application/xml, text/xml, application/rss+xml"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=20, context=SSL_CONTEXT) as response:
                    data = response.read(10_000_001)
                if len(data) > 10_000_000:
                    raise ValueError("XML exceeds 10 MB")
                break
            except (urllib.error.URLError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        if data.startswith(b"\x1f\x8b"):
            data = gzip.decompress(data)
        cache.mkdir(parents=True, exist_ok=True)
        location.write_bytes(data)
    return ET.fromstring(data)


def entries(root):
    kind_xml = root.tag.rsplit("}", 1)[-1]
    if kind_xml == "rss":
        for item in root.findall("./channel/item"):
            yield "url", item.findtext("link", default=""), item.findtext("pubDate", default="")
    elif kind_xml in ("sitemapindex", "urlset"):
        for child in root:
            fields = {elem.tag.rsplit("}", 1)[-1]: elem.text or "" for elem in child}
            if fields.get("loc"):
                yield ("sitemap" if kind_xml == "sitemapindex" else "url"), fields["loc"], fields.get("lastmod", "")


def content_type(url, sitemap):
    result = kind(url)
    if result != "article":
        return result
    path = urlsplit(url).path.lower()
    if "nbcnews.com" in urlsplit(url).netloc:
        return "article" if re.search(r"-(?:rcna|ncna|n)\d+$", path) else "other"
    if sitemap_type(sitemap) in ("articles", "fastchanging", "news"):
        return "article" if len(path.split("/")[-1].split("-")) >= 2 else "other"
    return "other"


def sitemap_type(url):
    query = parse_qs(urlsplit(url).query)
    if "type" in query:
        return query["type"][0]
    name = urlsplit(url).path.lower()
    match = re.search(r"(?:^|[-/])(article|video|slideshow)(?:\.xml|$)", name)
    if match:
        return match.group(1)
    if name.endswith("sitemap-news"):
        return "news"
    return "unknown"


def shingles(text):
    words = text.split()
    if len(words) < 3:
        return {tuple(words)}
    return set(zip(words, words[1:], words[2:]))


class HoldoutIndex:
    def __init__(self, headlines):
        self.exact = set(headlines)
        self.index = defaultdict(set)
        self.items = []
        for text in headlines:
            pieces = shingles(text)
            i = len(self.items)
            self.items.append(pieces)
            for piece in pieces:
                self.index[piece].add(i)

    def overlaps(self, headline, threshold=0.8):
        if headline in self.exact:
            return True
        pieces = shingles(headline)
        candidates = Counter(i for piece in pieces for i in self.index.get(piece, ()))
        for i, intersection in candidates.items():
            if intersection / len(pieces | self.items[i]) >= threshold:
                return True
        return False


def select_balanced(pool, desired, seed):
    buckets = defaultdict(list)
    for item in pool:
        buckets[(item["label"], item["period"], item["content_type"])].append(item)
    rng = random.Random(seed)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    selected = []
    by_label = Counter()
    available = Counter(item["label"] for item in pool)
    quota = min(desired // 2, available["FoxNews"], available["NBC"])
    while buckets and len(selected) < 2 * quota:
        keys = sorted((key for key in buckets if by_label[key[0]] < quota),
                      key=lambda key: (by_label[key[0]], len(buckets[key]), key))
        if not keys:
            break
        key = keys[0]
        item = buckets[key].pop()
        selected.append(item)
        by_label[key[0]] += 1
        if not buckets[key]:
            del buckets[key]
    return selected


def collect(args):
    frozen_paths = [Path("data/train.csv"), Path("data/val.csv"), Path("data/test_local.csv")]
    frozen = [rows(p) for p in frozen_paths]
    holdouts = HoldoutIndex([r["headline"] for frame in frozen[1:] for r in frame])
    existing = [r for r in rows(args.output) if r.get("label") in ROOTS]
    all_seen = {r["headline"] for frame in frozen for r in frame} | {r["headline"] for r in existing}
    labels = {r["headline"]: r["label"] for frame in frozen for r in frame}
    desired = max(0, args.target_total - len(frozen[0]) - len(existing))
    if not desired:
        print("Target already reached; no files changed")
        return
    pool = []
    inspected = Counter()
    for label, roots in ROOTS.items():
        host = "foxnews.com" if label == "FoxNews" else "nbcnews.com"
        policy = robots(host)  # fail closed if robots cannot be read
        pending = deque(roots)
        seen_sitemaps = set()
        while pending and len(seen_sitemaps) < args.max_sitemaps:
            sitemap = pending.popleft()
            if sitemap in seen_sitemaps:
                continue
            seen_sitemaps.add(sitemap)
            try:
                root = fetch(sitemap, args.cache, policy, args.delay)
                if root is None:
                    inspected["robots_blocked"] += 1
                    continue
            except (ValueError, ET.ParseError, urllib.error.URLError, TimeoutError) as error:
                print(f"Skipping {sitemap}: {error}")
                inspected["fetch_failed"] += 1
                continue
            for entry_type, link, lastmod in entries(root):
                if entry_type == "sitemap":
                    typ = sitemap_type(link)
                    month = re.search(r"sitemap-(\d{4}-\d{2})-", link)
                    in_period = not month or ((not args.since or month.group(1) >= args.since) and
                                              (not args.until or month.group(1) <= args.until))
                    if urlsplit(link).hostname == "www." + host and in_period and typ in (
                        "articles", "videos", "fastchanging", "fastchanging-video", "news",
                        "article", "video", "slideshow"):
                        pending.append(link)
                    continue
                url = normalize_url(link)
                if not url or urlsplit(url).hostname != "www." + host:
                    continue
                headline = to_headline(url)
                item_type = content_type(url, sitemap)
                if len(headline.split()) < 2 or item_type == "other":
                    continue
                if args.since and lastmod[:7] and lastmod[:7] < args.since:
                    continue
                if args.until and lastmod[:7] and lastmod[:7] > args.until:
                    continue
                if headline in labels and labels[headline] != label:
                    inspected["conflicting_label"] += 1
                    continue
                if headline in all_seen or holdouts.overlaps(headline):
                    inspected["holdout_or_duplicate"] += 1
                    continue
                all_seen.add(headline)
                pool.append({"url": url, "headline": headline, "label": label, "source": "expanded_sitemap",
                             "period": lastmod[:7] if re.match(r"\d{4}-\d{2}", lastmod) else "unknown",
                             "content_type": item_type, "data_source": sitemap})
                inspected["candidate"] += 1
            print(label, len(seen_sitemaps), len(pool), flush=True)
            if sum(r["label"] == label for r in pool) >= desired:
                break
    chosen = select_balanced(pool, desired, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["url", "headline", "label", "source", "period", "content_type", "data_source"]
    with args.output.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        if not args.output.exists() or args.output.stat().st_size == 0:
            writer.writeheader()
        writer.writerows(chosen)
    manifest = {"target_total": args.target_total, "frozen": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                                              for p in frozen_paths},
                "new_rows": len(chosen), "total_expanded": len(existing) + len(chosen),
                "selected_by_label_type": dict(Counter(r["label"] + ":" + r["content_type"] for r in chosen)),
                "inspected": dict(inspected), "seed": args.seed}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-total", type=int, default=40000)
    parser.add_argument("--max-sitemaps", type=int, default=50)
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=5190)
    parser.add_argument("--since", help="Earliest sitemap publication month YYYY-MM")
    parser.add_argument("--until", help="Latest sitemap publication month YYYY-MM")
    parser.add_argument("--output", type=Path, default=Path("data/expanded_v1.csv"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/sitemaps"))
    args = parser.parse_args()
    collect(args)
