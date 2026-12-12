"""Download all NHANES files needed for the kidney (CKD) screening project.

Usage (from the project folder):
    python download_nhanes.py

Standard library only. Safe to re-run: valid files are skipped.

For each file it tries, in order:
  1. the pattern URL
  2. a link scraped from the CDC cycle page
Every file is checked (not an HTML error page, valid XPT header, big enough)
and recorded in data/raw/MANIFEST.csv with its URL, size and SHA-256.
"""
import csv
import hashlib
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
PAGE = "https://wwwn.cdc.gov/nchs/nhanes/search/DataPage.aspx?Cycle={cycle}"
OUT = Path("data/raw")
UA = {"User-Agent": "Mozilla/5.0 (nhanes-kidney project)"}

# (label, start_year, naming style)
CYCLES = [
    ("2005-2006", 2005, "_D"),
    ("2007-2008", 2007, "_E"),
    ("2009-2010", 2009, "_F"),
    ("2011-2012", 2011, "_G"),
    ("2013-2014", 2013, "_H"),
    ("2015-2016", 2015, "_I"),
    ("2017-2020", 2017, "P_"),  # pre-pandemic combined file
    ("2021-2023", 2021, "_L"),
]

# BPX exists up to 2015-16, BPXO from 2017 on: one of them is always missing.
FILES = [
    "DEMO", "BMX", "BPX", "BPXO", "BIOPRO", "ALB_CR", "GHB", "CBC",
    "TCHOL", "HDL", "TRIGLY", "DIQ", "BPQ", "MCQ", "SMQ", "ALQ",
]
REQUIRED = {"DEMO", "BMX", "BIOPRO", "ALB_CR", "GHB", "CBC", "TCHOL", "HDL", "DIQ", "BPQ"}


def file_name(base, style):
    return f"P_{base}" if style == "P_" else f"{base}{style}"


def get(url, retries=3):
    """Return (status, bytes). status: 'ok', 'missing', or 'failed: ...'."""
    err = ""
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                return "ok", r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "missing", b""
            err = f"HTTP {e.code}"
        except Exception as e:
            err = str(e)
        time.sleep(2 * attempt)
    return f"failed: {err}", b""


def looks_valid(data):
    """Reject HTML error pages and tiny/empty files; check the XPT header."""
    if len(data) < 1024:
        return False
    head = data[:200].lower()
    if b"<html" in head or b"<!doctype" in head:
        return False
    return data[:80].startswith(b"HEADER RECORD*******LIBRARY HEADER RECORD")


_page_cache = {}


def scraped_links(cycle):
    if cycle not in _page_cache:
        status, data = get(PAGE.format(cycle=cycle))
        links = {}
        if status == "ok":
            html = data.decode("utf-8", "ignore")
            for href in re.findall(r'href="([^"]+?\.xpt)"', html, flags=re.I):
                url = href if href.startswith("http") else "https://wwwn.cdc.gov" + (href if href.startswith("/") else "/" + href)
                links[url.rsplit("/", 1)[-1].lower()] = url
        _page_cache[cycle] = links
    return _page_cache[cycle]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest, results = [], []
    total = len(CYCLES) * len(FILES)
    n = 0
    for label, year, style in CYCLES:
        folder = OUT / label
        folder.mkdir(parents=True, exist_ok=True)
        for base in FILES:
            n += 1
            name = file_name(base, style)
            dest = folder / f"{name}.xpt"
            status, url, data = "", "", b""

            if dest.exists() and looks_valid(dest.read_bytes()):
                data = dest.read_bytes()
                status, url = "already have", "(local)"
            else:
                url = BASE.format(year=year, name=name)
                st, data = get(url)
                if st == "ok" and not looks_valid(data):
                    st = "invalid"
                if st != "ok":
                    alt = scraped_links(label).get(f"{name}.xpt".lower())
                    if alt and alt != url:
                        url = alt
                        st, data = get(url)
                        if st == "ok" and not looks_valid(data):
                            st = "invalid"
                if st == "ok":
                    dest.write_bytes(data)
                    status = "ok"
                elif st == "missing":
                    status = "not available"
                else:
                    status = st

            if status in ("ok", "already have"):
                manifest.append([label, name, url, len(data), sha256(data),
                                 datetime.now(timezone.utc).isoformat(timespec="seconds")])
            results.append((label, name, base, status, len(data)))
            print(f"[{n}/{total}] {label} {name}.xpt -> {status}")

    with open(OUT / "MANIFEST.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cycle", "file", "url", "bytes", "sha256", "downloaded_utc"])
        w.writerows(manifest)

    have = [r for r in results if r[3] in ("ok", "already have")]
    mb = sum(r[4] for r in have) / 1e6
    print(f"\nDone: {len(have)}/{total} files on disk ({mb:.1f} MB). Manifest: {OUT / 'MANIFEST.csv'}")

    problems = False
    for label, year, style in CYCLES:
        got = {r[2] for r in results if r[0] == label and r[3] in ("ok", "already have")}
        need = REQUIRED - got
        bp_missing = not ({"BPX", "BPXO"} & got)
        if need or bp_missing:
            problems = True
            miss = sorted(need) + (["BPX or BPXO"] if bp_missing else [])
            print(f"\nREQUIRED files missing for {label}: {', '.join(miss)}")
            print(f"  Check the cycle page: {PAGE.format(cycle=label)}")
    bad = [r for r in results if r[3] not in ("ok", "already have", "not available")]
    if bad:
        problems = True
        print("\nFailed or invalid (re-run to retry):")
        for label, name, _, status, _ in bad:
            print(f"  {label}: {name}: {status}")
    if not problems:
        print("All required files are present for every cycle.")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
