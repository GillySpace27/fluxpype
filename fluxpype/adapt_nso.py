"""
Find and download ADAPT maps straight from the NSO archive listing.

The file name template has not changed. Its code-version field ``CCE`` used to
end in a letter (for example ``03k``) and, since ADAPT 4.1 (2024-09), ends in a
digit (``041``). sunpy's ADAPTClient (7.1) assumes the letter form for any map
before 2024-09-28. In Feb-Mar 2026 NSO regenerated the whole GONG archive
(2010 on) with ADAPT 4.4.1 (header ``MODELVER = '4.04.01'``), so every file now
reads ``adapt4X311_044012_...`` and the older letter-coded files are gone (they
return 404). The client therefore finds nothing before late 2024. Reading the
year's directory listing ourselves works for every year. Template and version
history: https://gong.nso.edu/adapt/maps/adapt-sift_dashboard-readme_nso.html

File name fields (same readme; the older adapt_filename_notes.txt now 404s):
``adapt4 <lon type> <input source> <assimilation> <resolution> _ <version> _
<YYYYMMDDHHMM> _ <evolution mode> <time since last obs> <helio> <mag> .fts.gz``.
Lon type 0 is Carrington fixed, 1 central meridian (the only two the readme lists).
"""

import datetime as _dt
import os
import re
import urllib.request

BASE_URL = "https://gong.nso.edu/adapt/maps/gong"

_NAME = re.compile(
    r"(adapt4(?P<lon>\d)(?P<src>\d)(?P<da>\d)(?P<res>\d)_\w{6}_" r"(?P<stamp>\d{12})_\w\d{8}\w\d\.fts\.gz)"
)


def parse_listing(html):
    """Return [(datetime, lon_type, file_name)] for every ADAPT map in a listing page."""
    out = {}
    for m in _NAME.finditer(html):
        when = _dt.datetime.strptime(m.group("stamp"), "%Y%m%d%H%M")
        out[m.group(1)] = (when, int(m.group("lon")), m.group(1))
    return sorted(out.values())


def pick(entries, start, end, lon_type=0):
    """
    The map with the given lon type whose time is in [start, end], nearest start.

    Returns (datetime, file_name) or None.
    """
    hits = [
        (abs((when - start).total_seconds()), when, name)
        for when, lon, name in entries
        if lon == lon_type and start <= when <= end
    ]
    if not hits:
        return None
    _, when, name = min(hits)
    return when, name


def _get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "fluxpype"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def find(start, end, lon_type=0, timeout=60):
    """
    URL of the ADAPT map in [start, end] (naive UTC datetimes) nearest start, or None.

    Reads one directory listing per calendar year the window touches.
    """
    entries = []
    for year in sorted({start.year, end.year}):
        html = _get(f"{BASE_URL}/{year}/", timeout).decode("utf-8", "replace")
        entries += [(w, l, f"{year}/{n}") for w, l, n in parse_listing(html)]
    hit = pick(entries, start, end, lon_type)
    return None if hit is None else f"{BASE_URL}/{hit[1]}"


def download(url, path, timeout=300):
    """Download url to path (written via a .part file so a failed fetch leaves nothing)."""
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(_get(url, timeout))
    os.replace(tmp, path)
    return path
