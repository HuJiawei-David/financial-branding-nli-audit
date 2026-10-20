"""Shared utilities: paths, seeding, logging, cached and rate-limited HTTP access."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import time
import urllib.parse
import urllib.robotparser
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
LOGS = ROOT / "logs"
CONFIGS = ROOT / "configs"
for _p in (RAW, PROC, RESULTS, FIGS, LOGS):
    _p.mkdir(parents=True, exist_ok=True)

USER_AGENT = "esg-claim-audit-research/1.0 (academic research; contact via journal submission)"


def load_config(name: str) -> dict:
    with open(CONFIGS / f"{name}.yaml") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
        fh = logging.FileHandler(LOGS / f"{name}.log")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (datetime,)):
        return o.isoformat()
    raise TypeError(type(o))


def read_json(path: Path, default=None):
    if not Path(path).exists():
        return default
    with open(path) as f:
        return json.load(f)


# --------------------------------------------------------------------------------------
# Cached, polite HTTP
# --------------------------------------------------------------------------------------
HTTP_CACHE = RAW / "http"
HTTP_CACHE.mkdir(parents=True, exist_ok=True)
_last_call: dict[str, float] = {}
_robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
MIN_INTERVAL = {  # seconds between requests per host
    "api.gdeltproject.org": 45.0,
    "news.google.com": 3.0,
    "web.archive.org": 4.5,
    "archive.org": 4.5,
    "www.sec.gov": 0.5,
    "api.crossref.org": 0.3,
    "export.arxiv.org": 3.0,
    "api.openalex.org": 0.2,
    "en.wikipedia.org": 0.5,
    "www.wikidata.org": 0.5,
    "query.wikidata.org": 1.0,
}
DEFAULT_INTERVAL = 2.0
_http_log = None


def _log_http(rec: dict) -> None:
    global _http_log
    if _http_log is None:
        _http_log = open(LOGS / "http_requests.jsonl", "a")
    _http_log.write(json.dumps(rec) + "\n")
    _http_log.flush()


def robots_allowed(url: str) -> bool:
    import requests

    p = urllib.parse.urlparse(url)
    base = f"{p.scheme}://{p.netloc}"
    if base not in _robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            r = requests.get(base + "/robots.txt", headers={"User-Agent": USER_AGENT}, timeout=20)
            if r.status_code == 200:
                rp.parse(r.text.splitlines())
            else:
                rp = None  # no robots.txt -> allowed
        except Exception:
            rp = None
        _robots[base] = rp
    rp = _robots[base]
    return True if rp is None else rp.can_fetch(USER_AGENT, url)


def cache_key(url: str, params: dict | None = None) -> str:
    s = url + ("?" + urllib.parse.urlencode(sorted(params.items())) if params else "")
    return hashlib.sha256(s.encode()).hexdigest()


def http_get(url: str, params: dict | None = None, *, cache: bool = True, check_robots: bool = True,
             retries: int = 6, timeout: int = 60, headers: dict | None = None, refresh: bool = False,
             ua: str | None = None) -> dict:
    """GET with on-disk cache. Returns dict(status, text|None, url, fetched_at, sha256, from_cache)."""
    import requests

    key = cache_key(url, params)
    meta_path = HTTP_CACHE / f"{key}.json"
    if cache and not refresh and meta_path.exists() and os.environ.get("FRESH") != "1":
        rec = read_json(meta_path)
        body_path = HTTP_CACHE / f"{key}.body"
        rec["text"] = body_path.read_bytes().decode("utf-8", errors="replace") if body_path.exists() else None
        rec["from_cache"] = True
        return rec
    full_url = url + ("?" + urllib.parse.urlencode(params) if params else "")
    if check_robots and not robots_allowed(full_url):
        rec = {"status": -1, "url": full_url, "fetched_at": now_iso(), "error": "disallowed by robots.txt"}
        _log_http(rec)
        return {**rec, "text": None, "from_cache": False}
    host = urllib.parse.urlparse(url).netloc
    hdr = {"User-Agent": ua or USER_AGENT}
    if headers:
        hdr.update(headers)
    err = None
    for attempt in range(retries):
        wait = MIN_INTERVAL.get(host, DEFAULT_INTERVAL) - (time.time() - _last_call.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        _last_call[host] = time.time()
        try:
            r = requests.get(url, params=params, headers=hdr, timeout=timeout)
            status = r.status_code
            if status in (429, 500, 502, 503, 504):
                err = f"HTTP {status}"
                _log_http({"url": full_url, "status": status, "attempt": attempt, "fetched_at": now_iso()})
                ra = r.headers.get("Retry-After")
                if status == 429 and "gdeltproject" in url:
                    time.sleep(600)  # flat cool-off: rapid retries appear to prolong GDELT blocks
                else:
                    base = 30 if status == 429 else 5
                    time.sleep(float(ra) if ra and ra.isdigit() else min(300, base * 2 ** attempt))
                continue
            body = r.content
            rec = {"status": status, "url": full_url, "fetched_at": now_iso(), "sha256": sha256_bytes(body),
                   "content_type": r.headers.get("content-type", ""), "final_url": r.url}
            _log_http({**rec, "attempt": attempt, "bytes": len(body)})
            if cache and status == 200:
                (HTTP_CACHE / f"{key}.body").write_bytes(body)
                write_json(rec, meta_path)
            return {**rec, "text": body.decode(r.encoding or "utf-8", errors="replace"), "from_cache": False}
        except Exception as e:  # network error
            err = repr(e)
            _log_http({"url": full_url, "error": err, "attempt": attempt, "fetched_at": now_iso()})
            time.sleep(min(60, 5 * 2 ** attempt))
    return {"status": -2, "url": full_url, "fetched_at": now_iso(), "error": err, "text": None, "from_cache": False}
