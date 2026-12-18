"""Download Gen 9 OU replays (battle logs) for imitation learning.

Two sources, written in the same format (gzipped JSON lines, one replay per line:
{"id", "formatid", "uploadtime", "rating", "players", "log"}):

  showdown   replay.pokemonshowdown.com's public API, newest first. Slow on purpose (about
             two requests a second) to be polite to Showdown's servers, but it has this
             month's games, so it matches the current banlist and meta.
  metamon    the Metamon project's bulk dump on Hugging Face (jakegrigsby/metamon-raw-replays):
             about 1.2M Gen 9 OU replays up to May 2026 with pseudonymous player names.
             Much faster for volume, but older, so filter with --since. Its 46 parquet shards
             are sorted by format, not date: 0-33 are Gen 9 OU, 34 is mixed, 35-45 are
             older gens; every Gen 9 OU shard spans the same dates.

    python scripts/fetch_replays.py showdown --min-rating 1500 --max 3000
    python scripts/fetch_replays.py metamon --shards 26-33 --since 2026-01-01 --min-rating 1400

Only the standard library is needed for `showdown`; `metamon` needs pyarrow.
The cloud box running Claude can't reach either site; run this on your own machine or Colab.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "replays" / "raw"
SHOWDOWN = "https://replay.pokemonshowdown.com"
HF = "https://huggingface.co/datasets/jakegrigsby/metamon-raw-replays/resolve/main/data"
N_SHARDS = 46
UA = "pokebot-research/0.1 (replay dataset for a hobby AI project)"

_RATING_RE = re.compile(r"\|raw\|.*?'s rating: (\d+)")


def log_rating(log: str) -> int | None:
    """Average of the players' pre-battle ladder ratings shown in the log, if any."""
    found = [int(r) for r in _RATING_RE.findall(log)]
    return sum(found) // len(found) if found else None


def _get(url: str, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code == 404:
                raise
            time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"failed after {tries} tries: {url}")


def _existing_ids(out_dir: Path) -> set[str]:
    ids: set[str] = set()
    for f in out_dir.glob("*.jsonl.gz"):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                ids.add(json.loads(line)["id"])
    return ids


def _parse_day(s: str | None) -> int:
    if not s:
        return 0
    return int(datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def fetch_showdown(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seen = _existing_ids(out_dir)
    since = _parse_day(args.since)
    out_path = out_dir / f"showdown-{int(time.time())}.jsonl.gz"
    wanted: list[dict] = []
    before: int | None = None
    pages = 0
    # 1. Walk the search index (51 per page, newest first) and keep rated, public games.
    while len(wanted) < args.max and pages < args.max_pages:
        q = {"format": args.format}
        if before:
            q["before"] = str(before)
        page = json.loads(_get(f"{SHOWDOWN}/search.json?{urllib.parse.urlencode(q)}"))
        pages += 1
        if not page:
            break
        for e in page[:50]:
            if e.get("private") or e["id"] in seen:
                continue
            if (e.get("rating") or 0) < args.min_rating:
                continue
            if e["uploadtime"] < since:
                continue
            wanted.append(e)
        before = page[-1]["uploadtime"]
        if before < since or len(page) < 51:
            break
        time.sleep(args.delay)
        if pages % 20 == 0:
            print(f"  searched {pages} pages, {len(wanted)} replays rated >= {args.min_rating}", flush=True)
    wanted = wanted[: args.max]
    print(f"downloading {len(wanted)} replays -> {out_path}", flush=True)

    # 2. Download each log. A small thread pool with a per-request delay keeps us polite.
    def one(e: dict) -> dict | None:
        time.sleep(args.delay)
        try:
            r = json.loads(_get(f"{SHOWDOWN}/{e['id']}.json"))
        except Exception as ex:  # noqa: BLE001 - one bad replay shouldn't stop the run
            print(f"  skip {e['id']}: {ex}", file=sys.stderr)
            return None
        return {
            "id": r["id"], "formatid": r.get("formatid", args.format), "uploadtime": r["uploadtime"],
            "rating": r.get("rating") or e.get("rating") or log_rating(r["log"]),
            "players": r.get("players"), "log": r["log"],
        }

    n = 0
    with gzip.open(out_path, "wt", encoding="utf-8") as fh, ThreadPoolExecutor(args.threads) as pool:
        for rec in pool.map(one, wanted):
            if rec:
                fh.write(json.dumps(rec) + "\n")
                n += 1
                if n % 200 == 0:
                    print(f"  {n}/{len(wanted)}", flush=True)
    print(f"wrote {n} replays to {out_path}")


def fetch_metamon(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq  # only needed here

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    since = _parse_day(args.since)
    lo, _, hi = args.shards.partition("-")
    shards = range(int(lo), int(hi or lo) + 1)
    for s in shards:
        name = f"train-{s:05d}-of-{N_SHARDS:05d}.parquet"
        out_path = out_dir / f"metamon-{s:02d}.jsonl.gz"
        if out_path.exists() and not args.overwrite:
            print(f"{name}: already have {out_path}, skipping", flush=True)
            continue
        local = cache / name
        if not local.exists():
            print(f"downloading {name} (~120 MB)", flush=True)
            tmp = local.with_suffix(".part")
            tmp.write_bytes(_get(f"{HF}/{name}"))
            os.replace(tmp, local)
        table = pq.read_table(local, columns=["id", "formatid", "uploadtime", "rating", "players", "log"])
        rows = table.to_pylist()
        tmp_out = out_path.with_name(out_path.name + ".part")
        n = 0
        with gzip.open(tmp_out, "wt", encoding="utf-8") as fh:
            for r in rows:
                if r["formatid"] != args.format or (r["uploadtime"] or 0) < since:
                    continue
                try:
                    rating = int(r["rating"]) if r["rating"] else None
                except ValueError:
                    rating = None
                rating = rating or log_rating(r["log"])
                if (rating or 0) < args.min_rating:
                    continue
                r["rating"] = rating
                fh.write(json.dumps(r) + "\n")
                n += 1
        os.replace(tmp_out, out_path)
        print(f"{name}: kept {n} of {len(rows)} -> {out_path}", flush=True)
        if not args.keep_parquet:
            local.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="source", required=True)
    for name in ("showdown", "metamon"):
        p = sub.add_parser(name)
        p.add_argument("--format", default="gen9ou")
        p.add_argument("--min-rating", type=int, default=1500)
        p.add_argument("--since", help="YYYY-MM-DD; skip older replays")
        p.add_argument("--out", default=str(OUT_DIR))
    sd = sub.choices["showdown"]
    sd.add_argument("--max", type=int, default=2000, help="replays to download")
    sd.add_argument("--max-pages", type=int, default=2000, help="search pages to walk")
    sd.add_argument("--delay", type=float, default=0.5, help="seconds between requests per thread")
    sd.add_argument("--threads", type=int, default=2)
    mm = sub.choices["metamon"]
    mm.add_argument("--shards", default="26-33", help="e.g. 33 or 26-33; Gen 9 OU is in 0-34")
    mm.add_argument("--cache", default=str(OUT_DIR.parent / "parquet"))
    mm.add_argument("--keep-parquet", action="store_true")
    mm.add_argument("--overwrite", action="store_true", help="re-extract shards even if output .jsonl.gz exists")
    args = ap.parse_args()
    (fetch_showdown if args.source == "showdown" else fetch_metamon)(args)


if __name__ == "__main__":
    main()
