"""Moves league checkpoints between machines through releases of a PRIVATE GitHub repo.

rl3 trains the main agent on one machine and its exploiters on another. Each side pushes its
new checkpoints to a release and pulls the other side's:

    # laptop (main run): publish the newest main snapshot, fetch frozen exploiters
    python scripts/sync_league.py --push runs/rl3/snapshots --push-glob "it*.pt" --push-tag rl3-main \
        --pull-tag rl3-exploiters --pull-dir runs/rl3/exploiters --every 900

    # wormpc (exploiter run): fetch the main's snapshots, publish exploiters
    python scripts/sync_league.py --pull-tag rl3-main --pull-dir runs/rl3_main_snaps \
        --push runs/rl3x/exports --push-glob "*.pt" --push-tag rl3-exploiters --every 900

The training runs read those directories (--import-dir on the main run, --target-dir and
--export-dir on the exploiter run). Files appear under their final name only once complete.
Refuses to run unless the repo is private: checkpoints never go to the public repo. Needs the
gh CLI, logged in.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

Run = Callable[[list[str]], str]


def gh(args: list[str]) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


class Syncer:
    def __init__(self, repo: str, run: Run = gh, log: Callable[[str], None] = print):
        self.repo, self.run, self.log = repo, run, log

    def check_private(self) -> None:
        if self.run(["api", f"repos/{self.repo}", "--jq", ".private"]).strip() != "true":
            raise SystemExit(f"{self.repo} is not private: refusing to upload checkpoints there")

    def assets(self, tag: str) -> set[str] | None:
        """Asset names of the release, or None if it doesn't exist yet."""
        try:
            out = self.run(["release", "view", tag, "-R", self.repo, "--json", "assets"])
        except subprocess.CalledProcessError:
            return None
        return {a["name"] for a in json.loads(out)["assets"]}

    def push(self, src: Path, glob: str, tag: str, latest: int) -> list[str]:
        files = sorted(f for f in src.glob(glob) if f.is_file() and not f.name.endswith(".tmp"))
        if latest > 0:
            files = files[-latest:]
        have = self.assets(tag)
        if have is None:
            self.run(["release", "create", tag, "-R", self.repo, "--title", tag,
                      "--notes", "League checkpoints synced by scripts/sync_league.py"])
            have = set()
        new = [f for f in files if f.name not in have]
        for f in new:
            self.run(["release", "upload", tag, str(f), "-R", self.repo])
            self.log(f"pushed {f.name} -> {tag}")
        return [f.name for f in new]

    def pull(self, tag: str, dst: Path) -> list[str]:
        have = self.assets(tag)
        if not have:
            return []
        dst.mkdir(parents=True, exist_ok=True)
        new = sorted(n for n in have if n.endswith(".pt") and not (dst / n).exists())
        for name in new:
            with tempfile.TemporaryDirectory(dir=dst) as tmp:
                self.run(["release", "download", tag, "-R", self.repo, "-p", name, "-D", tmp])
                os.replace(Path(tmp) / name, dst / name)  # appears complete or not at all
            self.log(f"pulled {name} <- {tag}")
        return new


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="lennytheworm12/pokemonbot-checkpoints")
    ap.add_argument("--push", type=Path, help="directory whose checkpoints to publish")
    ap.add_argument("--push-glob", default="*.pt")
    ap.add_argument("--push-tag")
    ap.add_argument("--push-latest", type=int, default=1, help="only the newest N files (0 = all)")
    ap.add_argument("--pull-tag")
    ap.add_argument("--pull-dir", type=Path)
    ap.add_argument("--every", type=float, default=0, help="repeat every N seconds (0 = once)")
    args = ap.parse_args()
    if bool(args.push) != bool(args.push_tag) or bool(args.pull_tag) != bool(args.pull_dir):
        ap.error("--push needs --push-tag, and --pull-tag needs --pull-dir")

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    s = Syncer(args.repo, log=log)
    s.check_private()
    while True:
        try:
            if args.push:
                s.push(args.push, args.push_glob, args.push_tag, args.push_latest)
            if args.pull_tag:
                s.pull(args.pull_tag, args.pull_dir)
        except subprocess.CalledProcessError as e:  # network hiccup: try again next round
            log(f"gh failed ({' '.join(e.cmd[:4])}...): {(e.stderr or '').strip()[:300]}")
        if args.every <= 0:
            return 0
        time.sleep(args.every)


if __name__ == "__main__":
    sys.exit(main())
