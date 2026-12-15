"""Build a validated pool of unseen Gen 9 OU teams for generalization evaluation.

Harvests real competitive teams from Metamon's cache (if present in WSL) and completes
high-ladder Gen 9 OU rosters from recent Showdown replays using Smogon usage stats,
ensuring every team is legal in gen9ou, unique in its 6-species signature, and distinct
from the 5 base teams in teams/gen9ou/.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import random
import re
import subprocess
import sys
from pathlib import Path

from pokebot.agents.foulplay import team_species, to_id
from pokebot.sim import WorkerPool
from pokebot.team_format import PokemonSet, export_team, parse_team
from pokebot.teams import TEAMS_DIR, load_dir
from pokebot.usage import DexFacts, UsageStats, load_stats, prune_illegal
from pokebot.variants import CHOICE_ITEMS, STATUS_OK_UNDER_CHOICE, VariantConfig, VariantGenerator, pool_validator

DEFAULT_REPLAYS = Path(r"c:\Users\bphan\PersonalProjects\pokemonBot\data\replays\raw\showdown-1796759829.jsonl.gz")
DEFAULT_WSL_TEAMS = "/home/bphan944/metamon_cache/teams/competitive/gen9ou"


def load_wsl_metamon_teams(wsl_dir: str) -> list[tuple[str, str]]:
    """Read *.gen9ou_team files from WSL without assuming a specific distro mount path."""
    py = (
        "import glob, json, os, sys; "
        "d = os.path.expanduser(sys.argv[1]); "
        "files = sorted(glob.glob(os.path.join(d, '*.gen9ou_team'))); "
        "print(json.dumps([(os.path.basename(f), open(f, encoding='utf-8').read()) for f in files]))"
    )
    try:
        res = subprocess.run(
            ["wsl", "python3", "-c", py, wsl_dir],
            capture_output=True, text=True, check=True, timeout=30,
        )
        return [(name, text.replace("\r\n", "\n")) for name, text in json.loads(res.stdout)]
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as e:
        print(f"warning: skipping WSL Metamon teams ({e})", file=sys.stderr)
        return []


def _clean_species(raw: str) -> str:
    # "|poke|p1|Landorus-Therian, M|" -> "Landorus-Therian"
    return raw.split(",")[0].strip()


def _extract_rosters_from_replays(
    path: Path,
    stats: UsageStats,
    dex: DexFacts,
    min_rating: int = 1600,
) -> list[dict]:
    """Extract (side, 6 species, revealed info) dicts from high-ladder Gen 9 OU replays."""
    by_id = {to_id(k): k for k in stats.species}
    move_by_id = {to_id(m): m for sp in stats.species.values() for m in sp.moves}
    item_by_id = {to_id(it): it for sp in stats.species.values() for it in sp.items}
    ab_by_id = {to_id(ab): ab for sp in stats.species.values() for ab in sp.abilities}
    tera_by_id = {to_id(t): t for sp in stats.species.values() for t in sp.tera_types}

    rosters = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if (rec.get("rating") or 0) < min_rating:
                continue
            fmt = (rec.get("formatid") or "").lower()
            if fmt and fmt != "gen9ou":
                continue
            lines = rec["log"].splitlines()
            pokes: dict[str, list[str]] = {"p1": [], "p2": []}
            # Map nickname/ident prefix like "p1a: Tusk" -> base/actual species
            ident_species: dict[str, str] = {}
            revealed: dict[str, dict[str, dict]] = {"p1": {}, "p2": {}}

            def ensure(side: str, sp: str) -> dict:
                return revealed[side].setdefault(sp, {"moves": [], "item": "", "ability": "", "tera": ""})

            for ln in lines:
                parts = ln.split("|")
                if len(parts) < 3:
                    continue
                cmd = parts[1]
                if cmd == "poke" and parts[2] in pokes:
                    pokes[parts[2]].append(_clean_species(parts[3]))
                elif cmd in ("switch", "drag") and len(parts) >= 4:
                    side = parts[2][:2]
                    if side in pokes:
                        sp = _clean_species(parts[3])
                        ident_species[parts[2]] = sp
                        # Replace wildcard preview entry (e.g. Sinistcha-*) with revealed forme
                        base = sp.split("-", 1)[0]
                        for idx, prev in enumerate(pokes[side]):
                            if prev.endswith("-*") and prev[:-2] == base:
                                pokes[side][idx] = sp
                elif cmd == "move" and len(parts) >= 4:
                    side = parts[2][:2]
                    sp = ident_species.get(parts[2])
                    mv = move_by_id.get(to_id(parts[3]))
                    if side in pokes and sp and mv:
                        info = ensure(side, sp)
                        if mv not in info["moves"]:
                            info["moves"].append(mv)
                elif cmd == "-terastallize" and len(parts) >= 4:
                    side = parts[2][:2]
                    sp = ident_species.get(parts[2])
                    tera = tera_by_id.get(to_id(parts[3]))
                    if side in pokes and sp and tera:
                        ensure(side, sp)["tera"] = tera
                elif cmd == "-ability" and len(parts) >= 4:
                    side = parts[2][:2]
                    sp = ident_species.get(parts[2])
                    ab = ab_by_id.get(to_id(parts[3]))
                    if side in pokes and sp and ab:
                        ensure(side, sp)["ability"] = ab
                elif cmd in ("-item", "-enditem") and len(parts) >= 4:
                    side = parts[2][:2]
                    sp = ident_species.get(parts[2])
                    it = item_by_id.get(to_id(parts[3]))
                    if side in pokes and sp and it:
                        info = ensure(side, sp)
                        if not info["item"]:
                            info["item"] = it

            for side in ("p1", "p2"):
                raw_team = pokes[side]
                if len(raw_team) != 6 or any(s.endswith("-*") for s in raw_team):
                    continue
                mapped = [by_id.get(to_id(s)) for s in raw_team]
                if any(m is None for m in mapped):
                    continue
                bases = {dex.base(m) for m in mapped}
                if len(bases) != 6:
                    continue
                rosters.append({
                    "id": f"{rec.get('id', 'sd')}_{side}",
                    "rating": rec.get("rating"),
                    "species": mapped,
                    "revealed": revealed[side],
                })
    return rosters


def _complete_roster(
    roster: dict,
    gen: VariantGenerator,
    rng: random.Random,
) -> list[PokemonSet]:
    sets: list[PokemonSet] = []
    for sp in roster["species"]:
        base_set = gen.sample_set(sp, rng)
        rev = roster["revealed"].get(sp, {})
        st = gen.stats[sp]

        item = rev.get("item") if rev.get("item") in st.items else base_set.item
        ability = rev.get("ability") if rev.get("ability") in st.abilities else base_set.ability
        tera = rev.get("tera") if rev.get("tera") in st.tera_types else base_set.tera_type

        moves = [m for m in rev.get("moves", []) if m in st.moves][:4]
        # Avoid impossible item+revealed-status combinations
        has_non_trick_status = any(
            gen.dex.move_category.get(m) == "Status" and m not in STATUS_OK_UNDER_CHOICE
            for m in moves
        )
        if has_non_trick_status and (item in CHOICE_ITEMS or item == "Assault Vest"):
            alt_items = {k: v for k, v in st.items.items() if k not in CHOICE_ITEMS and k != "Assault Vest"}
            if alt_items:
                item = max(alt_items, key=alt_items.get)
            else:
                item = ""
        elif item == "Assault Vest" and any(m in STATUS_OK_UNDER_CHOICE for m in moves):
            item = ""

        lean = gen._lean(base_set.nature, base_set.evs)
        while len(moves) < 4:
            weights = gen._move_weights(sp, item, lean, moves)
            if not weights:
                break
            total = sum(weights.values())
            r = rng.random() * total
            pick = None
            for k, w in weights.items():
                r -= w
                if r <= 0:
                    pick = k
                    break
            mv = pick or next(iter(weights))
            moves.append(mv)

        if len(moves) < 4:
            # Pad from remaining legal moves so the set never enters battle handicapped
            for mv in sorted(st.moves, key=st.moves.get, reverse=True):
                if mv not in moves:
                    moves.append(mv)
                if len(moves) == 4:
                    break

        if item in CHOICE_ITEMS and not any(gen.dex.move_category.get(m) != "Status" for m in moves):
            item = ""

        ivs = {}
        if st.zero_atk_iv and not base_set.evs.get("atk") and not any(
            gen.dex.move_category.get(m) == "Physical" for m in moves
        ):
            ivs["atk"] = 0

        sets.append(base_set.with_(item=item, ability=ability, tera_type=tera, ivs=ivs, moves=tuple(moves)))
    return sets


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/teams/gen9ou_unseen"))
    ap.add_argument("--prefix", default="unseen")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-base-overlap", type=int, default=3)
    ap.add_argument("--min-rating", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--replays", type=Path, default=DEFAULT_REPLAYS)
    ap.add_argument("--replays-glob", action="append", default=[],
                    help="glob pattern(s) for .jsonl.gz replay dumps (repeatable)")
    ap.add_argument("--exclude-dir", action="append", type=Path, default=[],
                    help="directory of .txt teams to stay disjoint from (repeatable)")
    ap.add_argument("--max-exclude-overlap", type=int, default=4)
    ap.add_argument("--include-dir", type=Path, default=None,
                    help="optional .txt team directory to seed the pool with first")
    ap.add_argument("--no-wsl-teams", action="store_true")
    ap.add_argument("--wsl-teams", default=DEFAULT_WSL_TEAMS)
    args = ap.parse_args()

    base_pool = load_dir(TEAMS_DIR / "gen9ou")
    base_sigs = [team_species(t.text) for t in base_pool.teams]
    excl_sigs = [team_species(t.text) for d in args.exclude_dir for t in load_dir(d).teams]
    seen_sigs: set[frozenset[str]] = set(excl_sigs)
    if args.include_dir is None:
        seen_sigs |= set(base_sigs)

    def max_overlap(sig: frozenset[str], against: list[frozenset[str]]) -> int:
        return max((len(sig & b) for b in against), default=0)

    def allowed(sig: frozenset[str]) -> tuple[bool, int]:
        if sig in seen_sigs:
            return False, 6
        if excl_sigs and max_overlap(sig, excl_sigs) > args.max_exclude_overlap:
            return False, 6
        ov = max_overlap(sig, base_sigs)
        if ov > args.max_base_overlap:
            return False, ov
        return True, ov

    rng = random.Random(args.seed)
    accepted: list[dict] = []

    with WorkerPool(2) as pool:
        validate = pool_validator("gen9ou", pool)

        # 0. Optional seed directory (e.g. classic teams/gen9ou/)
        if args.include_dir is not None:
            inc_teams = load_dir(args.include_dir).teams
            errs = validate([t.text for t in inc_teams])
            for t, err in zip(inc_teams, errs):
                if err:
                    continue
                sig = team_species(t.text)
                if len(sig) != 6 or sig in seen_sigs:
                    continue
                if excl_sigs and max_overlap(sig, excl_sigs) > args.max_exclude_overlap:
                    continue
                seen_sigs.add(sig)
                accepted.append({
                    "source": "seed_dir",
                    "origin": t.name,
                    "max_base_overlap": max_overlap(sig, base_sigs),
                    "text": export_team(parse_team(t.text)),
                })

        # 1. Competitive teams from Metamon's cache
        meta_raw = [] if args.no_wsl_teams else load_wsl_metamon_teams(args.wsl_teams)
        if meta_raw and len(accepted) < args.n:
            errs = validate([text for _, text in meta_raw])
            for (name, text), err in zip(meta_raw, errs):
                if err:
                    continue
                sets = parse_team(text)
                sig = team_species(text)
                if len(sets) != 6 or len(sig) != 6:
                    continue
                ok, ov = allowed(sig)
                if not ok:
                    continue
                seen_sigs.add(sig)
                accepted.append({
                    "source": "metamon_competitive",
                    "origin": name,
                    "max_base_overlap": ov,
                    "text": export_team(sets),
                })
                if len(accepted) >= args.n:
                    break

        # 2. High-ladder Showdown/Metamon rosters completed with Smogon usage stats
        replay_files: list[Path] = []
        if args.replays_glob:
            for pat in args.replays_glob:
                replay_files.extend(Path(p) for p in sorted(glob.glob(pat)))
        elif args.replays.exists():
            replay_files.append(args.replays)
        # Prefer recent Showdown dump first, then Metamon shards
        replay_files.sort(key=lambda p: (0 if p.name.startswith("showdown") else 1, p.name))

        if len(accepted) < args.n and replay_files:
            stats = load_stats("gen9ou", fetch=True)
            stats, _ = prune_illegal(stats, validate)
            dex = DexFacts.from_sim(pool.dex, stats)
            gen = VariantGenerator(stats, dex, VariantConfig(temperature=0.85))

            rosters = []
            cand_sigs = set(seen_sigs)
            target_cands = max(args.n * 4, 400)
            for rf in replay_files:
                if not rf.exists():
                    continue
                for r in _extract_rosters_from_replays(rf, stats, dex, min_rating=args.min_rating):
                    sig = frozenset(to_id(s) for s in r["species"])
                    if sig in cand_sigs:
                        continue
                    if excl_sigs and max_overlap(sig, excl_sigs) > args.max_exclude_overlap:
                        continue
                    if max_overlap(sig, base_sigs) > args.max_base_overlap:
                        continue
                    cand_sigs.add(sig)
                    rosters.append(r)
                if len(rosters) >= target_cands:
                    break
            rng.shuffle(rosters)

            def flush_batch(batch_items: list[tuple[dict, str, frozenset[str], int]]) -> None:
                if not batch_items or len(accepted) >= args.n:
                    return
                errs = validate([b[1] for b in batch_items])
                for (r_i, txt_i, sig_i, ov_i), err in zip(batch_items, errs):
                    if not err and sig_i not in seen_sigs:
                        seen_sigs.add(sig_i)
                        accepted.append({
                            "source": "replay_roster",
                            "origin": r_i["id"],
                            "rating": r_i["rating"],
                            "max_base_overlap": ov_i,
                            "text": txt_i,
                        })
                        if len(accepted) >= args.n:
                            break

            batch: list[tuple[dict, str, frozenset[str], int]] = []
            for r in rosters:
                sig = frozenset(to_id(s) for s in r["species"])
                ok, ov = allowed(sig)
                if not ok:
                    continue
                sets = _complete_roster(r, gen, rng)
                if any(len(s.moves) < 4 for s in sets):
                    continue
                text = export_team(sets)
                batch.append((r, text, sig, ov))
                if len(batch) >= 32 or (len(accepted) + len(batch) >= args.n and len(batch) >= 8):
                    flush_batch(batch)
                    batch.clear()
                    if len(accepted) >= args.n:
                        break
            flush_batch(batch)

    if args.out.exists():
        for old in args.out.glob("*.txt"):
            old.unlink()
    args.out.mkdir(parents=True, exist_ok=True)
    width = max(2, len(str(args.n)))
    for i, item in enumerate(accepted, 1):
        fname = f"{args.prefix}_{i:0{width}d}.txt"
        (args.out / fname).write_text(item["text"], encoding="utf-8")

    manifest_path = args.out.parent / f"{args.out.name}_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "count": len(accepted),
                "seed": args.seed,
                "max_base_overlap": args.max_base_overlap,
                "max_exclude_overlap": args.max_exclude_overlap if excl_sigs else None,
                "teams": [
                    {k: v for k, v in item.items() if k != "text"} | {"file": f"{args.prefix}_{i:0{width}d}.txt"}
                    for i, item in enumerate(accepted, 1)
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    by_src: dict[str, int] = {}
    for x in accepted:
        by_src[x["source"]] = by_src.get(x["source"], 0) + 1
    ov_max = max((x["max_base_overlap"] for x in accepted), default=0)
    print(f"wrote {len(accepted)} teams to {args.out} (sources={by_src}, max_base_overlap={ov_max})")
    return 0 if len(accepted) >= min(args.n, 20) else 1


if __name__ == "__main__":
    sys.exit(main())
