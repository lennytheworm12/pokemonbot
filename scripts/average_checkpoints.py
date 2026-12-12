"""Average the weights of several policy checkpoints (same architecture) into one.

Averaging late snapshots of an RL run (Polyak / "model soup") usually gives a policy at least
as strong as the snapshots, with less of their iteration-to-iteration noise. The result is a
normal checkpoint: rate.py, eval_policy.py and train_rl.py --init take it.

    python scripts/average_checkpoints.py runs/rl1/snapshots/it00{460,470,480,490,500,510,520,530,540,550}.pt \
        --out runs/rl1/avg460_550.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def average(paths: list[Path]) -> dict:
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    base = cks[0]
    for p, ck in zip(paths[1:], cks[1:]):
        if ck["policy_config"] != base["policy_config"] or ck["state_dict"].keys() != base["state_dict"].keys():
            raise SystemExit(f"{p} has a different architecture from {paths[0]}")
    sd = {}
    for k, v in base["state_dict"].items():
        if v.is_floating_point():
            sd[k] = sum(ck["state_dict"][k].double() for ck in cks).div(len(cks)).to(v.dtype)
        else:
            sd[k] = v.clone()
    meta = dict(base.get("meta", {}))
    meta["averaged_from"] = [str(p) for p in paths]
    return {"state_dict": sd, "policy_config": base["policy_config"], "meta": meta}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(average(a.ckpts), a.out)
    print(f"averaged {len(a.ckpts)} checkpoints -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
