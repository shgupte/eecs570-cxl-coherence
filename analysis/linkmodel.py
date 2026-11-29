#!/usr/bin/env python3
"""Link-level model of one synchronous DLRM training step (lookup, gradient
return, row update) for sharded all-to-all and CXL memory-pool designs.

Reads the same per-step caches (keys, GPU mask) as the gem5 trace generators,
computes per-phase byte transfers across GPU and pool links (Rp, Rh, W1, W2),
and solves for completion time under max-min fair bandwidth sharing.

Designs
  shard_sq, shard, shard_mig    GPU-to-GPU sharded all-to-all (row_protocols.py)
  pooled, pooled_dedup          table-wise sharded bag pooling (bag_protocols.py)
  nmp, nmp_dedup                near-memory bag pooling in CXL pool (bag_protocols.py)
  hyb, hyb_dedup (+ _nopromo)   NMP pool + GPU-side whole-bag cache (bag_protocols.py)
  unc_agg, comm (+ _keep)       software-managed CXL pool or host DRAM with --pool-bulk
  mesi_pm, mesi_comm            MESI through the pool (plain vs. commutative deltas)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bag_protocols import hybrid_flows, pooled_flows
from fabric import (
    NUM_PHASES,
    RH,
    RP,
    W1,
    W2,
    ByteCosts,
    Fabric,
    StepFlows,
    byte_model,
    compute_solo_runs,
    fluid,
    last_active_gpu,
    pick_reader,
)
from row_protocols import mesi_flows, pool_flows, shard_flows

__all__ = [
    "ByteCosts",
    "Fabric",
    "StepFlows",
    "byte_model",
    "compute_solo_runs",
    "fluid",
    "hybrid_flows",
    "last_active_gpu",
    "mesi_flows",
    "pick_reader",
    "pool_flows",
    "pooled_flows",
    "run",
    "shard_flows",
]

VALID_DESIGNS = {
    "shard_sq",
    "shard",
    "shard_mig",
    "pooled",
    "pooled_dedup",
    "nmp",
    "nmp_dedup",
    "hyb",
    "hyb_dedup",
    "hyb_nopromo",
    "hyb_nopromo_dedup",
    "unc_agg",
    "unc_agg_keep",
    "comm",
    "comm_keep",
    "mesi_pm",
    "mesi_comm",
}


def _run_protocol(
    a: argparse.Namespace, design: str
) -> tuple[str, list[np.ndarray], dict[str, float | int]]:
    """Dispatch a design name to its fabric kind ('shard' or 'pool') and flow model."""
    if design not in VALID_DESIGNS:
        raise ValueError(f"Unknown design {design!r}; valid: {', '.join(sorted(VALID_DESIGNS))}")

    # GPU-to-GPU sharded fabrics (rows or pooled vectors over NVLink/NIC).
    if design in ("shard_sq", "shard", "shard_mig"):
        flows, stats = shard_flows(a, byte_model(a, "shard"), design)
        return "shard", flows, stats

    if design in ("pooled", "pooled_dedup"):
        flows, stats = pooled_flows(a, byte_model(a, "shard"), dedup=design.endswith("_dedup"))
        return "shard", flows, stats

    # CXL / host-DRAM pool fabrics (NMP, hybrid, MESI, or software-managed pool).
    costs = byte_model(a, "pool")
    if design in ("nmp", "nmp_dedup"):
        flows, stats = pooled_flows(a, costs, dedup=design.endswith("_dedup"), to_pool=True)
    elif design.startswith("hyb"):
        flows, stats = hybrid_flows(a, costs, dedup="dedup" in design, promote="nopromo" not in design)
    elif design in ("mesi_pm", "mesi_comm"):
        flows, stats = mesi_flows(a, costs, deltas=(design == "mesi_comm"))
    else:
        mode = design.removesuffix("_keep")
        flows, stats = pool_flows(a, costs, mode, keep=design.endswith("_keep"))
    return "pool", flows, stats


def run(a: argparse.Namespace, design: str) -> dict[str, float | str]:
    """Run one design and return averaged per-phase times (us), MB, and protocol stats."""
    # 1. Simulate the protocol to get per-step byte-flow matrices and select its fabric.
    fabric_kind, flows, stats = _run_protocol(a, design)
    if fabric_kind == "shard":
        fab = Fabric(a.gpus, a.nv_bw, 1.0, a.lat_us)
    else:
        fab = Fabric(a.gpus, a.gpu_bw, a.pool_bw, a.lat_us)

    # 2. Solve fluid link completion times per phase and average after warm-up (--skip).
    times = np.array([[fab.time(F[p]) for p in range(NUM_PHASES)] for F in flows])[a.skip :]
    phase_avg = times.mean(0)
    mb_avg = np.mean([F.sum() for F in flows[a.skip :]]) / 1e6
    num_steps = len(flows)
    return dict(
        design=design,
        rp=phase_avg[RP],
        rh=phase_avg[RH],
        w1=phase_avg[W1],
        w2=phase_avg[W2],
        step=phase_avg.sum(),
        crit=phase_avg[1:].sum(),  # excludes Rp (prefetchable reads hidden behind compute)
        MB=mb_avg,
        **{k: (v / num_steps if k != "resident" else v) for k, v in stats.items()},
    )


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--batches", type=Path)
    ap.add_argument("--designs", default="shard,shard_mig,unc_agg,comm_keep,mesi_comm")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--first", type=int, default=2)
    ap.add_argument("--skip", type=int, default=5, help="steps left out of the average (warm-up)")
    ap.add_argument("--sample", type=int, default=1)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--row-shift", type=int, default=26)
    ap.add_argument("--keep-window", type=int, default=16)
    ap.add_argument("--bytes", choices=["gem5", "phys"], default="phys")
    ap.add_argument("--row-bytes", type=float, default=512)
    ap.add_argument("--gpu-bw", type=float, default=38.4, help="GB/s per direction of a GPU's pool-fabric port")
    ap.add_argument("--pool-bw", type=float, default=307.2, help="GB/s per direction of the pool's links, total")
    ap.add_argument("--nv-bw", type=float, default=38.4, help="GB/s per direction per GPU of the GPU-to-GPU fabric")
    ap.add_argument("--nv-overhead", type=float, default=0.0)
    ap.add_argument("--cxl-req", type=float, default=8.0, help="wire bytes of a request per 64 B line")
    ap.add_argument("--cxl-data", type=float, default=72.0, help="wire bytes of a data message per 64 B line")
    ap.add_argument("--cxl-ack", type=float, default=8.0)
    ap.add_argument("--bag-sizes", action="store_true", help="pooled designs: MLPerf multi-hot bag sizes (index bytes)")
    ap.add_argument(
        "--pool-bulk",
        action="store_true",
        help="pool designs move rows as bulk transfers (host-DRAM hybrid over PCIe): "
        "8 B index, row payload x (1 + --pci-overhead), no per-row ack",
    )
    ap.add_argument("--pci-overhead", type=float, default=0.10)
    ap.add_argument("--lat-us", type=float, default=0.0, help="added per non-empty phase")
    ap.add_argument("--cache-rows", type=int, default=0, help="mesi: rows a GPU can hold (0 = unlimited)")
    return ap


def main() -> None:
    a = parser().parse_args()
    cols = ["rp", "rh", "w1", "w2", "step", "crit", "MB"]
    print("design," + ",".join(cols) + ",stats")
    for d in a.designs.split(","):
        r = run(a, d)
        extra = " ".join(f"{k}={v:.0f}" for k, v in r.items() if k not in cols and k != "design")
        print(f"{d}," + ",".join(f"{r[c]:.2f}" for c in cols) + "," + extra, flush=True)


if __name__ == "__main__":
    main()
