# Link fabric timing, wire byte costs, flow accumulator, and step-cache loading.

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

# Step phases matching the gem5 trace barriers.
# These are just phases: read rows that werennt updated, read rows that were
# write gardients / deltas, then do any leftover
RP, RH, W1, W2 = 0, 1, 2, 3
NUM_PHASES = 4
_HASH_MULT = np.uint64(0x9E3779B97F4A7C15)
_INF_STEP = 1 << 30


# Wire bytes per row message (request, data payload, ack, coherence control).
@dataclass(frozen=True)
class ByteCosts:

    req: float
    data: float
    ack: float
    ctl: float

    # Accept either a ByteCosts or a dict of the same four fields.
    @classmethod
    def coerce(cls, obj: ByteCosts | Mapping[str, float]) -> ByteCosts:
        if isinstance(obj, cls):
            return obj
        return cls(req=obj["req"], data=obj["data"], ack=obj["ack"], ctl=obj["ctl"])

    # Look up req, data, ack, or ctl by name, as a dict would.
    def __getitem__(self, key: str) -> float:
        return getattr(self, key)

    # Return the four cost field names.
    def keys(self) -> tuple[str, ...]:
        return ("req", "data", "ack", "ctl")


# Return wire byte costs for a given fabric ('shard' or 'pool').
def byte_model(a: argparse.Namespace, fabric: str) -> ByteCosts:
    if a.bytes == "gem5":
        # Ruby message sizes: 8 lines x (8 B req/ack, 72 B data).
        return ByteCosts(req=64.0, data=576.0, ack=64.0, ctl=64.0)
    lines = a.row_bytes / 64.0
    if fabric == "shard":
        # Bulk GPU-to-GPU transfers: 8 B index + row payload, no per-row ack.
        return ByteCosts(req=8.0, data=a.row_bytes * (1 + a.nv_overhead), ack=0.0, ctl=8.0)
    if a.pool_bulk:
        # Host DRAM over PCIe: bulk DMA with no per-line CXL framing.
        return ByteCosts(req=8.0, data=a.row_bytes * (1 + a.pci_overhead), ack=0.0, ctl=8.0)
    # CXL pool: charge per-64 B-line flit sizes across all lines in a row.
    return ByteCosts(
        req=lines * a.cxl_req,
        data=lines * a.cxl_data,
        ack=lines * a.cxl_ack,
        ctl=lines * a.cxl_req,
    )


# Byte-flow matrix of shape (4, G + 1, G + 1) for one step (node G = pool).
class StepFlows:

    # Start an empty byte matrix; node `num_gpus` is the pool.
    def __init__(self, num_gpus: int) -> None:
        self.num_gpus = num_gpus
        self.pool = num_gpus
        self.matrix = np.zeros((NUM_PHASES, num_gpus + 1, num_gpus + 1))

    # Add `nbytes` sent from src to dst in this phase.
    def add(self, phase: int, src: int, dst: int, nbytes: float) -> None:
        self.matrix[phase, src, dst] += nbytes

    # Add bytes one GPU sends to the pool.
    def gpu_to_pool(self, phase: int, gpu: int, nbytes: float) -> None:
        self.matrix[phase, gpu, self.pool] += nbytes

    # Add bytes the pool sends back to one GPU.
    def pool_to_gpu(self, phase: int, gpu: int, nbytes: float) -> None:
        self.matrix[phase, self.pool, gpu] += nbytes

    # Add a per-GPU vector of bytes sent into the pool.
    def gpus_to_pool(self, phase: int, per_gpu_bytes: np.ndarray) -> None:
        self.matrix[phase, : self.num_gpus, self.pool] += per_gpu_bytes

    # Add a per-GPU vector of bytes the pool sends out.
    def pool_to_gpus(self, phase: int, per_gpu_bytes: np.ndarray) -> None:
        self.matrix[phase, self.pool, : self.num_gpus] += per_gpu_bytes

    # Charge a GPU-to-pool request and the pool's reply.
    def roundtrip_pool(self, phase: int, gpu: int, out_bytes: float, in_bytes: float) -> None:
        self.gpu_to_pool(phase, gpu, out_bytes)
        self.pool_to_gpu(phase, gpu, in_bytes)

    # Charge bytes this GPU sends to each peer and the bytes it gets back.
    def roundtrip_peers(
        self, phase: int, gpu: int, out_per_peer: np.ndarray, in_per_peer: np.ndarray
    ) -> None:
        self.matrix[phase, gpu, : self.num_gpus] += out_per_peer
        self.matrix[phase, : self.num_gpus, gpu] += in_per_peer


# Completion time for concurrent flows sharing links under max-min fairness.
def fluid(nbytes: np.ndarray, incidence: np.ndarray, capacity: np.ndarray) -> float:
    remaining = nbytes.astype(float).copy()
    active = remaining > 0
    elapsed = 0.0
    while active.any():
        # Water-filling: repeatedly find the most congested link and lock in
        # its fair-share rate for all unassigned flows traversing it.
        rate = np.zeros(len(remaining))
        link_cap = capacity.astype(float).copy()
        unassigned = active.copy()
        while unassigned.any():
            flows_per_link = incidence[unassigned].sum(0)
            fair_share = np.where(
                flows_per_link > 0, link_cap / np.maximum(flows_per_link, 1), np.inf
            )
            bottleneck = int(fair_share.argmin())
            assigned = unassigned & incidence[:, bottleneck]
            rate[assigned] = fair_share[bottleneck]
            link_cap -= incidence[assigned].sum(0) * fair_share[bottleneck]
            unassigned &= ~assigned
        # Advance to the earliest flow completion, then recompute rates.
        dt = (remaining[active] / rate[active]).min()
        remaining[active] -= rate[active] * dt
        elapsed += dt
        active = remaining > 1e-9
    return elapsed


# Directed link topology: per-GPU up/down links plus pool in/out links.
class Fabric:

    # Build per-GPU up/down links and the pool's in/out links.
    def __init__(self, num_gpus: int, gpu_bw: float, pool_bw: float, lat_us: float) -> None:
        self.num_gpus = num_gpus
        self.lat_us = lat_us
        # Links: up[g]=g, down[g]=G+g, pool-in=2G, pool-out=2G+1; 1 GB/s = 1000 B/us.
        self.cap = np.array([gpu_bw] * (2 * num_gpus) + [pool_bw, pool_bw], float) * 1000.0
        self.pairs = [
            (src, dst)
            for src in range(num_gpus + 1)
            for dst in range(num_gpus + 1)
            if src != dst
        ]
        # Map each directed (src, dst) flow to the two links it traverses (egress + ingress).
        self.incidence = np.zeros((len(self.pairs), 2 * num_gpus + 2), bool)
        for idx, (src, dst) in enumerate(self.pairs):
            self.incidence[idx, src if src < num_gpus else 2 * num_gpus + 1] = True
            self.incidence[idx, num_gpus + dst if dst < num_gpus else 2 * num_gpus] = True

    # Return how long this phase's transfers take, or 0 if nothing moves.
    def time(self, flow_matrix: np.ndarray) -> float:
        # Flatten the phase matrix to active flows and add fixed phase latency if non-empty.
        nbytes = np.array([flow_matrix[src, dst] for src, dst in self.pairs])
        if nbytes.sum() <= 0:
            return 0.0
        return fluid(nbytes, self.incidence, self.cap) + self.lat_us


# One loaded and indexed per-step placement cache.
@dataclass(frozen=True)
class StepData:

    step_idx: int
    keys: np.ndarray
    mask: np.ndarray
    hashes: np.ndarray
    counts: np.ndarray | None
    gpu: np.ndarray | None
    rid: np.ndarray
    bits: np.ndarray
    n_readers: np.ndarray
    hazard: np.ndarray


# Deterministic 24-bit multiplicative hash of packed row keys.
def hash_keys(keys: np.ndarray) -> np.ndarray:
    return (keys.astype(np.uint64) * _HASH_MULT) >> np.uint64(40)


# Deterministically choose one active reader GPU per row.
def pick_reader(bits: np.ndarray, hashes: np.ndarray, salt: int) -> np.ndarray:
    pick = (hashes + salt) % bits.sum(1)
    # Find the column where the running count of set bits first reaches pick + 1.
    return ((np.cumsum(bits, 1) == (pick + 1)[:, None]) & bits).argmax(1)


# Return the highest-indexed True GPU column for each row.
def last_active_gpu(bits: np.ndarray) -> np.ndarray:
    num_gpus = bits.shape[1]
    return num_gpus - 1 - bits[:, ::-1].argmax(1)


# Return per-sample GPU index (contiguous split if cache has no placement).
def batch_gpu_assignment(gpu: np.ndarray | None, batch_size: int, num_gpus: int) -> np.ndarray:
    if gpu is not None:
        return gpu.astype(np.int64)
    return np.arange(batch_size) // (batch_size // num_gpus)


# Load up to `count` step caches and index them into a dense row-ID universe.
def load_indexed_steps(
    cache: Path, first: int, count: int, sample: int, num_gpus: int
) -> tuple[np.ndarray, list[StepData]]:
    # 1. Load each step cache once and optionally subsample rows by key hash.
    raw_steps = []
    for i in range(first, first + count):
        path = cache / f"b{i}.npz"
        if not path.exists():
            break
        with np.load(path) as data:
            keys = data["keys"]
            mask = data["mask"]
            hashes = hash_keys(keys)
            counts = data["counts"] if "counts" in data else None
            gpu = data["gpu"] if "gpu" in data else None
        if sample > 1:
            sel = (hashes % np.uint64(sample)) == 0
            keys, mask, hashes = keys[sel], mask[sel], hashes[sel]
            if counts is not None:
                counts = counts[sel]
        raw_steps.append((i, keys, mask, hashes.astype(np.int64), counts, gpu))

    # 2. Assign every unique key a dense row ID (rid) and tag step-to-step hazards.
    all_keys = np.unique(np.concatenate([r[1] for r in raw_steps]))
    steps: list[StepData] = []
    prev_rid = np.array([], np.int64)
    gpu_cols = np.arange(num_gpus)
    for i, keys, mask, hashes, counts, gpu in raw_steps:
        rid = np.searchsorted(all_keys, keys)
        bits = ((mask[:, None] >> gpu_cols) & 1).astype(bool)
        steps.append(
            StepData(
                step_idx=i,
                keys=keys,
                mask=mask,
                hashes=hashes,
                counts=counts,
                gpu=gpu,
                rid=rid,
                bits=bits,
                n_readers=bits.sum(1),
                hazard=np.isin(rid, prev_rid),
            )
        )
        prev_rid = rid
    return all_keys, steps


# For each step, count consecutive solo-GPU uses of a row with gaps <= `window`.
def compute_solo_runs(steps: list[StepData], num_rows: int, window: int) -> list[np.ndarray]:
    next_run = np.zeros(num_rows, np.int64)
    next_mask = np.zeros(num_rows, np.uint8)
    next_step = np.full(num_rows, _INF_STEP)
    runs: list[np.ndarray] = [np.empty(0, np.int64)] * len(steps)

    # Walk backward through steps so each step sees future reuse by the same sole GPU.
    for j in range(len(steps) - 1, -1, -1):
        step = steps[j]
        rid = step.rid
        solo = step.n_readers == 1
        continues = solo & (next_mask[rid] == step.mask) & (next_step[rid] - j <= window)
        run = np.where(solo, 1 + np.where(continues, next_run[rid], 0), 0)
        runs[j] = run
        next_run[rid] = run
        next_mask[rid] = step.mask
        next_step[rid] = j
    return runs
