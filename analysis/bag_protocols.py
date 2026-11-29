"""Bag-level embedding communication models: table-wise pooled all-to-all, NMP, and hybrid."""
from __future__ import annotations

import argparse
from typing import Mapping

import numpy as np

from fabric import (
    RH,
    RP,
    W1,
    ByteCosts,
    StepFlows,
    batch_gpu_assignment,
    compute_solo_runs,
    load_indexed_steps,
)
from multihot import MH_SIZES


def pooled_flows(
    a: argparse.Namespace,
    B: ByteCosts | Mapping[str, float],
    dedup: bool,
    to_pool: bool = False,
) -> tuple[list[np.ndarray], dict[str, int]]:
    """Multi-hot bag pooling: table-wise sharded (TorchRec/HugeCTR) or NMP at the pool.

    Each GPU sends bag indices to the table owner (or pool), receives one pooled
    vector per bag, and sends one gradient vector back.
    """
    costs = ByteCosts.coerce(B)
    G = a.gpus
    out: list[np.ndarray] = []
    stats: dict[str, int] = dict(fetch=0, grads=0)

    for i in range(a.first, a.first + a.steps):
        with np.load(a.batches / f"b{i}.npz") as batch, np.load(a.cache / f"b{i}.npz") as cached:
            lengths, indices = batch["lengths"], batch["indices"]
            gpu_arr = cached["gpu"] if "gpu" in cached else None
            if to_pool:
                stats["uniq_rows"] = stats.get("uniq_rows", 0) + len(cached["keys"])
                stats["lookups"] = stats.get("lookups", 0) + int(cached["raw"])

        num_tables, batch_size = lengths.shape
        # Unpack ragged one-hot indices into a (T, B) grid (-1 = missing feature).
        ids = np.full((num_tables, batch_size), -1, np.int64)
        ids[lengths > 0] = indices
        gpu = batch_gpu_assignment(gpu_arr, batch_size, G)

        # Assign tables round-robin to GPUs, largest bags first (ignored when to_pool=True).
        bag_sizes = MH_SIZES if a.bag_sizes else [1] * num_tables
        order = np.argsort(-np.array(bag_sizes), kind="stable")
        owner = np.empty(num_tables, np.int64)
        owner[order] = np.arange(num_tables) % G

        # Charge every non-local (table, GPU) bag exchange in Rh (lookup) and W1 (gradient).
        flows = StepFlows(G)
        for t in range(num_tables):
            dst = G if to_pool else int(owner[t])
            for g in range(G):
                if g == dst:
                    continue
                used_ids = ids[t, (gpu == g) & (ids[t] >= 0)]
                n_exchanges = float(len(np.unique(used_ids)) if dedup else len(used_ids))
                # Forward: 8 B per index in the bag out, one pooled vector back.
                flows.add(RH, g, dst, n_exchanges * 8.0 * bag_sizes[t])
                flows.add(RH, dst, g, n_exchanges * costs.data)
                # Backward: one gradient vector per bag back to owner/pool.
                flows.add(W1, g, dst, n_exchanges * costs.data)
                stats["fetch"] += int(n_exchanges)
                stats["grads"] += int(n_exchanges)
        out.append(flows.matrix)
    return out, stats


def hybrid_flows(
    a: argparse.Namespace,
    B: ByteCosts | Mapping[str, float],
    dedup: bool,
    promote: bool,
) -> tuple[list[np.ndarray], dict[str, float | int]]:
    """NMP CXL pool plus GPU-side caching of whole multi-hot bags with lookahead.

    Uses the one-hot cache: under the MLPerf recipe each one-hot id maps to a fixed
    bag of MH_SIZES[table] rows. promote=False reduces to a pure NMP pool.
    """
    costs = ByteCosts.coerce(B)
    G, S, W = a.gpus, a.steps, a.keep_window
    # Load steps + lookahead window and precompute consecutive solo-GPU runs per bag.
    all_keys, steps = load_indexed_steps(a.cache, a.first, S + W, a.sample, G)
    bag_sizes_by_table = np.array(MH_SIZES, np.int64)
    runs = compute_solo_runs(steps, len(all_keys), W)
    holder = np.full(len(all_keys), -1, np.int64)
    out: list[np.ndarray] = []
    st: dict[str, float | int] = dict(
        bag_uses=0,
        local_uses=0,
        exchanges=0,
        promoted=0,
        recalled=0,
        pool_rows=0,
        lookups=0,
        local_lookups=0,
        resident=0,
    )

    for step, run in zip(steps[:S], runs[:S]):
        rid, bits, n_readers = step.rid, step.bits, step.n_readers
        bag_len = bag_sizes_by_table[step.keys >> a.row_shift]
        # Approximate per-GPU lookup multiplicity when bags are not deduplicated.
        uses_per_gpu = np.ones(len(rid)) if dedup else np.maximum(step.counts / n_readers, 1.0)
        cur_holder = holder[rid]
        sole_gpu = bits.argmax(1)
        solo = n_readers == 1
        hit = solo & (cur_holder == sole_gpu)
        recalled = (cur_holder >= 0) & ~hit

        flows = StepFlows(G)
        # Recall: another GPU needs a held bag, so the holder writes all its rows back.
        flows.gpus_to_pool(RP, np.bincount(cur_holder[recalled], weights=bag_len[recalled], minlength=G) * costs.data)
        flows.pool_to_gpus(RP, np.bincount(cur_holder[recalled], minlength=G) * costs.ctl)
        holder[rid[recalled]] = -1

        # Promotion: fetch a bag's rows to a solo GPU when future solo uses amortize its size.
        promoted = ~hit & solo & promote & (run * uses_per_gpu > bag_len)
        flows.pool_to_gpus(RP, np.bincount(sole_gpu[promoted], weights=bag_len[promoted], minlength=G) * costs.data)
        flows.gpus_to_pool(RP, np.bincount(sole_gpu[promoted], minlength=G) * costs.req)
        holder[rid[promoted]] = sole_gpu[promoted]

        # Uncached bags are pooled in the CXL pool.
        exchanged = ~hit & ~promoted
        for g in range(G):
            sel = exchanged & bits[:, g]
            vecs = float(uses_per_gpu[sel].sum())
            rows_touched = float((uses_per_gpu[sel] * bag_len[sel]).sum())
            flows.roundtrip_pool(RH, g, rows_touched * 8.0, vecs * costs.data)
            flows.gpu_to_pool(W1, g, vecs * costs.data)
            st["exchanges"] += vecs
            st["pool_rows"] += rows_touched

        # Record bag/row traffic stats and peak resident rows held on any GPU.
        local = hit | promoted
        st["bag_uses"] += float((uses_per_gpu[:, None] * bits).sum())
        st["local_uses"] += float(uses_per_gpu[local].sum())
        st["lookups"] += float(((uses_per_gpu * bag_len)[:, None] * bits).sum())
        st["local_lookups"] += float((uses_per_gpu * bag_len)[local].sum())
        st["promoted"] += int(promoted.sum())
        st["recalled"] += int(recalled.sum())

        held = holder >= 0
        if held.any():
            held_rows = bag_sizes_by_table[all_keys[held] >> a.row_shift]
            st["resident"] = max(
                int(st["resident"]),
                int(np.bincount(holder[held], weights=held_rows, minlength=G).max()),
            )
        out.append(flows.matrix)
    return out, st
