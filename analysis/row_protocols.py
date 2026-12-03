# Row-level embedding communication models: sharded all-to-all, software pool, and MESI.

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping

import numpy as np

from fabric import (
    RH,
    RP,
    W1,
    W2,
    ByteCosts,
    StepFlows,
    batch_gpu_assignment,
    compute_solo_runs,
    last_active_gpu,
    load_indexed_steps,
    pick_reader,
)


# Return each table's length as one past the largest row id seen in the cache.
def _table_lengths_from_cache(cache: Path) -> np.ndarray:
    files = sorted(cache.glob("b*.npz"))
    return np.max([np.load(f)["rowmax"] for f in files], axis=0) + 1


# Count un-deduplicated lookups per (row, GPU) from a raw one-hot batch.
def _raw_lookup_counts(
    batch_path: Path,
    keys: np.ndarray,
    gpu_map: np.ndarray | None,
    num_gpus: int,
    row_shift: int,
) -> np.ndarray:
    with np.load(batch_path) as batch:
        lengths, indices = batch["lengths"], batch["indices"]
    num_tables, batch_size = lengths.shape
    valid = lengths > 0
    gpu = batch_gpu_assignment(gpu_map, batch_size, num_gpus)
    lookup_keys = (
        np.repeat(np.arange(num_tables, dtype=np.int64), valid.sum(1)) << row_shift
    ) | indices
    lookup_gpus = np.broadcast_to(gpu, (num_tables, batch_size))[valid]

    idx = np.searchsorted(keys, lookup_keys)
    idx[idx >= len(keys)] = 0
    hit = keys[idx] == lookup_keys
    counts = np.zeros((len(keys), num_gpus), np.int64)
    np.add.at(counts, (idx[hit], lookup_gpus[hit]), 1)
    return counts


# GPU-to-GPU sharded all-to-all: static row blocks (shard_sq/shard) or migration.
def shard_flows(
    a: argparse.Namespace, B: ByteCosts | Mapping[str, float], mode: str
) -> tuple[list[np.ndarray], dict[str, int]]:
    costs = ByteCosts.coerce(B)
    G = a.gpus
    tlen = _table_lengths_from_cache(a.cache)
    mig = mode == "shard_mig"

    # Migration replays from step 0 so cur_owner reflects prior row moves.
    first, count = (0, a.first + a.steps) if mig else (a.first, a.steps)
    all_keys, steps = load_indexed_steps(a.cache, first, count, a.sample, G)

    cur_owner = np.full(len(all_keys), -1, np.int64)
    row_mask = (1 << a.row_shift) - 1
    gpu_cols = np.arange(G)
    out: list[np.ndarray] = []
    stats = dict(moved=0, fetch=0, grads=0)

    # Decode each packed key into (table, row) and compute its static block owner.
    for step in steps:
        keys, bits, hazard, rid = step.keys, step.bits, step.hazard, step.rid
        table = keys >> a.row_shift
        row = keys & row_mask
        rows_per_gpu = (tlen[table] + G - 1) // G
        static_owner = (row // rows_per_gpu).astype(np.int64)

        if mig:
            # Keep a row on its current owner if that GPU uses it; else migrate to an active reader.
            read_owner = np.where(cur_owner[rid] >= 0, cur_owner[rid], static_owner)
            stay = bits[np.arange(len(keys)), read_owner]
            write_owner = np.where(stay, read_owner, pick_reader(bits, step.hashes, step.step_idx))
            cur_owner[rid[~stay]] = write_owner[~stay]
            if step.step_idx < a.first:
                continue
            # A migrating row is still fetched from its old owner by its new owner,
            # but only non-owners send gradients to write_owner.
            rd_mask = bits & ((write_owner[:, None] != gpu_cols) | ~stay[:, None])
            wr_mask = bits & (write_owner[:, None] != gpu_cols)
            weights = None
            stats["moved"] += int((~stay).sum())
        else:
            # Static sharding: every non-owner reader fetches from and sends gradients to static_owner.
            read_owner = write_owner = static_owner
            rd_mask = wr_mask = bits & (static_owner[:, None] != gpu_cols)
            weights = (
                _raw_lookup_counts(a.batches / f"b{step.step_idx}.npz", keys, step.gpu, G, a.row_shift)
                if mode == "shard_sq"
                else None
            )

        # Charge forward reads (Rp/Rh) from read_owner and gradient writes (W1) to write_owner.
        flows = StepFlows(G)
        for g in range(G):
            rd = rd_mask[:, g]
            wr = wr_mask[:, g]
            w = None if weights is None else weights[:, g]
            for ph in (RP, RH):
                sel = rd & (hazard == bool(ph))
                c = np.bincount(
                    read_owner[sel], weights=None if w is None else w[sel], minlength=G
                ).astype(float)
                flows.roundtrip_peers(ph, g, c * costs.req, c * costs.data)
            c = np.bincount(
                write_owner[wr], weights=None if w is None else w[wr], minlength=G
            ).astype(float)
            flows.roundtrip_peers(W1, g, c * costs.data, c * costs.ack)
            stats["fetch"] += int(rd.sum() if w is None else w[rd].sum())
            stats["grads"] += int(wr.sum() if w is None else w[wr].sum())
        out.append(flows.matrix)
    return out, stats


# Software-managed CXL pool (unc_agg / comm), optionally with lookahead keep.
def pool_flows(
    a: argparse.Namespace,
    B: ByteCosts | Mapping[str, float],
    mode: str,
    keep: bool,
) -> tuple[list[np.ndarray], dict[str, int]]:
    costs = ByteCosts.coerce(B)
    G, S = a.gpus, a.steps
    lookahead = a.keep_window if keep else 0
    all_keys, steps = load_indexed_steps(a.cache, a.first, S + lookahead, a.sample, G)

    # Precompute per-row gradient aggregators (for unc_agg) and lookahead solo runs (for keep).
    aggregators = [pick_reader(step.bits, step.hashes, j) for j, step in enumerate(steps)]
    runs = compute_solo_runs(steps, len(all_keys), a.keep_window) if keep else None
    holder = np.full(len(all_keys), -1, np.int64)
    out: list[np.ndarray] = []
    stats = dict(fetch=0, stores=0, kept=0)

    for j, step in enumerate(steps[:S]):
        bits, n_readers, hazard = step.bits, step.n_readers, step.hazard
        cur_holder = holder[step.rid]
        agg = aggregators[j]
        # Defer writeback when the same sole GPU reuses the row within keep_window.
        defer = (runs[j] > 1) if keep else np.zeros(len(step.rid), bool)
        flows = StepFlows(G)

        for g in range(G):
            # Forward reads: skip rows already kept locally by GPU g.
            mine = bits[:, g]
            held_here = mine & (cur_holder == g) & keep
            rd = mine & ~held_here
            for ph in (RP, RH):
                count = float((rd & (hazard == bool(ph))).sum())
                flows.roundtrip_pool(ph, g, count * costs.req, count * costs.data)

            if mode == "comm":
                # Commutative pool: every non-deferred reader sends one delta in W1.
                w1 = mine & ~defer
                w2_count = 0.0
                mailbox_reads = 0.0
            else:
                # unc_agg: non-aggregators write gradients to pool mailboxes in W1;
                # the aggregator reads the other (n_readers - 1) mailboxes and writes the row in W2.
                is_agg = mine & (agg == g)
                w1 = mine & ~is_agg
                agg_write = is_agg & ~defer
                w2_count = float(agg_write.sum())
                mailbox_reads = float((n_readers[agg_write] - 1).sum())

            w1_count = float(w1.sum())
            flows.roundtrip_pool(W1, g, w1_count * costs.data, w1_count * costs.ack)
            flows.roundtrip_pool(
                W2,
                g,
                w2_count * costs.data + mailbox_reads * costs.req,
                w2_count * costs.ack + mailbox_reads * costs.data,
            )

            stats["fetch"] += int(rd.sum())
            stats["stores"] += int(w1_count + w2_count)
            stats["kept"] += int((held_here & defer).sum())

        # A row stays held only if a single GPU used it this step.
        holder[step.rid] = np.where(n_readers == 1, bits.argmax(1), -1)
        out.append(flows.matrix)
    return out, stats


# MESI through the pool (with optional commutative deltas and LRU capacity).
def mesi_flows(
    a: argparse.Namespace,
    B: ByteCosts | Mapping[str, float],
    deltas: bool = True,
) -> tuple[list[np.ndarray], dict[str, int]]:
    costs = ByteCosts.coerce(B)
    G, S = a.gpus, a.steps
    all_keys, steps = load_indexed_steps(a.cache, a.first, S, a.sample, G)

    holder = np.full(len(all_keys), -1, np.int64)
    last_used = np.zeros(len(all_keys), np.int64)
    out: list[np.ndarray] = []
    stats = dict(fetch=0, deltas=0, recalls=0, hits=0, evict=0, resident=0)

    for j, step in enumerate(steps):
        rid, bits, n_readers, hazard = step.rid, step.bits, step.n_readers, step.hazard
        flows = StepFlows(G)

        # Enforce finite GPU cache capacity via LRU writeback of modified rows.
        if a.cache_rows:
            for g in range(G):
                held = np.flatnonzero(holder == g)
                room = a.cache_rows - int(bits[:, g].sum())
                if len(held) > room:
                    evicted = held[np.argsort(last_used[held])[: len(held) - max(room, 0)]]
                    holder[evicted] = -1
                    flows.roundtrip_pool(RP, g, len(evicted) * costs.data, len(evicted) * costs.ack)
                    stats["evict"] += len(evicted)

        # Partition rows: solo cache hit, solo cold miss, recall from prior owner, or shared.
        cur_holder = holder[rid]
        first_gpu = bits.argmax(1)
        solo = n_readers == 1
        hit_only = solo & (cur_holder == first_gpu)
        fresh = solo & (cur_holder < 0)
        recall = (cur_holder >= 0) & ~hit_only
        shared = ~hit_only & ~fresh

        for ph in (RP, RH):
            in_phase = hazard == bool(ph)
            # Recall: control to the holder, dirty data back to the pool.
            rec_counts = np.bincount(cur_holder[recall & in_phase], minlength=G).astype(float)
            flows.pool_to_gpus(ph, rec_counts * costs.ctl)
            flows.gpus_to_pool(ph, rec_counts * costs.data)
            # First reader of an unowned shared row is granted E, then downgraded.
            downgrade = (cur_holder < 0) & (n_readers >= 2) & in_phase
            dg_counts = np.bincount(first_gpu[downgrade], minlength=G).astype(float)
            flows.pool_to_gpus(ph, dg_counts * costs.ctl)
            flows.gpus_to_pool(ph, dg_counts * costs.ctl)

        # Charge per-GPU read fetches (Rp/Rh) and shared-row updates (W1).
        reader_order = np.cumsum(bits, 1)
        for g in range(G):
            # Skip solo cache hits and rows GPU g already held before recall.
            mine = bits[:, g] & ~hit_only
            own_hit = mine & (cur_holder == g)
            rd = mine & ~own_hit
            for ph in (RP, RH):
                count = float((rd & (hazard == bool(ph))).sum())
                flows.roundtrip_pool(ph, g, count * costs.req, count * costs.data)

            mine_shared = bits[:, g] & shared
            n_shared = float(mine_shared.sum())
            if deltas:
                # Commutative updates: every sharer sends one delta to the pool.
                flows.roundtrip_pool(W1, g, n_shared * costs.data, n_shared * costs.ack)
            else:
                # Plain MESI through the pool: writers pass ownership in GPU order;
                # the last writer keeps the row modified.
                hands_on = float((mine_shared & (reader_order[:, g] < n_readers)).sum())
                receives = float((mine_shared & (reader_order[:, g] > 1)).sum())
                flows.roundtrip_pool(
                    W1,
                    g,
                    hands_on * costs.data + n_shared * costs.ctl,
                    receives * costs.data + n_shared * costs.ctl,
                )

            stats["fetch"] += int(rd.sum())
            stats["deltas"] += int(n_shared)
            stats["hits"] += int((bits[:, g] & hit_only).sum() + own_hit.sum())

        # Update directory state, LRU timestamps, and peak resident rows per GPU.
        stats["recalls"] += int(recall.sum())
        holder[rid[fresh]] = first_gpu[fresh]
        # With deltas, shared rows return to pool (-1); plain MESI leaves the last writer as owner.
        holder[rid[shared]] = -1 if deltas else last_active_gpu(bits[shared])
        last_used[rid] = j
        stats["resident"] = max(
            stats["resident"],
            int(np.bincount(holder[holder >= 0], minlength=G).max()),
        )
        out.append(flows.matrix)
    return out, stats
