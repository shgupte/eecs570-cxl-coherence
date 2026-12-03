# `analysis/` Directory Guide

Everything needed to generate placement caches, gem5 CSV traces, full-batch link-model runs, hardware benchmarks, and the final report lives here.

## Top-Level Core Modules

### Batch I/O & Sample Placement
- `criteo_to_batches.py` — converts raw Criteo 1TB parquet/text data into per-step `.npz` batches.
- `batch_io.py` — loads batches and packs one-hot `(table_id, row_id)` keys.
- `multihot.py` — expands one-hot IDs into MLPerf DLRM-DCNv2 multi-hot bags.
- `placement.py` / `placer.c` — sharing-aware affinity placement policies (NumPy + fast C backend).
- `sample_placement.py` — CLI entry point for generating placed per-step caches (`b<step>.npz`).
- `placement_check.py` — 40-step PyTorch training check proving affinity placement preserves weights and AUC (uses `auc()` from `staleness_train.py`).
- `test_sample_placement.py` — unit and C-vs-Python differential tests.

### Full-Batch Link-Level Model
- `fabric.py` — link capacity matrix, max-min fair (fluid) sharing, wire byte models, step loading.
- `row_protocols.py` — row-level flow models (`shard*`, `unc_agg`, `comm*`, `mesi_pm`, `mesi_comm`).
- `bag_protocols.py` — bag-level flow models (`pooled*`, `nmp*`, `hyb*`).
- `linkmodel.py` — CLI driver running any subset of designs on per-step caches.

---

## Subdirectories

| Folder | Contents |
|---|---|
| `report/` | Final `REPORT.md`/`REPORT.pdf`, `SUMMARY.md`/`SUMMARY.pdf`, figures (`fig_*.png`), `make_figs.py`, and real hardware logs. |
| `traces/` | gem5 CSV trace generators: `gen_step_traces.py` (CXL pool designs) and `gen_shard_traces.py` (sharded all-to-all baselines). |
| `benchmarks/` | Real hardware timing scripts: `gpu_step_bench.py` (A100 compute) and `host_gather_bench.py` + `rowops.c` (36-core host DRAM gather/update). |
| `runners/` | Slurm sweep launchers (`run_*.sh`, `submit_ngpu.sh`) and barrier/stats summarizers (`summarize_step.py`, `summarize_ngpu.py`, `summarize_sweep.py`). |
| `results/` | All saved `results_*.csv` and `results_*.txt` tables from gem5 and `linkmodel.py`. |
| `archive/` | Earlier drafts (`REPORT_2026-11-14.md`, `CAMPAIGN.md`) and superseded/exploratory scripts (`gen_multistep_traces.py`, `gen_ngpu_traces.py`, `reuse_analysis.py`, `step_traffic.py`, `selective_model.py`, `compare_batches.py`, `freshness.py`). |
