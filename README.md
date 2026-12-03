# Coherent Caching for a CXL Embedding Pool in Multi-GPU DLRM Training

EECS 570 (Parallel Computer Architecture) project evaluating coherent caching, commutative gradient updates (COUP-style `DELTA`s), and sharing-aware sample placement for multi-GPU DLRM embedding tables hosted in a shared CXL memory pool.

For the full paper, figures, and conclusions, start with **[analysis/report/SUMMARY.md](analysis/report/SUMMARY.md)** or **[analysis/report/REPORT.md](analysis/report/REPORT.md)** (`REPORT.pdf`).

---

## Where to Find Everything

```text
eecs570-cxl-coherence/
├── patches/                     # SimCXL / gem5 simulator modifications
│   ├── patch_final.patch        #   Single unified patch on SimCXL edddc2054b (use this!)
│   ├── README.md                #   How to apply & rebuild gem5.opt
│   └── history/                 #   Earlier incremental snapshots (v1–v5)
│
├── configs/
│   └── cxl-trace.py             # gem5 config: StarNet ports, Ruby hierarchy, CLI protocol flags
│
├── analysis/                    # Core modeling, placement, traces, benchmarks, and results
│   ├── README.md                #   Detailed map of analysis/
│   ├── criteo_to_batches.py     #   Convert raw Criteo data -> per-step .npz batches
│   ├── batch_io.py              #   Batch loading & one-hot key packing
│   ├── multihot.py              #   MLPerf DLRM-DCNv2 multi-hot bag expansion
│   ├── placement.py / placer.c  #   Sharing-aware affinity sample placer (NumPy + C)
│   ├── sample_placement.py      #   CLI driver for placement policies
│   ├── placement_check.py       #   40-step PyTorch check proving placement is lossless
│   ├── test_sample_placement.py #   Unit & differential tests for placement
│   ├── fabric.py                #   Link-level fabric & max-min fair (fluid) bandwidth model
│   ├── row_protocols.py         #   Row-level protocol models (sharded, pool, MESI, COUP)
│   ├── bag_protocols.py         #   Bag-level models (pooled all-to-all, NMP, hybrid)
│   ├── linkmodel.py             #   CLI driver for full-batch link-level model
│   ├── traces/                  #   gem5 CSV trace generators (gen_step_traces.py, gen_shard_traces.py)
│   ├── benchmarks/              #   Real hardware timing (A100 slice + 36-core host gather)
│   ├── runners/                 #   Slurm sweep launchers (run_*.sh) & log summarizers
│   ├── results/                 #   Saved gem5 CSVs & link-model output tables
│   ├── report/                  #   Final REPORT.md/pdf, SUMMARY.md/pdf, figures & make_figs.py
│   └── archive/                 #   Older drafts & exploratory scripts (kept for reference)
│
├── slurm/                       # Slurm sbatch scripts for Great Lakes
│   ├── build_simcxl.sbatch      #   Initial SimCXL build
│   ├── run_cxl_trace.sbatch     #   Single gem5 replay job
│   └── v2/                      #   Full experiment campaign & rebuild scripts
│
├── scripts/                     # Initial two-accelerator trace scripts
├── traces/                      # Small checked-in CSV traces (litmus, two-accel, dp-split)
├── results/                     # Early two-accelerator & dlrm-sim reference outputs
├── dlrm-sim/                    # Early Python traffic counter (TorchRec vs. VI cache)
└── docs/                        # Historical project logs (PROGRESS.md, agent.md)
```

---

## Headline Results (Criteo 1TB, 8 GPUs, 8 CXL Pool Ports)

| Design | gem5 (1/64 sample) | Full Batch (63 GB/s CXL) |
|---|---:|---:|
| Uncacheable CXL pool (CLAY-style baseline) | 75.8 µs | 0.67–0.85 ms (15.7 ms multi-hot) |
| + Affinity sample placement | 41.4 µs | — |
| + Pool-mediated MESI (no cache-to-cache fwd) | 29.2 µs | 0.38 ms |
| **+ Commutative gradient deltas (COUP)** | **23.7 µs (3.2×)** | **0.38 ms** (6.8–12.6 ms multi-hot) |

---

## Quick Start

### 1. Patch and build SimCXL (on Great Lakes)
```bash
cd /path/to/SimCXL
git checkout edddc2054bcdafdc7537b20c99605f2181bda9dc
git apply /path/to/eecs570-cxl-coherence/patches/patch_final.patch
```
Then build `build/X86_CXL_MESI/gem5.opt` with `slurm/build_simcxl.sbatch` (or incremental rebuild with `slurm/v2/rebuild_baseline.sbatch`).

### 2. Run the full-batch link model
```bash
python3 analysis/linkmodel.py --cache <cache_dir> \
  --designs unc_agg,comm_keep,mesi_pm,mesi_comm \
  --gpu-bw 63 --pool-bw 504 --cxl-req 16 --cxl-data 85 --cxl-ack 16
```

### 3. Run unit tests
```bash
python3 -m unittest discover -s analysis -p 'test_*.py'
```
