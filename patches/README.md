# SimCXL / gem5 Patches

All simulator modifications target **SimCXL** base commit `edddc2054bcdafdc7537b20c99605f2181bda9dc`.

## Use This Patch
- **`patch_final.patch`** — Single clean unified patch combining all simulator changes across 10 files:
  1. **C++ Traffic Generator (`src/cpu/testers/traffic_gen/`):** Adds protobuf-free `CSVTRACE` mode (`CsvTraceGen`) with global `'b'` phase barriers and `BaseTrafficGen::numOutstanding()`.
  2. **Ruby SLICC Protocol (`src/mem/ruby/protocol/CXL_MESI_Two_Level-*.sm`):** Adds `pool_mediated` (`MT_R` `GETX` recall), `pool_mediated_gets` (`MT_RS` `DOWNGRADE` recall, including the `v5` `M/E -> I` stale-copy fix), and COUP-style `commutative` `DELTA` updates (`S_D`, `L1_DELTA`/`L1_DELTA_last`).
  3. **Python Cache Hierarchy (`cxl_mesi_two_level_cache_hierarchy.py`):** Attaches one private Ruby L1 per GPU trace generator and wires `l2_latency`, `pool_mediated`, `pool_mediated_gets`, and `commutative`.

### Apply & Build
```bash
cd /path/to/SimCXL
git checkout edddc2054bcdafdc7537b20c99605f2181bda9dc
git apply /path/to/eecs570-cxl-coherence/patches/patch_final.patch
```

## `history/`
Contains the earlier incremental development snapshots (`v1`–`v5`) superseded by `patch_final.patch`:
- `simcxl-csv-two-accel.patch` (`v1`) — initial `CSVTRACE` + two-accelerator L1 wiring
- `simcxl-v2-barrier-l2lat.patch` (`v2`) — added `'b'` barriers and `l2_latency`
- `simcxl-v3-pool-mediated.patch` (`v3`) — added `pool_mediated` (`MT_R`)
- `simcxl-v4-commutative.patch` (`v4`) — added `pool_mediated_gets` and `commutative` `DELTA`s
- `simcxl-v5-downgrade.patch` (`v5`) — fixed `M/E + Downgrade -> I` stale-copy bug
