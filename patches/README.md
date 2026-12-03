# SimCXL / gem5 Patch

All simulator modifications target **SimCXL** base commit `edddc2054bcdafdc7537b20c99605f2181bda9dc`.

- **`patch_final.patch`** — Single clean unified patch combining all simulator changes across 10 files:
  1. **C++ Traffic Generator (`src/cpu/testers/traffic_gen/`):** Adds protobuf-free `CSVTRACE` mode (`CsvTraceGen`) with global `b` phase barriers and `BaseTrafficGen::numOutstanding()`.
  2. **Ruby SLICC Protocol (`src/mem/ruby/protocol/CXL_MESI_Two_Level-*.sm`):** Adds `pool_mediated` (`MT_R` `GETX` recall), `pool_mediated_gets` (`MT_RS` `DOWNGRADE` recall, including the `M/E -> I` stale-copy fix), and COUP-style `commutative` `DELTA` updates (`S_D`, `L1_DELTA`/`L1_DELTA_last`).
  3. **Python Cache Hierarchy (`cxl_mesi_two_level_cache_hierarchy.py`):** Attaches one private Ruby L1 per GPU trace generator and wires `l2_latency`, `pool_mediated`, `pool_mediated_gets`, and `commutative`.

### Apply & Build
```bash
cd /path/to/SimCXL
git checkout edddc2054bcdafdc7537b20c99605f2181bda9dc
git apply /path/to/eecs570-cxl-coherence/patches/patch_final.patch
```
