#!/usr/bin/env python3
"""Unit and differential parity tests for linkmodel and its protocol modules."""
from __future__ import annotations

import argparse
import copy
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

ANALYSIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ANALYSIS_DIR.parent
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

import fabric
import linkmodel
import multihot as mh
import sample_placement as sp

ALL_DESIGNS = [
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
]

GEM5_PARITY_DESIGNS = [d for d in ALL_DESIGNS if not d.endswith("_keep")]

SAMPLE_DESIGNS = [
    "shard",
    "shard_mig",
    "hyb",
    "hyb_dedup",
    "unc_agg",
    "unc_agg_keep",
    "comm",
    "comm_keep",
    "mesi_pm",
    "mesi_comm",
]


def _make_synthetic_batches(
    batch_dir: Path,
    *,
    steps: int = 10,
    batch_size: int = 64,
    num_tables: int = 26,
    seed: int = 17,
    missing_prob: float = 0.08,
) -> None:
    """Create deterministic table-major one-hot b{i}.npz files."""
    rng = np.random.default_rng(seed)
    batch_dir.mkdir(parents=True, exist_ok=True)
    for i in range(steps):
        valid = rng.random((num_tables, batch_size)) >= missing_prob
        rows = np.zeros((num_tables, batch_size), dtype=np.int64)
        for t in range(num_tables):
            cap = min(mh.MH_ROWS[t], 40 if t % 3 == 0 else 400)
            raw = rng.zipf(1.5, size=batch_size) - 1
            rows[t] = raw % cap
        lengths = valid.astype(np.int32)
        indices = rows[valid].astype(np.int64)
        offsets = np.r_[0, np.cumsum(lengths.ravel())].astype(np.int64)
        np.savez(batch_dir / f"b{i}.npz", indices=indices, offsets=offsets, lengths=lengths)


def _load_head_linkmodel() -> tuple[types.ModuleType, str]:
    """Load HEAD:analysis/linkmodel.py into an isolated module namespace."""
    src = subprocess.check_output(
        ["git", "show", "HEAD:analysis/linkmodel.py"],
        cwd=REPO_ROOT,
        text=True,
    )
    mod = types.ModuleType("linkmodel_head")
    mod.__file__ = str(ANALYSIS_DIR / "linkmodel_head.py")
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod, src


def _make_args(cache: Path, batches: Path | None = None, **overrides) -> argparse.Namespace:
    cli = ["--cache", str(cache)]
    if batches is not None:
        cli += ["--batches", str(batches)]
    ns = linkmodel.parser().parse_args(cli)
    defaults = dict(
        steps=6,
        first=1,
        skip=2,
        gpus=4,
        keep_window=3,
        sample=1,
        gpu_bw=63.0,
        pool_bw=252.0,
        nv_bw=300.0,
        cxl_req=16.0,
        cxl_data=85.0,
        cxl_ack=16.0,
    )
    defaults.update(overrides)
    for k, v in defaults.items():
        setattr(ns, k, v)
    return ns


def _head_args(ns: argparse.Namespace) -> argparse.Namespace:
    """Attach legacy --stale defaults expected by HEAD:analysis/linkmodel.py."""
    h = copy.copy(ns)
    h.stale = False
    h.stale_age = 4
    return h


class TestLinkmodelUnits(unittest.TestCase):
    def test_fluid_empty_and_single_flow(self):
        A = np.array([[True, False], [False, True]])
        cap = np.array([100.0, 200.0])
        self.assertEqual(linkmodel.fluid(np.array([0.0, 0.0]), A, cap), 0.0)
        self.assertAlmostEqual(linkmodel.fluid(np.array([500.0, 400.0]), A, cap), 5.0)

    def test_fluid_max_min_fair_sharing(self):
        A = np.array([[True], [True]])
        cap = np.array([100.0])
        self.assertAlmostEqual(linkmodel.fluid(np.array([100.0, 300.0]), A, cap), 4.0)

    def test_fabric_time_and_latency(self):
        fab = linkmodel.Fabric(2, gpu_bw=10.0, pool_bw=20.0, lat_us=1.5)
        F = np.zeros((3, 3))
        self.assertEqual(fab.time(F), 0.0)
        F[0, 2] = 50_000.0
        self.assertAlmostEqual(fab.time(F), 5.0 + 1.5)

    def test_step_flows_helpers(self):
        sf = fabric.StepFlows(num_gpus=3)
        sf.roundtrip_pool(fabric.RP, 1, out_bytes=10.0, in_bytes=20.0)
        sf.gpus_to_pool(fabric.RH, np.array([1.0, 2.0, 3.0]))
        sf.pool_to_gpus(fabric.RH, np.array([4.0, 5.0, 6.0]))
        sf.roundtrip_peers(fabric.W1, 0, np.array([0.0, 7.0, 8.0]), np.array([0.0, 9.0, 10.0]))
        self.assertEqual(sf.matrix[fabric.RP, 1, 3], 10.0)
        self.assertEqual(sf.matrix[fabric.RP, 3, 1], 20.0)
        np.testing.assert_array_equal(sf.matrix[fabric.RH, :3, 3], [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(sf.matrix[fabric.RH, 3, :3], [4.0, 5.0, 6.0])
        np.testing.assert_array_equal(sf.matrix[fabric.W1, 0, :3], [0.0, 7.0, 8.0])
        np.testing.assert_array_equal(sf.matrix[fabric.W1, :3, 0], [0.0, 9.0, 10.0])

    def test_pick_reader_and_last_active_gpu(self):
        bits = np.array([[False, True, False, True], [True, False, False, False]])
        hashes = np.array([0, 7], dtype=np.int64)
        np.testing.assert_array_equal(linkmodel.pick_reader(bits, hashes, salt=0), [1, 0])
        np.testing.assert_array_equal(linkmodel.pick_reader(bits, hashes, salt=1), [3, 0])
        np.testing.assert_array_equal(fabric.last_active_gpu(bits), [3, 0])

    def test_byte_model_modes(self):
        ns = linkmodel.parser().parse_args(["--cache", "/tmp/dummy"])
        ns.bytes = "gem5"
        self.assertEqual(dict(linkmodel.byte_model(ns, "pool")), dict(req=64.0, data=576.0, ack=64.0, ctl=64.0))

        ns.bytes = "phys"
        ns.row_bytes = 512.0
        ns.nv_overhead = 0.05
        self.assertAlmostEqual(linkmodel.byte_model(ns, "shard")["data"], 512.0 * 1.05)

        ns.pool_bulk = True
        ns.pci_overhead = 0.10
        self.assertAlmostEqual(linkmodel.byte_model(ns, "pool")["data"], 512.0 * 1.10)
        self.assertEqual(linkmodel.byte_model(ns, "pool")["ack"], 0.0)

        ns.pool_bulk = False
        ns.cxl_req, ns.cxl_data, ns.cxl_ack = 16.0, 85.0, 16.0
        cxl = linkmodel.byte_model(ns, "pool")
        self.assertEqual((cxl.req, cxl.data, cxl.ack, cxl.ctl), (128.0, 680.0, 128.0, 128.0))

    def test_unknown_design_raises(self):
        with tempfile.TemporaryDirectory() as td:
            ns = _make_args(Path(td))
            with self.assertRaises(ValueError):
                linkmodel.run(ns, "not_a_real_design")


class TestLinkmodelParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.batches = root / "batches"
        cls.cache = root / "cache"
        _make_synthetic_batches(cls.batches, steps=10, batch_size=64, num_tables=26, seed=17)
        sp.main([
            "--batches", str(cls.batches),
            "--out", str(cls.cache),
            "--policy", "affinity",
            "--steps", "10",
            "--gpus", "4",
            "--passes", "2",
        ])
        cls.head_mod, cls.head_src = _load_head_linkmodel()
        cls.head_script = root / "linkmodel_head_cli.py"
        cls.head_script.write_text(cls.head_src)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _assert_run_parity(self, ns: argparse.Namespace, designs: list[str]) -> None:
        head_ns = _head_args(ns)
        for design in designs:
            with self.subTest(design=design):
                ref = self.head_mod.run(head_ns, design)
                # --stale was intentionally removed, so drop the always-zero stale_hits stat from HEAD.
                ref.pop("stale_hits", None)
                got = linkmodel.run(ns, design)
                self.assertEqual(set(got.keys()), set(ref.keys()))
                for key, ref_val in ref.items():
                    if isinstance(ref_val, str):
                        self.assertEqual(got[key], ref_val)
                    else:
                        np.testing.assert_allclose(got[key], ref_val, rtol=1e-12, atol=1e-12, err_msg=f"{design}.{key}")

    def test_all_designs_phys(self):
        for bag_sizes in (False, True):
            ns = _make_args(self.cache, self.batches, bytes="phys", bag_sizes=bag_sizes)
            self._assert_run_parity(ns, ALL_DESIGNS)

    def test_gem5_byte_model_parity_and_keep_clean_flush(self):
        for bag_sizes in (False, True):
            ns = _make_args(self.cache, self.batches, bytes="gem5", bag_sizes=bag_sizes)
            self._assert_run_parity(ns, GEM5_PARITY_DESIGNS)

        # With the gem5 keep-flush quirk removed, comm_keep under --bytes gem5
        # charges the same fetch/store counts as under --bytes phys.
        ns_phys = _make_args(self.cache, bytes="phys")
        ns_gem5 = _make_args(self.cache, bytes="gem5")
        r_phys = linkmodel.run(ns_phys, "comm_keep")
        r_gem5 = linkmodel.run(ns_gem5, "comm_keep")
        self.assertEqual(r_gem5["fetch"], r_phys["fetch"])
        self.assertEqual(r_gem5["stores"], r_phys["stores"])
        self.assertEqual(r_gem5["kept"], r_phys["kept"])

    def test_pool_bulk_and_latency(self):
        ns = _make_args(self.cache, self.batches, pool_bulk=True, lat_us=1.5)
        self._assert_run_parity(ns, ["unc_agg", "unc_agg_keep", "comm", "comm_keep", "mesi_comm", "nmp", "hyb"])

    def test_mesi_cache_eviction(self):
        ns_cap = _make_args(self.cache, cache_rows=15, steps=8, skip=2)
        self._assert_run_parity(ns_cap, ["mesi_pm", "mesi_comm"])

    def test_subsampling(self):
        ns = _make_args(self.cache, sample=2)
        self._assert_run_parity(ns, SAMPLE_DESIGNS)

    def test_cli_stdout_parity(self):
        designs = ",".join(ALL_DESIGNS)
        common = [
            "--cache", str(self.cache),
            "--batches", str(self.batches),
            "--designs", designs,
            "--steps", "6",
            "--first", "1",
            "--skip", "2",
            "--gpus", "4",
            "--keep-window", "3",
            "--gpu-bw", "63",
            "--pool-bw", "252",
            "--nv-bw", "300",
            "--cxl-req", "16",
            "--cxl-data", "85",
            "--cxl-ack", "16",
            "--bag-sizes",
        ]
        env = dict(**subprocess.os.environ)
        env["PYTHONPATH"] = str(ANALYSIS_DIR) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        ref_out = subprocess.check_output([sys.executable, str(self.head_script), *common], text=True, env=env)
        got_out = subprocess.check_output([sys.executable, str(ANALYSIS_DIR / "linkmodel.py"), *common], text=True, env=env)
        # Strip legacy stale_hits=0 from HEAD output before comparing.
        ref_norm = ref_out.replace(" stale_hits=0", "")
        self.assertEqual(got_out, ref_norm)


if __name__ == "__main__":
    unittest.main()
