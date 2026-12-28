"""Regressioni degli script di misura (python -m unittest discover -s tests -p test_benchmarks.py)."""
import sys
import json
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
import pandas as pd
import analyze
import run_benchmarks as runner


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(version="omp", threads=4, schedule="static",
                        chunk=0, tile=0, K=1000, m=10, iterations=10)
        self.row = dict(version="omp", threads="4", schedule="static",
                        chunk="0", tile="3", K="1000", m="10", iterations="10",
                        S="3", width="96", height="96", pixels="9216",
                        clusters="1024", t_lab="0.001", t_init="0.001",
                        t_assign="0.02", t_update="0.01", t_conn="0.002",
                        t_slic="0.035", cpu_lab="0.003", cpu_slic="0.09",
                        checksum="abcdef0123456789")

    def test_validate_row(self):
        runner.validate_row(self.row, self.cfg)
        for key, value in (("threads", "2"), ("K", "500"), ("tile", "4"),
                           ("t_slic", "0"), ("t_lab", "nan"),
                           ("cpu_slic", "-1"), ("checksum", "invalid")):
            with self.subTest(key=key):
                with self.assertRaises(RuntimeError):
                    runner.validate_row(dict(self.row, **{key: value}), self.cfg)

    def test_paired_bootstrap(self):
        rng = np.random.default_rng(42)
        seq = np.array([3., 8., 1., 5., 10.])
        lo, hi = analyze.bootstrap_speedup_ci(seq, seq / 2, 200, rng)
        self.assertEqual((lo, hi), (2., 2.))

    def test_portable_thread_list(self):
        self.assertEqual(runner.resolve_threads("one_and_cores", 15, [5, 10]), [1, 15])
        self.assertEqual(runner.resolve_threads("one_and_cores", 1, []), [1])

    def test_reject_incomplete_repetitions(self):
        template = dict(experiment="scaling", image="image.png", session="test",
                        layout="SOA", vectorization="EXPLICIT", version="omp",
                        threads=4, schedule="static", chunk=0, tile=3, K=1000,
                        m=10, iterations=10, requested_chunk=0, requested_tile=0,
                        checksum_ok=1, checksum="abcdef0123456789", t_lab=1,
                        t_init=1, t_assign=2, t_update=2, t_conn=1, t_slic=6, t_total=7)
        seq = dict(template, version="seq", threads=1, schedule="none", tile=0)
        frame = pd.DataFrame([dict(template, rep=0), dict(seq, rep=0), dict(seq, rep=1)])
        with self.assertRaises(SystemExit):
            analyze.validate_data(frame)

    def test_reject_incompatible_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            paths = [d / ("scaling_%s.csv" % tag) for tag in ("a", "b")]
            for tag, sha in (("a", "first"), ("b", "second")):
                (d / ("system_%s.json" % tag)).write_text(json.dumps({
                    "commit": "same-commit",
                    "immagini": [{"file": "bench.png", "sha256": sha}]
                }), encoding="utf-8")
            with self.assertRaises(SystemExit):
                analyze.validate_provenance(paths)

    def test_reject_wrong_checksum(self):
        # Anche un singolo esito di correttezza negativo invalida i dati.
        with self.assertRaises(SystemExit):
            analyze.validate_data(pd.DataFrame({"checksum_ok": [0]}))


if __name__ == "__main__":
    unittest.main()
