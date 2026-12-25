"""Offline checks; the parser integration test runs after fetch-parser."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

import cld

ROOT = Path(__file__).resolve().parents[1]
PARSER = ROOT / "vendor" / "simai.py"


class TestCLD(unittest.TestCase):
    def test_model_files(self):
        lines = (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines()
        self.assertEqual(len(lines), 6)
        for line in lines:
            digest, relpath = line.split("  ")
            path = ROOT / relpath
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            with np.load(path, allow_pickle=False) as weights:
                for key, arr in weights.items():
                    if key != "names":
                        self.assertTrue(np.isfinite(arr).all(), (relpath, key))
                if "input_w" in weights:
                    self.assertEqual(weights["input_w"].shape, (18, 114, 64))
                    self.assertEqual(weights["names"].shape, (45,))
                else:
                    self.assertEqual(weights["coef"].shape, (672,))
                    self.assertEqual(weights["projection"].shape, (18, 315))

    def test_readout(self):
        # Fixed artificial feature vectors exercise every basis and coefficient block.
        x = [np.linspace(0.1, 2.0, n) for n in (167, 110, 80)]
        x.append(np.linspace(0, 1.5, 105).reshape(7, 15))
        expected = (14.14003943122615, 13.629800789183031, 13.513263181202433)
        for fold, target in enumerate(expected):
            row = cld.readout(13.2, x, fold)
            self.assertAlmostEqual(row["rating"], target, places=9)
            self.assertEqual(tuple(row["terms"]), ("time", "notes", "space", *cld.GROUPS))
            self.assertAlmostEqual(sum(row["terms"].values()), target, places=9)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            cld.predict(np.ones((10, 44)), list(range(44)))
        with self.assertRaises(ValueError):
            cld.predict(np.full((8, 45), np.nan), list(range(45)))
        with self.assertRaises(ValueError):
            cld.predict(np.zeros((12, 45)), list(range(45)), fold=3)

    @unittest.skipUnless(PARSER.exists(), "run python -m cld fetch-parser first")
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            chart = Path(tmp) / "maidata.txt"
            fragment = "1,2,1,2,5,5,5,8,1,2,3,4,1/8-4[8:1],,8,,"
            chart.write_text("&title=Unit test\n&wholebpm=160\n&inote_5=(160){16}"
                             + fragment * 60 + "E\n", encoding="utf8")
            res = cld.predict_file(chart, 5, PARSER)
            self.assertEqual([x["fold"] for x in res["folds"]], [0, 1, 2])
            values = [x["rating"] for x in res["folds"]]
            self.assertAlmostEqual(res["rating"], np.mean(values), places=10)
            np.testing.assert_allclose(values, [14.89477, 14.33908, 14.37721], rtol=0, atol=0.002)
            with self.assertRaises(ValueError):
                cld.predict_file(chart, 4, PARSER)
            with self.assertRaises(ValueError):
                cld.predict_file(chart, 5, chart)


if __name__ == "__main__":
    unittest.main()
