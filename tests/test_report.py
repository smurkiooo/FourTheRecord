import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from scripts.report_rankers import report


class ReportTests(unittest.TestCase):
    def test_paired_contrasts_and_listener_mismatch(self):
        names = ["dense32"] + [f"{t}_{v}" for t in ("rqvae", "simhash", "semantic_ids")
                               for v in ("codes", "raw_codes", "shuffled")]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name in names:
                path = root / name
                path.mkdir()
                hits = int(name.endswith("_codes") and not name.endswith("_raw_codes"))
                np.save(path / "test_users.npy", [[9, hits, 2]])
                result = dict(test_targets=2, test_hr20=hits/2, catalog=30, seed=17,
                              training_targets=128, queries="paired", package_bytes=100)
                (path / "results.json").write_text(json.dumps(result))
            out = io.StringIO()
            with redirect_stdout(out):
                report(root, "test")
            self.assertIn("| rqvae | raw_codes | +50.000 | [+50.000, +50.000] |", out.getvalue())
            np.save(root / names[-1] / "test_users.npy", [[10, 0, 2]])
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "Unpaired"):
                report(root, "test")
