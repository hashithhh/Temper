import unittest, tempfile
from ingest import *


class Archive(unittest.TestCase):
    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "synthetic.zip"
            rows = [
                dict(id=k, status=0, source="", truncated=False, missing_imports=[])
                for k in IDS
            ]
            g = dict(
                **summarize(rows, IDS),
                revision=REV,
                template="prefill",
                nonce="fixture",
            )
            d = {
                "run.log": "fixture",
                "audit/dedup.json": {},
                "calibration/references.json": dict.fromkeys(IDS, 0),
                "calibration/gate.json": g,
                "calibration/prefill/diagnostics.json": g,
                "calibration/prefill/scores.json": rows,
            }
            for k in IDS:
                d["calibration/prefill/" + k.replace("/", "-") + ".json"] = dict(
                    id=k,
                    revision=REV,
                    template="prefill",
                    device="cuda",
                    raw="",
                    truncated=False,
                )

            def save():
                with zipfile.ZipFile(path, "w") as z:
                    for k, v in d.items():
                        z.writestr("Temper-results/" + k, json.dumps(v))

            save()
            publish(path, root)
            publish(path, root)
            self.assertTrue((root / "imported/calibration.png").exists())
            self.assertEqual(
                (root / "README.md").read_text().count("## Imported calibration"), 1
            )
            for bad in [float("nan"), float("inf"), "0", 1]:
                rows[0]["status"] = bad
                save()
                with self.assertRaises(ValueError):
                    read(path)
            rows[0]["status"] = 0
            del d["run.log"]
            save()
            with self.assertRaises(ValueError):
                read(path)
