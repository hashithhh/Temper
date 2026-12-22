from pathlib import Path
import json, zipfile, tempfile, unittest
from evaluation.import_laptop import transfer
from gate import REV, ids


class Upload(unittest.TestCase):
    def test_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zpath = root / "fixture.zip"
            with zipfile.ZipFile(zpath, "w") as z:

                def add(k, **kw):
                    z.writestr("answers/" + k + ".json", json.dumps(kw))

                add("system", revision=REV, precision="fp16")
                add(
                    "live/plan", identity=REV + "-fp16", limit=512, batch=2, greedy=True
                )
                for row in json.loads(Path("logs/live-dates.json").read_text())[
                    "selected"
                ]:
                    add(
                        "live/" + row["id"],
                        id=row["id"],
                        code="pass",
                        raw="pass",
                        tokens=1,
                    )
                for k in ids():
                    add(
                        "calibration/prefill/" + k.replace("/", "-"),
                        id=k,
                        raw="pass",
                        revision=REV,
                        template="prefill",
                        device="cuda",
                        truncated=False,
                    )
                add("../unexpected", value=1)
            transfer(zpath, root / "good")
            self.assertEqual(len(list((root / "good/live/base").glob("*.json"))), 183)
            self.assertFalse((root / "unexpected.json").exists())
            self.assertFalse((root / "good/calibration/gate.json").exists())
            with zipfile.ZipFile(zpath, "w") as z:
                pass
            with self.assertRaises(KeyError):
                transfer(zpath, root / "bad")
