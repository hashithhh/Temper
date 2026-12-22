import unittest, tempfile
from evaluation.ingest import *


class Archive(unittest.TestCase):
    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "synthetic.zip"
            rows = [
                dict(id=k, status=0, source="fixture", truncated=False, missing_imports=[])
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
                    raw="fixture",
                    truncated=False,
                )

            g["evidence_sha256"] = evidence(
                "prefill", rows, d["calibration/references.json"],
                lambda name: d["calibration/prefill/" + name],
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
            row = dict(
                step=1,
                task=42,
                rewards=[0, 1, 0, 1],
                updated=True,
                tokens=4,
                entropy=1,
                length=1,
                kl=0,
                rollout_s=1,
                update_s=1,
                peak_vram_bytes=1,
            )
            summary = dict(groups=1, tokens=4, updates=1, mean_reward=0.5)
            d["learning/config.json"] = dict(
                order=[42], args=dict(every=4), revision=REV, precision="fp16"
            )
            for folder in ["learning/", "learning/checkpoint-1/"]:
                d[folder + "metrics.jsonl"] = row
                d[folder + "summary.json"] = summary
            for f in [
                "adapter_model.safetensors",
                "adapter_config.json",
                "state.pt",
                "learning.png",
            ]:
                d["learning/checkpoint-1/" + f] = "synthetic placeholder"
            save()
            publish(path, root)
            self.assertTrue((root / "imported/learning.png").exists())
            self.assertIn("mean reward", (root / "STATUS.md").read_text())
            summary["mean_reward"] = 0.9
            save()
            with self.assertRaises(ValueError):
                read(path)
            summary["mean_reward"] = 0.5
            del d["learning/checkpoint-1/state.pt"]
            save()
            with self.assertRaises(ValueError):
                read(path)
            del d["run.log"]
            save()
            with self.assertRaises(ValueError):
                read(path)
