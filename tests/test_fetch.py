import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from evaluation.fetch import fetch


class Download(unittest.TestCase):
    def test_integrity(self):
        def response(data, status=200, **headers):
            obj = io.BytesIO(data)
            obj.status = status
            obj.headers = headers
            return obj

        with tempfile.TemporaryDirectory() as folder, patch(
            "urllib.request.urlopen"
        ) as get, patch("time.sleep"):
            path = Path(folder) / "data.gz"
            partial = path.with_suffix(".partial")
            args = (path, "https://example.invalid", hashlib.sha256(b"abcdef").hexdigest())
            get.side_effect = [
                response(b"abc", **{"Content-Length": "6"}),
                response(b"def", 206, **{"Content-Range": "bytes 3-5/6"}),
            ]
            fetch(*args)
            self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=3-")
            self.assertEqual(path.read_bytes(), b"abcdef")
            fetch(*args)
            self.assertEqual(get.call_count, 2)
            path.unlink()
            partial.write_bytes(b"abc")
            get.side_effect = [response(b"abcdef")]
            fetch(*args)
            self.assertEqual(path.read_bytes(), b"abcdef")
            path.unlink()
            get.side_effect = [response(b"invalid")]
            with self.assertRaises(RuntimeError):
                fetch(*args)
            self.assertFalse(path.exists())
            get.side_effect = [response(b"def", 206, **{"Content-Range": "bytes 0-2/6"})]
            with self.assertRaises(ValueError):
                fetch(*args)
            self.assertFalse(path.exists())
