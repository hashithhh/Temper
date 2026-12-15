"""Reject missing relative documentation targets from the release tree."""
from pathlib import Path
import re
import unittest
from urllib.parse import unquote


class ReleaseLinks(unittest.TestCase):
    def test_paths(self):
        root = Path.cwd()
        links = 0
        for path in [*Path(".").glob("*.md"), *Path("docs").glob("*.md")]:
            for uri in re.findall(r"\]\(([^)\s]+)\)", path.read_text()):
                if uri.startswith(("https://","http://","#")):
                    continue
                name, _, anchor = uri.partition("#")
                dest = (path.parent / unquote(name)).resolve()
                self.assertTrue(dest.is_relative_to(root) and dest.exists(), (path, uri))
                if re.fullmatch("L[0-9]+", anchor):
                    self.assertLessEqual(int(anchor[1:]), len(dest.read_text().splitlines()), uri)
                links += 1
        self.assertGreater(links, 100)
