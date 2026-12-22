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
                    self.assertTrue(1 <= int(anchor[1:]) <= len(dest.read_text().splitlines()), uri)
                elif anchor and dest.suffix == ".md":
                    headings = re.findall(r"^#+ (.+)$", dest.read_text(), re.M)
                    slugs = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                    self.assertIn(unquote(anchor), slugs, (path, uri))
                links += 1
        self.assertGreater(links, 100)
