import tempfile
import unittest
from pathlib import Path

from basketball.json_io import read_json, write_json


class JsonTests(unittest.TestCase):
    def test_formats_and_failed_replacement(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested/data.json"
            write_json(path, ["球"])
            self.assertIn("球", path.read_text())
            write_json(path, ["球"], ensure_ascii=True)
            self.assertTrue(path.read_text().isascii())
            with self.assertRaises(TypeError):
                write_json(path, object())
            self.assertEqual(read_json(path), ["球"])
            self.assertEqual(list(path.parent.iterdir()), [path])
