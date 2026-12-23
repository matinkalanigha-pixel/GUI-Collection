import tempfile
import unittest
from pathlib import Path

from tools.validate_collection import validate_collection


class CollectionValidatorTests(unittest.TestCase):
    def test_valid_project_folders_and_links_pass(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for project in ("CRIMSON-ASCII-EYES", "ASCII-METRO"):
                (root / project).mkdir()
            (root / "README.md").write_text(
                "[Open folder](CRIMSON-ASCII-EYES/)\n[Open folder](ASCII-METRO/)\n",
                encoding="utf-8",
            )
            self.assertEqual(validate_collection(root), [])

    def test_missing_directory_and_link_are_reported(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "CRIMSON-ASCII-EYES").mkdir()
            (root / "README.md").write_text("[Open folder](CRIMSON-ASCII-EYES/)\n", encoding="utf-8")
            errors = validate_collection(root)
            self.assertTrue(any("ASCII-METRO" in error for error in errors))

    def test_missing_readme_is_reported(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            errors = validate_collection(Path(temp_dir))
            self.assertIn("README.md is missing.", errors)


if __name__ == "__main__":
    unittest.main(verbosity=2)
