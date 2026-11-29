"""Regression tests for SAE Markdown report validation."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import validate


class TestSAEValidation(unittest.TestCase):
    def validate_file(self, relative_path, content="# Report"):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            for folder in ("explanations", "requests", "results", "examples"):
                (root / folder).mkdir()

            path = root / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

            schemas = validate.load_schemas()
            output = io.StringIO()

            with patch.object(validate, "ROOT", root):
                with patch.object(validate, "load_schemas", return_value=schemas):
                    with redirect_stdout(output):
                        status = validate.main()

            return status, output.getvalue()

    def test_sae_markdown_allowed(self):
        status, _ = self.validate_file("explanations/sae/report.md")
        self.assertEqual(status, 0)

    def test_neuron_markdown_rejected(self):
        status, output = self.validate_file("explanations/L57/report.md")
        self.assertEqual(status, 1)
        self.assertIn("explanation files must end in .yaml", output)

    def test_nested_markdown_rejected(self):
        status, _ = self.validate_file("explanations/sae/nested/report.md")
        self.assertEqual(status, 1)

    def test_other_sae_extensions_rejected(self):
        status, _ = self.validate_file("explanations/sae/report.txt")
        self.assertEqual(status, 1)

    def test_invalid_neuron_yaml_rejected(self):
        status, _ = self.validate_file("explanations/L57/L57-N1.yaml", "{}")
        self.assertEqual(status, 1)


if __name__ == "__main__":
    unittest.main()
