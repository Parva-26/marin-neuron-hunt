import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import validate

original_read_text = Path.read_text


def legacy_read_text(self, encoding=None, errors=None):
    return original_read_text(
        self, encoding=encoding or "cp1252", errors=errors
    )


class EncodingTests(unittest.TestCase):
    def test_yaml_utf8_with_legacy_default_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.yaml"
            expected = "Unicode \u201d \u0394 \u2265"
            path.write_text(
                f'label: "{expected}"\n', encoding="utf-8"
            )

            errors = []
            with patch.object(Path, "read_text", legacy_read_text):
                result = validate.load_yaml(path, errors)

            self.assertEqual(errors, [])
            self.assertEqual(result["label"], expected)

    def test_schemas_utf8_with_legacy_default_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            schema_dir = root / "schema"
            schema_dir.mkdir()
            expected = "Unicode \u201d \u0394 \u2265"

            for name in ("explanation", "request", "result"):
                schema = {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "description": expected,
                }
                path = schema_dir / f"{name}.schema.json"
                path.write_text(
                    json.dumps(schema, ensure_ascii=False),
                    encoding="utf-8",
                )

            with patch.object(validate, "ROOT", root):
                with patch.object(Path, "read_text", legacy_read_text):
                    validators = validate.load_schemas()

            for validator in validators.values():
                self.assertEqual(
                    validator.schema["description"], expected
                )


if __name__ == "__main__":
    unittest.main()
