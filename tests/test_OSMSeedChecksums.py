"""Regression tests for portable, line-ending-independent OSM seed hashing."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from topologicpy.ThermalResources import (
    CONSTRUCTION_FILE,
    PROGRAM_FILE,
    load_resources,
    osm_seed_sha256,
)


class TestOSMSeedChecksums(unittest.TestCase):
    def test_unix_and_windows_line_endings_have_identical_hashes(self):
        content = b"OS:Version,\n  3.11.0;\n"
        expected = hashlib.sha256(content).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            seed = Path(tmp) / "seed.osm"
            for ending in (b"\n", b"\r\n"):
                with self.subTest(ending=ending):
                    seed.write_bytes(content.replace(b"\n", ending))
                    self.assertEqual(osm_seed_sha256(seed), expected)
            # A real model change must still change the checksum.
            seed.write_bytes(content.replace(b"3.11.0", b"3.10.0"))
            self.assertNotEqual(osm_seed_sha256(seed), expected)

    def test_resource_catalogue_checks_are_portable_and_strict(self):
        content = b"OS:Version,\n  3.11.0;\n"
        expected = hashlib.sha256(content).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            seed = folder / "seed.osm"
            reference = {
                "schema_version": 1,
                "archetypes": {
                    "OfficeBuilding": {
                        "template": seed.name,
                        "source_sha256": expected,
                    }
                },
            }
            for name in (PROGRAM_FILE, CONSTRUCTION_FILE):
                (folder / name).write_text(json.dumps(reference), encoding="utf-8")
            for ending in (b"\n", b"\r\n"):
                with self.subTest(ending=ending):
                    seed.write_bytes(content.replace(b"\n", ending))
                    programs, constructions = load_resources("OfficeBuilding", assets=folder)
                    self.assertEqual(programs, constructions)

            seed.write_bytes(content.replace(b"3.11.0", b"3.10.0"))
            with self.assertRaisesRegex(ValueError, "OSM seed has changed"):
                load_resources("OfficeBuilding", assets=folder)

            seed.write_bytes(content)
            reference["archetypes"]["OfficeBuilding"]["source_sha256"] = "0" * 64
            (folder / CONSTRUCTION_FILE).write_text(json.dumps(reference), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different OSM seeds"):
                load_resources("OfficeBuilding", assets=folder)


if __name__ == "__main__":
    unittest.main()
