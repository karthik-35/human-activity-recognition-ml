"""Archive integrity and extraction tested without a network or real dataset."""

import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts.download_data import extract_data


class TestDownloadData(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.archive = self.root / "source.zip"
        inner_bytes = io.BytesIO()
        with ZipFile(inner_bytes, "w") as inner:
            for name in ("README.txt", "features.txt", "features_info.txt", "activity_labels.txt"):
                inner.writestr(f"UCI HAR Dataset/{name}", "fixture metadata")
            for split in ("train", "test"):
                for prefix in ("X", "y", "subject"):
                    inner.writestr(f"UCI HAR Dataset/{split}/{prefix}_{split}.txt", "1\n")
            inner.writestr("../../unexpected.txt", "must not be extracted")
        with ZipFile(self.archive, "w") as outer:
            outer.writestr("UCI HAR Dataset.zip", inner_bytes.getvalue())
        self.digest = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        self.output = self.root / "data"

    def test_checksum_mismatch_rejects_before_writing(self):
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            extract_data(self.archive, self.output)
        self.assertFalse(self.output.exists())

    def test_default_extracts_only_explicit_training_and_metadata_files(self):
        with patch("scripts.download_data.SHA256", self.digest):
            files = extract_data(self.archive, self.output)
            self.assertEqual(len(files), 7)
            self.assertEqual(extract_data(self.archive, self.output), files)
        self.assertTrue((self.output / "train/X_train.txt").is_file())
        self.assertFalse((self.output / "test").exists())
        self.assertFalse((self.root / "unexpected.txt").exists())
        self.assertEqual(len(list(self.output.rglob("*.txt"))), 7)

    def test_test_extraction_is_explicit_and_conflicting_files_are_preserved(self):
        with patch("scripts.download_data.SHA256", self.digest):
            self.assertEqual(len(extract_data(self.archive, self.output, include_test=True)), 10)
            target = self.output / "train/y_train.txt"
            target.write_text("local contents")
            with self.assertRaises(FileExistsError):
                extract_data(self.archive, self.output)
            self.assertEqual(target.read_text(), "local contents")
