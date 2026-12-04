"""Fetch checksum-verified UCI HAR features; training split only by default."""

import argparse
import hashlib
import io
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile


URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human%2Bactivity%2Brecognition%2Busing%2Bsmartphones.zip"
)
SHA256 = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "UCI HAR Dataset"


def extract_data(archive_path, data_dir=DATA_DIR, include_test=False):
    """Verify the outer archive and extract an explicit list of public files.

    Existing identical files are retained; conflicting local files are rejected.
    No models are trained and no test metrics are calculated.
    """
    archive_path = Path(archive_path)
    with archive_path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError("UCI archive SHA-256 mismatch; no files were extracted.")

    names = ["README.txt", "features.txt", "features_info.txt", "activity_labels.txt"]
    for split in (("train", "test") if include_test else ("train",)):
        names.extend(f"{split}/{prefix}_{split}.txt" for prefix in ("X", "y", "subject"))

    with ZipFile(archive_path) as outer:
        with ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as inner:
            files = [(Path(data_dir) / name, inner.read(f"UCI HAR Dataset/{name}"))
                     for name in names]
    # Check every destination before writing any files.
    for target, content in files:
        if target.exists() and target.read_bytes() != content:
            raise FileExistsError(f"Refusing to overwrite different local data: {target}")
    for target, content in files:
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    return [target for target, _ in files]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a previously downloaded official ZIP.")
    parser.add_argument("--include-test", action="store_true", help="Also extract held-out files.")
    args = parser.parse_args()
    if args.archive:
        paths = extract_data(args.archive, include_test=args.include_test)
    else:
        with tempfile.TemporaryDirectory() as temporary_dir:
            archive = Path(temporary_dir) / "uci-har.zip"
            with urlopen(URL, timeout=120) as response, archive.open("wb") as target:
                shutil.copyfileobj(response, target)
            paths = extract_data(archive, include_test=args.include_test)
    print(f"Verified archive; {len(paths)} files available in {DATA_DIR}")


if __name__ == "__main__":
    main()
