"""Download and extract the SpaceNet 3 dataset (cozip/TACO) into data/raw/.

One-shot: run it once and everything is ready.

- If both DATA/ folders are already complete, exits immediately (idempotent).
- Otherwise downloads the full snapshot from Hugging Face (already-cached
  files are not re-fetched over the network) and extracts both archives,
  deleting the ZIPs after a successful extraction.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "isp-uv-es/spacenet3-taco"

ARCHIVES: list[tuple[str, str]] = [
    ("spacenet3.0000.zip", "spacenet3"),
    ("spacenet3_test/spacenet3_test.0000.zip", "spacenet3_test"),
]


def _is_ready(extract_dir: Path) -> bool:
    """True if DATA/ exists and has at least one sample folder."""
    data_dir = extract_dir / "DATA"
    return data_dir.is_dir() and any(p.is_dir() for p in data_dir.iterdir())


def _count(extract_dir: Path) -> int:
    data_dir = extract_dir / "DATA"
    if not data_dir.is_dir():
        return 0
    return sum(1 for p in data_dir.iterdir() if p.is_dir())


def _report(local_dir: Path) -> None:
    print("\n=== Summary ===")
    for _, extract_rel in ARCHIVES:
        print(f"  {extract_rel}: {_count(local_dir / extract_rel)} samples")
    total = sum(p.stat().st_size for p in local_dir.rglob("*") if p.is_file())
    print(f"  Total size in {local_dir}: {total / 1e9:.2f} GB")


def main() -> None:
    local_dir = Path("data/raw")
    local_dir.mkdir(parents=True, exist_ok=True)

    # Fast path: everything already ready
    if all(_is_ready(local_dir / e) for _, e in ARCHIVES):
        print(f"Dataset already extracted in {local_dir.resolve()}. Nothing to do.")
        _report(local_dir)
        return

    # Download the full snapshot (cached files are reused, not re-downloaded)
    print(f"Downloading {REPO_ID} -> {local_dir.resolve()}")
    print("~9.27 GB total; cached files are reused, not re-fetched.\n")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(local_dir),
    )
    print("\nDownload complete.")

    # Extract each archive and remove the ZIP
    for zip_rel, extract_rel in ARCHIVES:
        zip_path = local_dir / zip_rel
        extract_dir = local_dir / extract_rel

        if _is_ready(extract_dir):
            print(f"[skip] {extract_dir} already extracted.")
            if zip_path.exists():
                zip_path.unlink()
            continue

        if not zip_path.exists():
            raise FileNotFoundError(f"Expected {zip_path} after download.")

        print(f"[extract] {zip_path.name} -> {extract_dir}")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)

        if not _is_ready(extract_dir):
            raise RuntimeError(
                f"Extraction of {zip_path.name} did not produce DATA/ in {extract_dir}"
            )

        print(f"  OK ({_count(extract_dir)} samples). Deleting ZIP.")
        zip_path.unlink()

    _report(local_dir)


if __name__ == "__main__":
    main()
