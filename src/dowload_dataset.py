"""Download the SpaceNet 3 TACO dataset from Hugging Face into data/raw/."""

from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "isp-uv-es/spacenet3-taco"


def main() -> None:
    local_dir = Path("data/raw")
    local_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {REPO_ID} -> {local_dir.resolve()}")
    print("This is ~9.27 GB. It will resume if interrupted.\n")

    path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(local_dir),
    )

    print(f"\nDone. Files at: {path}")

    # Quick sanity check: list top-level contents and total size
    total_bytes = 0
    for p in local_dir.rglob("*"):
        if p.is_file():
            total_bytes += p.stat().st_size

    print(f"Total size: {total_bytes / 1e9:.2f} GB")
    print("\nTop-level files:")
    for p in sorted(local_dir.iterdir()):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
