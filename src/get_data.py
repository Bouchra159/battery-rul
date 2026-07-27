"""Extract the NASA Battery Data Set .mat files from the downloaded archive.

Download (once, ~210 MB) from the NASA Prognostics Center of Excellence:
  https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip
Save it as data/battery_dataset.zip, then run this script to unpack the cell
.mat files under data/. The raw zip and extracted folders are git-ignored;
only lightweight derived results are committed.
"""
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ARCHIVE = DATA_DIR / "battery_dataset.zip"


def main() -> None:
    if not ARCHIVE.exists():
        raise FileNotFoundError(
            f"{ARCHIVE} not found. Download the NASA Battery Data Set zip "
            "(see this file's docstring) and place it there first.")
    with zipfile.ZipFile(ARCHIVE) as z:
        z.extractall(DATA_DIR)
    # The NASA archive nests per-batch zips; extract those too.
    for nested in sorted(DATA_DIR.rglob("*.zip")):
        if nested.resolve() == ARCHIVE.resolve():
            continue
        try:
            with zipfile.ZipFile(nested) as z:
                z.extractall(nested.parent)
        except zipfile.BadZipFile:
            print(f"  warning: could not open {nested.name}")
    found = list(DATA_DIR.rglob("*.mat"))
    print(f"extracted {len(found)} .mat files")
    for b in ("B0005", "B0006", "B0007", "B0018"):
        hit = list(DATA_DIR.rglob(f"{b}.mat"))
        print(f"  {b}: {'OK ' + str(hit[0].relative_to(DATA_DIR)) if hit else 'MISSING'}")


if __name__ == "__main__":
    main()
