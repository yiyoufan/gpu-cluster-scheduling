"""Download the raw trace data into data/raw/ (never committed to git).

Usage (run from the repo root):
    python scripts/download_data.py                    # 5 core Alibaba tables + Helios
    python scripts/download_data.py --all              # also the 2 large telemetry tables
    python scripts/download_data.py --only pai_job_table pai_machine_spec
    python scripts/download_data.py --no-helios
    python scripts/download_data.py --keep-archives    # keep the .tar.gz files

Safe to re-run: tables whose CSV already exists are skipped.
Sources:
    Alibaba PAI GPU trace: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020
    Helios (SenseTime):    https://github.com/S-Lab-System-Group/HeliosData
"""

import argparse
import hashlib
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALI_DIR = ROOT / "data" / "raw" / "alibaba"
HELIOS_DIR = ROOT / "data" / "raw" / "helios"

ALI_TABLE_URL = "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2020GPUTraces/{name}.tar.gz"
ALI_HEADER_URL = (
    "https://raw.githubusercontent.com/alibaba/clusterdata/master/"
    "cluster-trace-gpu-v2020/data/{name}.header"
)
HELIOS_URL = "https://github.com/S-Lab-System-Group/HeliosData/raw/master/data.zip"

# Compressed sizes from the Alibaba README: 60M, 34M, 53M, 32K, 663M
CORE_TABLES = [
    "pai_job_table",
    "pai_task_table",
    "pai_group_tag_table",
    "pai_machine_spec",
    "pai_instance_table",
]
# Per-instance and per-machine telemetry (388M, 198M); not needed for the base model
EXTRA_TABLES = ["pai_sensor_table", "pai_machine_metric"]

# SHA-256 of each archive, as listed in the Alibaba README
ARCHIVE_SHA256 = {
    "pai_group_tag_table": "722fef30b7fb7aa50dabd79155614b5423a9d65cf45a9b26c590d57725423a14",
    "pai_instance_table": "1bf1e423a7ce3f8d086699801c362fd56a7182abdb234139e5ebbed97995ca06",
    "pai_job_table": "5aad7f7caac501136d14ed6a48e40546f825d7b0617a3a4f337e2348fe0a6cb0",
    "pai_machine_metric": "53ad917193d3b1dd0f3055e723148b1f36c2f81789b014ea2930a7875892eef5",
    "pai_machine_spec": "cc0d38a4045af1b1af8179de8b1b54b1ddd995e6160d6d061a6b1000f1276c2d",
    "pai_sensor_table": "9a0b82e8bdf3949281e4ba1423d9b4b34847e52799eecb138966de46da69c7a0",
    "pai_task_table": "cd1d6dc3215d2a8607ccf6b6dd952b5db776df86926c73259fea7c1499ac40e5",
}


def download(url: str, dest: Path) -> str:
    """Stream url to dest, print progress, return the file's SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    sha = hashlib.sha256()
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            sha.update(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dest.name}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
            else:
                print(f"\r  {dest.name}: {done / 1e6:7.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)
    return sha.hexdigest()


def safe_extract_tar(archive: Path, dest: Path) -> None:
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target = (dest / member.name).resolve()
            if not target.is_relative_to(dest.resolve()):
                raise RuntimeError(f"Unsafe path in {archive.name}: {member.name}")
        if hasattr(tarfile, "data_filter"):  # Python 3.12+ and recent patch releases
            tar.extractall(dest, filter="data")
        else:
            tar.extractall(dest)


def safe_extract_zip(archive: Path, dest: Path) -> None:
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            target = (dest / name).resolve()
            if not target.is_relative_to(dest.resolve()):
                raise RuntimeError(f"Unsafe path in {archive.name}: {name}")
        zf.extractall(dest)


def get_alibaba_table(name: str, keep_archive: bool) -> None:
    csv_path = ALI_DIR / f"{name}.csv"
    header_path = ALI_DIR / f"{name}.header"

    if not header_path.exists():
        download(ALI_HEADER_URL.format(name=name), header_path)

    if csv_path.exists():
        print(f"  {name}.csv already present, skipping")
        return

    archive = ALI_DIR / f"{name}.tar.gz"
    digest = download(ALI_TABLE_URL.format(name=name), archive)
    expected = ARCHIVE_SHA256.get(name)
    if expected and digest != expected:
        print(f"  WARNING: {archive.name} checksum differs from the README value.")
        print("           Delete it and re-run; if it persists, compare with the README.")
    safe_extract_tar(archive, ALI_DIR)
    if not csv_path.exists():
        print(f"  WARNING: expected {csv_path.name} after extraction; check {ALI_DIR}")
    if not keep_archive:
        archive.unlink()


def get_helios() -> None:
    if HELIOS_DIR.exists() and any(HELIOS_DIR.rglob("cluster_log.csv")):
        print("  Helios already present, skipping")
        return
    archive = HELIOS_DIR / "data.zip"
    download(HELIOS_URL, archive)
    safe_extract_zip(archive, HELIOS_DIR)
    archive.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="also download the sensor and machine-metric tables")
    parser.add_argument("--only", nargs="+", metavar="TABLE", help="download only these Alibaba tables")
    parser.add_argument("--no-helios", action="store_true", help="skip the Helios trace")
    parser.add_argument("--keep-archives", action="store_true", help="keep .tar.gz files after extracting")
    args = parser.parse_args()

    tables = args.only or (CORE_TABLES + EXTRA_TABLES if args.all else CORE_TABLES)
    unknown = [t for t in tables if t not in CORE_TABLES + EXTRA_TABLES]
    if unknown:
        parser.error(f"unknown table(s): {', '.join(unknown)}")

    print(f"Alibaba PAI tables -> {ALI_DIR}")
    for name in tables:
        get_alibaba_table(name, args.keep_archives)

    if not args.no_helios and not args.only:
        print(f"Helios -> {HELIOS_DIR}")
        get_helios()

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
