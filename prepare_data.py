"""Fetch four pinned source archives, check their member hashes and reconstruct the input grid."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "artifact" / "data"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "artifact" / "code"))
import inputs

def digest(data):
    return hashlib.sha256(data).hexdigest()

def validate(blob, spec):
    with ZipFile(io.BytesIO(blob)) as archive:
        if archive.comment.decode("ascii") != spec["commit"]:
            raise ValueError("Unexpected upstream commit")
        members = {name.split("/", 1)[1]: digest(archive.read(name))
                   for name in archive.namelist() if not name.endswith("/")}
        if members != spec["files"]:
            raise ValueError("Upstream archive members differ from the reference source")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="Offline directory containing NETWORK/source.zip for each network")
    args = parser.parse_args()
    for name, spec in json.loads((ROOT / "sources.json").read_text(encoding="utf8")).items():
        target = DATA / "inputs" / name / "source.zip"
        if args.archives:
            blob = (args.archives / name / "source.zip").read_bytes()
        elif target.exists():
            blob = target.read_bytes()
        else:
            with urlopen(spec["url"], timeout=60) as source:
                blob = source.read()
        validate(blob, spec)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
    inputs.HERE = DATA
    inputs.main()
    result = DATA / "instances.jsonl"
    if digest(result.read_bytes()) != "605c668416eed118a1473badc98400ed10eae8442775ab1988ae95ab1263140c":
        raise ValueError("Reconstructed benchmark hash differs from the reference")
    designs = [json.loads(line) for line in (DATA / "pair_design.jsonl").read_text().splitlines()]
    rows = [json.loads(line) for line in result.read_text().splitlines()]
    if designs != [{k: row[k] for k in ("id","n","pairs")} for row in rows]:
        raise ValueError("Pair-design mismatch")
    print("Verified source commits, all upstream members and the 64 reconstructed inputs.")

if __name__ == "__main__":
    main()
