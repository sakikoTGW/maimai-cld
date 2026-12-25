"""Local CLI. Only fetch-parser makes a network request."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError

import numpy as np

from .model import predict, predict_file
from .parse import PARSER_SHA256, PARSER_URL


def fetch(path):
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() == PARSER_SHA256:
            return
        raise ValueError(f"Refusing to overwrite {path}. Choose a different --parser path.")
    with urlopen(PARSER_URL, timeout=30) as response:
        data = response.read(1_000_000)
    if hashlib.sha256(data).hexdigest() != PARSER_SHA256:
        raise ValueError("Unexpected simai.py digest, download rejected")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as stream:
        stream.write(data)


def main():
    cli = argparse.ArgumentParser(prog="python -m cld", description="maimai CLD inference")
    modes = cli.add_subparsers(dest="mode", required=True)
    download = modes.add_parser("fetch-parser", help="Download and verify the pinned simai parser")
    chart = modes.add_parser("predict", help="Read a local maidata.txt chart")
    packet = modes.add_parser("packets", help="Read a local packet NPZ")
    for mode in (download, chart):
        mode.add_argument("--parser", type=Path, default=Path("vendor/simai.py"))
    for mode in (chart, packet):
        mode.add_argument("path", type=Path)
        mode.add_argument("--fold", type=int, choices=(0, 1, 2), help="Use a single outer model")
        mode.add_argument("--json", action="store_true", help="Show every fold and additive term")
    chart.add_argument("--slot", type=int, choices=(4, 5, 6), required=True,
                       help="4=EXPERT, 5=MASTER, 6=Re:MASTER")
    chart.add_argument("--bpm", type=float, help="Override the initial BPM")
    args = cli.parse_args()
    try:
        if args.mode == "fetch-parser":
            fetch(args.parser)
            print(f"Verified: {args.parser}")
            return
        if args.mode == "packets":
            with np.load(args.path, allow_pickle=False) as data:
                output = predict(data["packets"], data["names"].tolist(), fold=args.fold)
        else:
            if not args.parser.is_file():
                cli.error("Missing parser. Run python -m cld fetch-parser or pass --parser.")
            output = predict_file(args.path, args.slot, args.parser, bpm=args.bpm, fold=args.fold)
    except (ValueError, KeyError, OSError, URLError) as exc:
        cli.error(str(exc))
    if args.json:
        print(json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2))
        return
    print(f"CLD rating  {output['rating']:.4f}")
    for key, value in output["terms"].items():
        print(f"{key:>16}  {value:+.6f}")


if __name__ == "__main__":
    main()
