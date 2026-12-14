import argparse
from pathlib import Path

from prior_schema import PriorValidationError, validate_prior_file


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--time_slices", type=int, required=True)
    parser.add_argument("--max_files", type=int, default=None)
    return parser.parse_args()


def collect_files(path):
    src = Path(path)
    if src.is_file():
        return [src]
    return sorted(src.rglob("*.npz"))


def main():
    args = parse_args()
    files = collect_files(args.path)
    if args.max_files is not None:
        files = files[: args.max_files]
    if not files:
        raise SystemExit(f"no npz files found: {args.path}")

    failed = []
    for file_path in files:
        try:
            validate_prior_file(file_path, height=args.height, width=args.width, time_slices=args.time_slices)
            print(f"OK {file_path}")
        except PriorValidationError as err:
            failed.append((file_path, err))
            print(f"FAIL {file_path}: {err}")

    if failed:
        raise SystemExit(1)
    print(f"validated {len(files)} files")


if __name__ == "__main__":
    main()
