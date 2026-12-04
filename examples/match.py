"""Rank caller-owned feature JSON files without loading original images."""
import argparse
import json
from pathlib import Path

from feature_match import compare_features, prepare_features


def read_features(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    return prepare_features(value.get("features", value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path, required=True, help="Query feature JSON file.")
    parser.add_argument("--references", type=Path, nargs="+", required=True,
                        help="Reference feature JSON files saved by the caller.")
    args = parser.parse_args()
    query = read_features(args.query)
    candidates = []
    for path in args.references:
        evidence = compare_features(read_features(path), query)
        if evidence["score"] > 0:
            candidates.append({"reference": str(path), **evidence})
    candidates.sort(key=lambda row: -row["score"])
    print(json.dumps({"candidates": candidates}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
