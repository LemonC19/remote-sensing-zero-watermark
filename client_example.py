"""Example caller-owned extraction and ranking, with an in-memory reference collection."""
import argparse
import base64
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from feature_match import compare_features, prepare_features


def extract(url, path):
    body = json.dumps({"image_base64": base64.b64encode(path.read_bytes()).decode()}).encode()
    request = Request(url.rstrip("/") + "/v1/extract", body,
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=120) as response:
            return json.load(response)["features"]
    except HTTPError as exc:
        raise RuntimeError(f"Extraction returned HTTP {exc.code}: {exc.read().decode()}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--references", type=Path, nargs="+", required=True)
    parser.add_argument("--query", type=Path, required=True)
    args = parser.parse_args()
    query = prepare_features(extract(args.url, args.query))
    ranked = []
    for path in args.references:
        reference = prepare_features(extract(args.url, path))
        evidence = compare_features(reference, query)
        if evidence["score"] > 0:
            ranked.append({"reference": str(path), **evidence})
    ranked.sort(key=lambda row: -row["score"])
    print(json.dumps({"candidates": ranked}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
