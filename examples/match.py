"""Call the comparison API for caller-owned feature JSON files, using only the standard library."""
import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def read_features(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    return value.get("features", value)


def compare(url, reference, query):
    payload = {"reference_features": reference, "query_features": query}
    request = Request(url.rstrip("/") + "/v1/compare", json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=120) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode()}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--query", type=Path, required=True, help="Query feature JSON file.")
    parser.add_argument("--references", type=Path, nargs="+", required=True,
                        help="Reference feature JSON files saved by the caller.")
    args = parser.parse_args()
    query = read_features(args.query)
    candidates = []
    for path in args.references:
        evidence = compare(args.url, read_features(path), query)
        if evidence["score"] > 0:
            candidates.append({"reference": str(path), **evidence})
    candidates.sort(key=lambda row: -row["score"])
    print(json.dumps({"candidates": candidates}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
