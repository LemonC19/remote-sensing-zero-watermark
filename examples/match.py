"""Compare saved feature records through the HTTP service."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


def read_features(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    return value.get("features", value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--references", type=Path, nargs="+", required=True)
    parser.add_argument("--method", choices=["both", "sift", "dct"], default="both")
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    payload = dict(query_features=read_features(args.query), method=args.method,
                   candidates=[read_features(path) for path in args.references])
    request = Request(args.url.rstrip("/") + "/v1/compare", json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        data = json.load(response)
    for item in data["results"]:
        item["reference"] = str(args.references[item["index"]])
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
