"""Download matched, independently acquired HLS RGB windows from the public STAC service."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode

import numpy as np
from PIL import Image

from run import write_csv

SERVICE = "https://planetarycomputer.microsoft.com/api"
CENTERS = {
    "atlanta": (-84.393, 33.748),
    "chicago": (-87.690, 41.855),
    "denver": (-104.993, 39.741),
    "houston": (-95.382, 29.750),
    "kansas-city": (-94.575, 39.099),
    "phoenix": (-112.070, 33.448),
    "sacramento": (-121.494, 38.581),
    "san-francisco": (-122.391, 37.754),
    "washington": (-77.042, 38.908),
}


def download(url, timeout=30):
    return subprocess.check_output(["curl", "-fLsS", "--retry", "1", "--connect-timeout", "8",
                                    "--max-time", str(timeout), url])


def sample_date(item):
    return datetime.fromisoformat(item["properties"]["datetime"].replace("Z", "+00:00"))


def tile_id(item):
    return item["id"].split(".")[2]


def covered(item, box):
    return item["bbox"][0] <= box[0] and item["bbox"][1] <= box[1] and \
        item["bbox"][2] >= box[2] and item["bbox"][3] >= box[3]


def matched_items(lon, lat, bbox, dates="2024-06-01T00:00:00Z/2024-07-10T23:59:59Z",
                  cloud_limit=15):
    params = urlencode({
        "collections": "hls2-l30,hls2-s30",
        "bbox": f"{lon-.02:.4f},{lat-.02:.4f},{lon+.02:.4f},{lat+.02:.4f}",
        "datetime": dates,
        "limit": 75,
    })
    selected = json.loads(download(f"{SERVICE}/stac/v1/search?{params}"))["features"]
    by_collection = {}
    for item in selected:
        clouds = item["properties"].get("eo:cloud_cover")
        if clouds is not None and clouds <= cloud_limit and covered(item, bbox):
            by_collection.setdefault(item["collection"], []).append(item)
    pairs = [(a, b) for a in by_collection.get("hls2-l30", [])
             for b in by_collection.get("hls2-s30", []) if tile_id(a) == tile_id(b)]
    def preference(pair):
        a, b = pair
        return (abs((sample_date(a)-sample_date(b)).total_seconds()),
                a["properties"]["eo:cloud_cover"] + b["properties"]["eo:cloud_cover"],
                a["id"], b["id"])
    return sorted(pairs, key=preference)


def rendering(item, bbox, size=768):
    coords = ",".join(f"{value:.4f}" for value in bbox)
    params = urlencode([
        ("collection", item["collection"]), ("item", item["id"]),
        ("assets", "B04"), ("assets", "B03"), ("assets", "B02"),
        ("dst_crs", "EPSG:3857"), ("coord_crs", "EPSG:4326"), ("return_mask", "true"),
        ("color_formula", "gamma RGB 2.7, saturation 1.5, sigmoidal RGB 15 0.55"),
    ])
    url = f"{SERVICE}/data/v1/item/bbox/{coords}/{size}x{size}.png?{params}"
    with Image.open(BytesIO(download(url))) as image:
        rgba = image.convert("RGBA")
        mask = np.asarray(rgba)[..., 3]
        if image.size != (size, size) or np.count_nonzero(mask == 255) < mask.size * 0.995:
            return None
        rgb = rgba.convert("RGB")
        return rgb, url


def prepare_city(root, city, location):
    lon, lat = location
    box = [lon-.135, lat-.11, lon+.135, lat+.11]
    candidates = matched_items(lon, lat, box)
    for a, b in candidates[:4]:
        if abs(sample_date(a) - sample_date(b)).days > 8:
            continue
        try:
            before = rendering(a, box)
            after = rendering(b, box)
        except subprocess.CalledProcessError:
            continue
        if before is None or after is None:
            continue
        entries, metadata = [], []
        for item, (rgb, url), version, paired in ((a, before, "L30", "S30"), (b, after, "S30", "L30")):
            fname = f"{city}-{version}.png"
            rgb.save(root / fname)
            entries.append(dict(asset_id=city, version=version, path=fname,
                                other_asset_id=city, other_version=paired))
            metadata.append(dict(city=city, product=item["id"], collection=item["collection"],
                                 platform=item["properties"]["platform"],
                                 datetime=item["properties"]["datetime"],
                                 tile=tile_id(item), bbox=box, rgb_url=url,
                                 cloud_cover_percent=item["properties"]["eo:cloud_cover"]))
        return entries, metadata
    return [], []


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {city: pool.submit(prepare_city, root, city, location)
                for city, location in CENTERS.items()}
        manifest, items = [], []
        for city, job in jobs.items():
            try:
                entries, metadata = job.result()
            except (subprocess.CalledProcessError, OSError) as exc:
                print(f"{city}: {exc}", flush=True)
                continue
            if not entries:
                print(f"{city}: no complete low-cloud pair", flush=True)
            else:
                print(f"{city}: {metadata[0]['product']} + {metadata[1]['product']}", flush=True)
                manifest.extend(entries)
                items.extend(metadata)
    if len(manifest) < 4:
        raise RuntimeError("Fewer than two complete HLS pairs could be accessed.")
    write_csv(root / "hls_cross_sensor.csv", manifest)
    (root / "hls_products.json").write_text(json.dumps(items, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory)
