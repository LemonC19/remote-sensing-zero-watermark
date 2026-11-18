"""Build a larger HLS RGB cross-sensor sample and freeze site-disjoint splits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from subprocess import CalledProcessError

from prepare_hls import matched_items, rendering, sample_date, tile_id
from run import write_csv
from watermark import sha256

# Dispersed public city centers. The existing four pilot locations stay separate.
SITES = {
    "albany": (-73.76, 42.65), "albuquerque": (-106.64, 35.11),
    "amarillo": (-101.83, 35.22), "atlanta": (-84.39, 33.75),
    "augusta": (-81.97, 33.47), "austin": (-97.74, 30.27),
    "billings": (-108.50, 45.78), "boise": (-116.20, 43.62),
    "boston": (-71.08, 42.35), "buffalo": (-78.85, 42.92),
    "charlotte": (-80.84, 35.23), "chicago": (-87.69, 41.85),
    "cincinnati": (-84.52, 39.13), "cleveland": (-81.67, 41.46),
    "colorado-springs": (-104.80, 38.83), "columbia": (-81.03, 34.00),
    "columbus": (-82.99, 39.99), "dallas": (-96.81, 32.79),
    "dayton": (-84.19, 39.76), "denver": (-104.99, 39.74),
    "des-moines": (-93.62, 41.60), "el-paso": (-106.45, 31.77),
    "eugene": (-123.10, 44.05), "fargo": (-96.81, 46.88),
    "fresno": (-119.77, 36.74), "grand-rapids": (-85.66, 42.96),
    "houston": (-95.38, 29.75), "indianapolis": (-86.16, 39.77),
    "jackson": (-90.21, 32.32), "knoxville": (-83.91, 35.98),
    "las-vegas": (-115.16, 36.17), "little-rock": (-92.29, 34.75),
    "los-angeles": (-118.30, 34.05), "louisville": (-85.75, 38.22),
    "lubbock": (-101.87, 33.58), "madison": (-89.39, 43.07),
    "memphis": (-90.02, 35.14), "minneapolis": (-93.24, 44.94),
    "nashville": (-86.78, 36.17), "oklahoma-city": (-97.51, 35.47),
    "omaha": (-95.96, 41.24), "phoenix": (-112.07, 33.45),
    "pittsburgh": (-80.00, 40.44), "portland": (-122.67, 45.52),
    "raleigh": (-78.64, 35.80), "reno": (-119.80, 39.52),
    "richmond": (-77.46, 37.53), "salt-lake-city": (-111.90, 40.73),
    "san-antonio": (-98.48, 29.43), "san-diego": (-117.16, 32.73),
    "seattle": (-122.32, 47.61), "sioux-falls": (-96.73, 43.55),
    "spokane": (-117.42, 47.67), "st-louis": (-90.24, 38.63),
    "tulsa": (-95.99, 36.16), "wichita": (-97.34, 37.69),
}
DATES = "2024-05-24T00:00:00Z/2024-07-15T23:59:59Z"


def get_pair(root, site, lon, lat):
    for lon_radius, lat_radius, size in ((0.125, 0.11, 768), (0.08, 0.07, 512)):
        box = tuple(round(v, 4) for v in (lon-lon_radius, lat-lat_radius,
                                         lon+lon_radius, lat+lat_radius))
        for landsat, sentinel in matched_items(lon, lat, box, DATES, cloud_limit=18)[:3]:
            if abs((sample_date(landsat) - sample_date(sentinel)).total_seconds()) > 8 * 86400:
                break
            try:
                first, second = rendering(landsat, box, size), rendering(sentinel, box, size)
            except (CalledProcessError, OSError):
                continue
            if first is None or second is None:
                continue
            rows = []
            for item, (pixels, url), version in ((landsat, first, "L30"), (sentinel, second, "S30")):
                file = root / f"{site}-{version}.png"
                pixels.save(file)
                properties = item["properties"]
                rows.append(dict(site=site, version=version, path=file.name, product=item["id"],
                                 platform=properties["platform"], datetime=properties["datetime"],
                                 tile=tile_id(item), bbox=list(box), pixels=size, rgb_url=url,
                                 cloud_cover_percent=properties["eo:cloud_cover"], sha256=sha256(file)))
            return rows
    return []


def expand(root, exclusions, sites=SITES, holdout_only=False):
    root.mkdir(parents=True, exist_ok=True)
    existing = root / "hls_products.json"
    if existing.exists():
        raise ValueError("Choose a fresh directory to build an independent sample.")
    blacklist = {item["tile"] for file in exclusions for item in json.loads(file.read_text())}
    accepted = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {site: pool.submit(get_pair, root, site, *loc) for site, loc in sites.items()}
        for site, future in futures.items():
            try:
                items = future.result()
            except (CalledProcessError, OSError) as exc:
                print(site, exc, flush=True)
                continue
            if not items or items[0]["tile"] in blacklist:
                for row in items:
                    (root / row["path"]).unlink()
                print(site, "skipped (unavailable or duplicate grid)", flush=True)
                continue
            blacklist.add(items[0]["tile"])
            accepted[site] = items
            print(site, items[0]["tile"], flush=True)
    if len(accepted) < 8:
        raise ValueError("Fewer than eight independent sites acquired.")
    ordered = sorted(accepted, key=lambda s: hashlib.sha256(("hold-out-2026-" + s).encode()).digest())
    calibration = set() if holdout_only else set(ordered[:len(ordered)//3])
    manifest, metadata = [], []
    for site in sorted(accepted):
        for row in accepted[site]:
            split = "calibration" if site in calibration else "test"
            version = row["version"]
            manifest.append(dict(asset_id=site, version=version, path=row["path"],
                                 other_asset_id=site, other_version="S30" if version == "L30" else "L30",
                                 split=split, tile=row["tile"]))
            metadata.append({**row, "split": split})
    write_csv(root / "manifest.csv", manifest)
    existing.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"{len(accepted)} sites, {len(calibration)} calibration, {len(accepted)-len(calibration)} held out.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--sites", type=Path)
    parser.add_argument("--holdout-only", action="store_true")
    args = parser.parse_args()
    locations = json.loads(args.sites.read_text()) if args.sites else SITES
    if not all(site and site.replace("-", "").isalnum() and len(loc) == 2
               for site, loc in locations.items()):
        raise ValueError("Use simple site labels and longitude/latitude pairs.")
    expand(args.directory, [args.pilot, *args.exclude], locations, args.holdout_only)
