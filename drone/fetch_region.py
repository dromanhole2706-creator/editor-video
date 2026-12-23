"""Regional Sentinel-2 mosaic for the globe opening (globe.py): a lat/lon grid of a few degrees around the
target at ~330 m, so the descent from space stays sharp between the Blue Marble globe (7 km/px) and the
project's own 160 km texture (40 m).

  python3 fetch_region.py projects/<name>.json [half_deg=3.0] [from=2026-09-01] [to=2026-11-30]

Picks the least cloudy scenes in the date window (Earth Search, eo:cloud_cover < 12 %), reads each one's
TCI overview at 160 m and mosaics them clearest first, skipping scenes whose colour shows haze or smoke. Writes <projeto>/data/tex_region.png and region.json. Credit: Copernicus Sentinel-2 (2026).
"""
import json, os, sys, urllib.request
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
from PIL import Image

os.environ.update(CURL_CA_BUNDLE="/root/.ccr/ca-bundle.crt", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                  GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="TRUE")
STAC = "https://earth-search.aws.element84.com/v1/search"
RES = 0.003          # degrees per pixel (~330 m)


def search(bbox, d0, d1, cc=12, max_items=900):
    """Scenes in the window, clearest first (follows the catalogue's 'next' pages)."""
    out, body = [], {"collections": ["sentinel-2-l2a"], "bbox": bbox, "limit": 200,
                     "datetime": f"{d0}T00:00:00Z/{d1}T23:59:59Z",
                     "query": {"eo:cloud_cover": {"lt": cc}},
                     "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
                     "fields": {"include": ["id", "assets.visual.href", "properties.eo:cloud_cover",
                                            "properties.s2:mgrs_tile", "properties.mgrs:grid_square",
                                            "properties.mgrs:utm_zone", "properties.mgrs:latitude_band"]}}
    while len(out) < max_items:
        req = urllib.request.Request(STAC, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            j = json.load(r)
        for f in j["features"]:
            p = f.get("properties", {})
            tile = p.get("s2:mgrs_tile") or f"{p.get('mgrs:utm_zone')}{p.get('mgrs:latitude_band')}{p.get('mgrs:grid_square')}"
            out.append((p.get("eo:cloud_cover", 100), tile, f["assets"]["visual"]["href"]))
        nxt = [l for l in j.get("links", []) if l.get("rel") == "next"]
        if not nxt or not j["features"]: break
        body = nxt[0].get("body", body) if nxt[0].get("method", "GET") == "POST" else body
        if nxt[0].get("method", "GET") != "POST": break
    return out


def main():
    import cv2
    cfgp = sys.argv[1]; cfg = json.load(open(cfgp))
    half = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    d0 = sys.argv[3] if len(sys.argv) > 3 else "2026-09-01"
    d1 = sys.argv[4] if len(sys.argv) > 4 else "2026-11-30"
    lat, lon = cfg.get("target", cfg["center"])
    data = os.path.join(os.path.dirname(os.path.abspath(cfgp)), cfg["name"], "data"); os.makedirs(data, exist_ok=True)
    lat0, lat1, lon0, lon1 = lat - half, lat + half, lon - half, lon + half
    n = int(round(2 * half / RES))
    tr = from_origin(lon0, lat1, RES, RES)
    items = search([lon0, lat0, lon1, lat1], d0, d1)
    pick = items
    stats = []
    print(f"{len(items)} scenes over {len(set(x[1] for x in items))} tiles")
    dst = np.zeros((3, n, n), np.uint8); filled = np.zeros((n, n), bool)
    for i, (cc, tile, href) in enumerate(pick):
        tmp = np.zeros_like(dst)
        try:
            with rasterio.open("/vsicurl/" + href, overview_level=3) as ds:
                reproject(rasterio.band(ds, [1, 2, 3]), tmp, dst_transform=tr, dst_crs="EPSG:4326",
                          resampling=Resampling.average, src_nodata=0, dst_nodata=0)
        except Exception as e:
            print("  skip", tile, type(e).__name__, str(e)[:80]); continue
        have = tmp.min(0) > 0
        new = have & ~filled
        if new.sum() < 500: continue
        # reject hazy or smoky scenes: their colour drifts away from the clear ones already laid down
        m = tmp[:, have].reshape(3, -1).astype(np.float32).mean(1)
        chrom = m / m.sum()
        if len(stats) >= 3:
            med = np.median(np.array(stats), 0)
            if np.abs(chrom - med[:3]).max() > 0.035 or m.sum() > med[3] * 1.35:
                print(f"  reject {tile} cc={cc:.1f}% chroma {np.round(chrom, 3)}"); continue
        stats.append(np.r_[chrom, m.sum()])
        dst[:, new] = tmp[:, new]; filled |= new
        print(f"  {i + 1}/{len(pick)} {tile} cc={cc:.1f}%  filled {filled.mean() * 100:.0f}%", flush=True)
        if filled.all(): break
    Image.fromarray(np.moveaxis(dst, 0, -1)).save(f"{data}/tex_region.png")
    json.dump({"lat0": lat0, "lat1": lat1, "lon0": lon0, "lon1": lon1, "res_deg": RES, "n": n,
               "filled": float(filled.mean()), "dates": [d0, d1]}, open(f"{data}/region.json", "w"), indent=1)
    print("wrote", f"{data}/tex_region.png", f"filled {filled.mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
