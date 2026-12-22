"""Download the open geodata a fly-in needs and resample it onto local grids.

  python3 fetch_data.py projects/<name>.json

Imagery: Copernicus Sentinel-2 L2A true colour (10 m), from the Earth Search
catalogue. A primary date is mosaicked first; a second date only fills gaps
(swath edges), colour-matched to the primary on their overlap.
Terrain: Copernicus DEM GLO-30. Both are free for commercial use with credit
("Contains modified Copernicus Sentinel data 2026", "Copernicus DEM").

Output (projects/<name>/data/): tex_{far,mid}.png, dem_{far,near}.npy and
grid.json with each grid's half-size and resolution in metres, centred on the
project's "center" in the UTM zone given by "epsg".
"""
import json, math, os, sys, urllib.request
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
from pyproj import Transformer
from PIL import Image

os.environ.update(CURL_CA_BUNDLE="/root/.ccr/ca-bundle.crt", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                  GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="TRUE")

STAC = "https://earth-search.aws.element84.com/v1/search"
# name: (half size m, resolution m, TCI overview level: None=full 10 m, 0=20 m, 1=40 m, 2=80 m)
TEX = {"far": (80000, 40, 1), "mid": (20000, 10, None)}
DEM = {"far": (80000, 160), "near": (20000, 40)}


def stac_items(bbox, date):
    body = json.dumps({"collections": ["sentinel-2-l2a"], "bbox": bbox, "limit": 100,
                       "datetime": f"{date}T00:00:00Z/{date}T23:59:59Z",
                       "fields": {"include": ["id", "assets.visual.href"]}}).encode()
    req = urllib.request.Request(STAC, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return [f["assets"]["visual"]["href"] for f in json.load(r)["features"]]


def warp_rgb(urls, dst, transform, crs, ovr):
    """Reproject each scene onto dst (3,H,W uint8), filling only empty pixels."""
    filled = dst.sum(0) > 0
    for u in urls:
        kw = {} if ovr is None else {"overview_level": ovr}
        tmp = np.zeros_like(dst)
        try:
            with rasterio.open("/vsicurl/" + u, **kw) as ds:
                reproject(rasterio.band(ds, [1, 2, 3]), tmp, dst_transform=transform, dst_crs=crs,
                          resampling=Resampling.average if ovr is not None else Resampling.bilinear,
                          src_nodata=0, dst_nodata=0)
        except Exception as e:      # a scene outside the grid or a flaky read: skip it
            print("   skip", u.split("/")[-2], type(e).__name__, str(e)[:80]); continue
        new = (tmp.sum(0) > 0) & ~filled
        dst[:, new] = tmp[:, new]
        filled |= new
    return filled


def match_colour(src, ref, mask):
    """Shift src's per-channel mean/std onto ref's over the overlap mask."""
    out = src.astype(np.float32)
    for c in range(3):
        a, b = src[c][mask].astype(np.float32), ref[c][mask].astype(np.float32)
        out[c] = (out[c] - a.mean()) * (b.std() / (a.std() + 1e-6)) + b.mean()
    return np.clip(out, 1, 255).astype(np.uint8)


def main():
    cfgp = sys.argv[1]
    cfg = json.load(open(cfgp))
    out = os.path.join(os.path.dirname(cfgp), cfg["name"], "data"); os.makedirs(out, exist_ok=True)
    lat, lon = cfg["center"]
    crs = f"EPSG:{cfg['epsg']}"
    cx, cy = Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat)
    deg = 0.95
    bbox = [lon - deg, lat - deg, lon + deg, lat + deg]
    prim = stac_items(bbox, cfg["date"])
    fill = stac_items(bbox, cfg["fill_date"]) if cfg.get("fill_date") else []
    print(f"{len(prim)} primary scenes, {len(fill)} fill scenes")
    grid = {"epsg": cfg["epsg"], "center_utm": [cx, cy], "tex": {}, "dem": {}}
    for name, (half, res, ovr) in TEX.items():
        n = int(round(2 * half / res))
        tr = from_origin(cx - half, cy + half, res, res)
        a = np.zeros((3, n, n), np.uint8)
        print(f"tex {name}: {n}px @ {res} m")
        warp_rgb(prim, a, tr, crs, ovr)
        if fill:
            b = np.zeros_like(a)
            warp_rgb(fill, b, tr, crs, ovr)
            ma, mb = a.sum(0) > 0, b.sum(0) > 0
            if (ma & mb).sum() > 1000 and (mb & ~ma).any():
                b = match_colour(b, a, ma & mb)
                # feather the seam: blend the fill in over ~12 px next to the primary's edge
                from scipy.ndimage import distance_transform_edt
                d = distance_transform_edt(ma)
                w = np.clip(d / 12.0, 0, 1)
                w[~ma] = 0
                blend = (a * w + b * (1 - w)).astype(np.uint8)
                use = mb & (w < 1)
                a[:, use] = blend[:, use]
        hole = a.sum(0) == 0
        print(f"   empty {hole.mean() * 100:.2f}%")
        Image.fromarray(np.transpose(a, (1, 2, 0))).save(f"{out}/tex_{name}.png")
        grid["tex"][name] = {"half": half, "res": res, "n": n}
    tiles = set()
    for la in range(math.floor(lat - deg), math.floor(lat + deg) + 1):
        for lo in range(math.floor(lon - deg), math.floor(lon + deg) + 1):
            ns = f"{'S' if la < 0 else 'N'}{abs(la):02d}"; ew = f"{'W' if lo < 0 else 'E'}{abs(lo):03d}"
            tiles.add(f"Copernicus_DSM_COG_10_{ns}_00_{ew}_00_DEM")
    for name, (half, res) in DEM.items():
        n = int(round(2 * half / res))
        tr = from_origin(cx - half, cy + half, res, res)
        z = np.full((n, n), np.nan, np.float32)
        for t in sorted(tiles):
            tmp = np.full((n, n), np.nan, np.float32)
            with rasterio.open(f"/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{t}/{t}.tif") as ds:
                reproject(rasterio.band(ds, 1), tmp, dst_transform=tr, dst_crs=crs,
                          resampling=Resampling.average if res > 60 else Resampling.bilinear, dst_nodata=np.nan)
            z = np.where(np.isnan(z), tmp, z)
        z = np.where(np.isnan(z), np.nanmean(z), z)
        print(f"dem {name}: {n}px @ {res} m, {np.nanmin(z):.0f}-{np.nanmax(z):.0f} m")
        np.save(f"{out}/dem_{name}.npy", z)
        grid["dem"][name] = {"half": half, "res": res, "n": n}
    tx, ty = Transformer.from_crs(4326, crs, always_xy=True).transform(cfg["target"][1], cfg["target"][0])
    grid["target_local"] = [tx - cx, ty - cy]
    json.dump(grid, open(f"{out}/grid.json", "w"), indent=1)
    print("target (local m):", grid["target_local"])


if __name__ == "__main__":
    main()
