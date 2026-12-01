"""Multi-temporal & multi-sensor satellite flood and damage analyzer (Optical + SAR + Hyperspectral)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape
from shapely.ops import unary_union

from schemas.contracts import DamageLevel, SatelliteDamageSummary

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT_DIR / "data" / "sample_chennai"
CACHE_DIR = ROOT_DIR / "data" / "cache"
OUTPUTS_DIR = ROOT_DIR / "outputs"


def _vectorize_mask(
    mask: np.ndarray,
    transform: Any,
    crs: Any,
    severity_grid: np.ndarray | None = None,
    min_area_deg2: float = 1e-8,
) -> list[dict[str, Any]]:
    """Convert binary raster flood/damage mask into WGS84 GeoJSON feature dicts."""
    features: list[dict[str, Any]] = []
    mask_u8 = mask.astype(np.uint8)
    for geom_dict, val in shapes(mask_u8, mask=mask_u8 == 1, transform=transform):
        if int(val) != 1:
            continue
        geom = shape(geom_dict)
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.area < min_area_deg2:
            continue

        damage_tier: DamageLevel = "Major"
        if severity_grid is not None:
            minx, miny, maxx, maxy = geom.bounds
            row_start, col_start = rasterio.transform.rowcol(transform, minx, maxy)
            row_end, col_end = rasterio.transform.rowcol(transform, maxx, miny)
            r0 = max(0, min(row_start, row_end))
            r1 = min(severity_grid.shape[0], max(row_start, row_end) + 1)
            c0 = max(0, min(col_start, col_end))
            c1 = min(severity_grid.shape[1], max(col_start, col_end) + 1)
            patch = severity_grid[r0:r1, c0:c1]
            mean_sev = float(np.mean(patch)) if patch.size else 2.0
            if mean_sev >= 0.72:
                damage_tier = "Destroyed"
            elif mean_sev >= 0.45:
                damage_tier = "Major"
            elif mean_sev >= 0.2:
                damage_tier = "Minor"
            else:
                damage_tier = "No Damage"

        # Approximate area in sq km around Chennai latitude (~13 deg N)
        area_sq_km = geom.area * (111.0 * 108.5)
        features.append(
            {
                "type": "Feature",
                "geometry": json.loads(gpd.GeoSeries([geom], crs=str(crs)).to_json())["features"][0][
                    "geometry"
                ],
                "properties": {
                    "damage_level": damage_tier,
                    "area_sq_km": round(area_sq_km, 4),
                },
            }
        )
    return features


def analyze_satellite_scene(
    optical_pre_path: Path = SAMPLE_DIR / "sat_optical_pre.tif",
    optical_post_path: Path = SAMPLE_DIR / "sat_optical_post.tif",
    sar_pre_path: Path = SAMPLE_DIR / "sat_sar_pre.tif",
    sar_post_path: Path = SAMPLE_DIR / "sat_sar_post.tif",
    hyperspectral_post_path: Path = SAMPLE_DIR / "sat_hyperspectral_post.tif",
    roads_geojson_path: Path = CACHE_DIR / "chennai_roads.geojson",
    output_dir: Path = OUTPUTS_DIR,
) -> SatelliteDamageSummary:
    """Fuse multi-temporal optical NDWI, Sentinel-1 SAR backscatter drop, and hyperspectral indices."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Optical pre/post NDWI change
    with rasterio.open(optical_pre_path) as src_pre, rasterio.open(optical_post_path) as src_post:
        pre_g, pre_nir = src_pre.read(2).astype(np.float32), src_pre.read(4).astype(np.float32)
        post_r = src_post.read(1).astype(np.float32)
        post_g = src_post.read(2).astype(np.float32)
        post_b = src_post.read(3).astype(np.float32)
        post_nir = src_post.read(4).astype(np.float32)
        opt_transform = src_post.transform
        opt_crs = src_post.crs

    ndwi_pre = (pre_g - pre_nir) / (pre_g + pre_nir + 1e-6)
    ndwi_post = (post_g - post_nir) / (post_g + post_nir + 1e-6)
    delta_ndwi = ndwi_post - ndwi_pre
    opt_flood_mask = (delta_ndwi > 0.22) & (ndwi_post > 0.10)
    opt_severity = np.clip((delta_ndwi - 0.15) / 0.65, 0.0, 1.0)

    opt_features = _vectorize_mask(opt_flood_mask, opt_transform, opt_crs, opt_severity)
    opt_geojson_path = output_dir / "sat_optical_damage.geojson"
    opt_geojson_path.write_text(
        json.dumps({"type": "FeatureCollection", "features": opt_features}, indent=2),
        encoding="utf-8",
    )

    # 2. Sentinel-1 SAR VV/VH backscatter log-ratio (works through clouds & night)
    with rasterio.open(sar_pre_path) as s_pre, rasterio.open(sar_post_path) as s_post:
        vv_pre = cv2.medianBlur(s_pre.read(1).astype(np.float32), 3)
        vv_post = cv2.medianBlur(s_post.read(1).astype(np.float32), 3)
        sar_transform = s_post.transform
        sar_crs = s_post.crs

    sar_log_ratio_db = 10.0 * np.log10((vv_post + 1e-5) / (vv_pre + 1e-5))
    sar_flood_mask = sar_log_ratio_db < -3.2
    sar_severity = np.clip((-sar_log_ratio_db - 2.0) / 8.0, 0.0, 1.0)

    sar_features = _vectorize_mask(sar_flood_mask, sar_transform, sar_crs, sar_severity)
    sar_geojson_path = output_dir / "sat_sar_flood.geojson"
    sar_geojson_path.write_text(
        json.dumps({"type": "FeatureCollection", "features": sar_features}, indent=2),
        encoding="utf-8",
    )

    # 3. Hyperspectral / Multi-band GeoTIFF indices (Blue, Green, Red, RedEdge, NIR, SWIR)
    with rasterio.open(hyperspectral_post_path) as h_src:
        h_g = h_src.read(2).astype(np.float32)
        h_r = h_src.read(3).astype(np.float32)
        h_re = h_src.read(4).astype(np.float32)
        h_nir = h_src.read(5).astype(np.float32)
        h_swir = h_src.read(6).astype(np.float32)

    mndwi = (h_g - h_swir) / (h_g + h_swir + 1e-6)
    ndvi = (h_nir - h_r) / (h_nir + h_r + 1e-6)
    ndmi = (h_nir - h_swir) / (h_nir + h_swir + 1e-6)
    red_edge_ratio = h_re / (h_r + 1e-6)

    # Combine SAR + Optical flood extent to calculate flooded road length & total flood area
    combined_features = sar_features + opt_features
    flood_geoms = [shape(feat["geometry"]) for feat in combined_features]
    flood_union = unary_union(flood_geoms) if flood_geoms else None
    total_flood_sq_km = (
        float(flood_union.area * (111.0 * 108.5)) if flood_union is not None else 0.0
    )

    affected_road_km = 0.0
    if flood_union is not None and roads_geojson_path.exists():
        roads_gdf = gpd.read_file(roads_geojson_path)
        for _, row in roads_gdf.iterrows():
            if row.geometry is not None and row.geometry.intersects(flood_union):
                inter = row.geometry.intersection(flood_union)
                # Approximate meters in EPSG:4326 at Chennai lat
                affected_road_km += float(inter.length * 110.0)

    severity_breakdown: dict[str, int] = {
        "No Damage": 0,
        "Minor": 0,
        "Major": 0,
        "Destroyed": 0,
    }
    for feat in combined_features:
        lvl = feat["properties"]["damage_level"]
        severity_breakdown[lvl] = severity_breakdown.get(lvl, 0) + 1

    # Save visual comparison chart (Pre RGB, Post NDWI Delta, SAR Log-Ratio dB)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), dpi=130)
    post_rgb = np.clip(np.dstack([post_r, post_g, post_b]) * 2.2, 0.0, 1.0)
    axes[0].imshow(post_rgb)
    axes[0].set_title("Post-Disaster Optical RGB")
    axes[0].axis("off")

    im1 = axes[1].imshow(delta_ndwi, cmap="RdYlBu", vmin=-0.4, vmax=0.7)
    axes[1].set_title("Multi-Temporal ΔNDWI (Flood Shift)")
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(sar_log_ratio_db, cmap="magma", vmin=-10.0, vmax=2.0)
    axes[2].set_title("Sentinel-1 SAR VV Log-Ratio (dB)")
    axes[2].axis("off")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    plt.tight_layout()
    fig.savefig(output_dir / "satellite_comparison.png", bbox_inches="tight")
    plt.close(fig)

    summary = SatelliteDamageSummary(
        aoi_name="Chennai (Adyar / Velachery)",
        flood_area_sq_km=round(total_flood_sq_km, 4),
        affected_road_km=round(affected_road_km, 3),
        sar_flood_geojson_path=str(sar_geojson_path),
        optical_damage_geojson_path=str(opt_geojson_path),
        band_indices={
            "mean_delta_ndwi_flooded": round(
                float(np.mean(delta_ndwi[opt_flood_mask])) if opt_flood_mask.any() else 0.0, 4
            ),
            "mean_sar_drop_db_flooded": round(
                float(np.mean(sar_log_ratio_db[sar_flood_mask])) if sar_flood_mask.any() else 0.0,
                3,
            ),
            "mean_mndwi_flooded": round(
                float(np.mean(mndwi[opt_flood_mask])) if opt_flood_mask.any() else 0.0, 4
            ),
            "mean_ndvi_aoi": round(float(np.mean(ndvi)), 4),
            "mean_ndmi_flooded": round(
                float(np.mean(ndmi[opt_flood_mask])) if opt_flood_mask.any() else 0.0, 4
            ),
            "mean_red_edge_ratio": round(float(np.mean(red_edge_ratio)), 4),
        },
        severity_breakdown=severity_breakdown,
    )
    (output_dir / "satellite_summary.json").write_text(
        summary.model_dump_json(indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    res = analyze_satellite_scene()
    print(res.model_dump_json(indent=2))
