"""Fetch & cache Chennai (Adyar/Velachery) OSM GIS data and generate synced multimodal demo inputs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import LineString, Point

# Chennai Adyar / Velachery Flood Corridor AOI
CHENNAI_CENTER_LAT = 12.9815
CHENNAI_CENTER_LON = 80.2180
CHENNAI_RADIUS_M = 1600
AOI_BOUNDS = (80.2030, 12.9680, 80.2330, 12.9950)  # (min_lon, min_lat, max_lon, max_lat)

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "data" / "cache"
SAMPLE_DIR = ROOT_DIR / "data" / "sample_chennai"


def _build_fallback_chennai_graph() -> tuple[nx.MultiDiGraph, gpd.GeoDataFrame]:
    """Deterministic local Chennai Adyar/Velachery street & facility fallback if Overpass is offline."""
    graph = nx.MultiDiGraph(crs="EPSG:4326")
    # Real-world approximate intersections across Velachery - Adyar - Guindy corridor
    nodes = {
        1: (12.9760, 80.2205),  # Velachery Bypass South
        2: (12.9800, 80.2210),  # Velachery Main Rd
        3: (12.9845, 80.2215),  # Vijayanagar / Taramani Link
        4: (12.9885, 80.2220),  # Adyar River South Bank
        5: (12.9920, 80.2235),  # Adyar / Kotturpuram Bridge
        6: (12.9815, 80.2140),  # Guindy Industrial Estate
        7: (12.9860, 80.2155),  # Sardar Patel Rd West
        8: (12.9905, 80.2170),  # Anna University / Guindy
        9: (12.9775, 80.2265),  # Taramani IT Corridor
        10: (12.9835, 80.2275),  # Perungudi / Adyar East
    }
    for nid, (lat, lon) in nodes.items():
        graph.add_node(nid, y=lat, x=lon)

    edges = [
        (1, 2, "Velachery Main Road"),
        (2, 3, "Velachery Bypass Road"),
        (3, 4, "100 Feet Taramani Link Road"),
        (4, 5, "Adyar Bridge Approach"),
        (2, 6, "Race Course Road"),
        (6, 7, "Guindy Link Road"),
        (7, 8, "Sardar Patel Road"),
        (8, 5, "Kotturpuram High Road"),
        (3, 7, "Gandhi Mandapam Road"),
        (1, 9, "Velachery-Taramani Road"),
        (9, 10, "IT Expressway Link"),
        (10, 4, "Adyar Canal Bank Road"),
    ]
    for u, v, name in edges:
        lat1, lon1 = nodes[u]
        lat2, lon2 = nodes[v]
        dist_m = math.hypot((lat2 - lat1) * 111320.0, (lon2 - lon1) * 108500.0)
        geom = LineString([(lon1, lat1), (lon2, lat2)])
        graph.add_edge(u, v, key=0, name=name, length=dist_m, geometry=geom)
        graph.add_edge(
            v,
            u,
            key=0,
            name=name,
            length=dist_m,
            geometry=LineString([(lon2, lat2), (lon1, lat1)]),
        )

    facilities = gpd.GeoDataFrame(
        [
            {
                "name": "Velachery Government Relief & Medical Camp",
                "facility_type": "hospital",
                "geometry": Point(80.2212, 12.9768),
            },
            {
                "name": "Guindy Multi-Specialty Emergency Hospital",
                "facility_type": "hospital",
                "geometry": Point(80.2145, 12.9862),
            },
            {
                "name": "Anna University Flood Relief Shelter",
                "facility_type": "shelter",
                "geometry": Point(80.2175, 12.9908),
            },
            {
                "name": "Adyar Fire & Rescue Staging Station",
                "facility_type": "fire_station",
                "geometry": Point(80.2242, 12.9918),
            },
            {
                "name": "Taramani Helipad & Relief Depot",
                "facility_type": "shelter",
                "geometry": Point(80.2272, 12.9782),
            },
        ],
        crs="EPSG:4326",
    )
    return graph, facilities


def fetch_chennai_osm_cache(force_refresh: bool = False) -> dict[str, str]:
    """Download and cache real Chennai (Adyar/Velachery) road graph and critical facilities."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    graphml_path = CACHE_DIR / "chennai_roads.graphml"
    roads_geojson_path = CACHE_DIR / "chennai_roads.geojson"
    facilities_path = CACHE_DIR / "chennai_facilities.geojson"
    meta_path = CACHE_DIR / "osm_cache_meta.json"

    if (
        not force_refresh
        and graphml_path.exists()
        and roads_geojson_path.exists()
        and facilities_path.exists()
    ):
        return {
            "source": "cached",
            "graphml": str(graphml_path),
            "roads_geojson": str(roads_geojson_path),
            "facilities_geojson": str(facilities_path),
        }

    source = "osmnx_live"
    try:
        ox.settings.use_cache = True
        ox.settings.timeout = 25
        graph = ox.graph_from_point(
            (CHENNAI_CENTER_LAT, CHENNAI_CENTER_LON),
            dist=CHENNAI_RADIUS_M,
            network_type="drive",
            simplify=True,
        )
        tags = {"amenity": ["hospital", "clinic", "shelter", "school", "fire_station"]}
        pois = ox.features_from_point(
            (CHENNAI_CENTER_LAT, CHENNAI_CENTER_LON),
            tags=tags,
            dist=CHENNAI_RADIUS_M,
        )
        fac_rows: list[dict[str, Any]] = []
        for _, row in pois.iterrows():
            geom = row.geometry
            if geom is None:
                continue
            pt = geom.centroid if geom.geom_type != "Point" else geom
            amenity = str(row.get("amenity", "shelter"))
            ftype = (
                "hospital"
                if amenity in ("hospital", "clinic")
                else ("fire_station" if amenity == "fire_station" else "shelter")
            )
            name = row.get("name")
            if not isinstance(name, str) or not name.strip():
                name = f"Chennai {ftype.replace('_', ' ').title()}"
            fac_rows.append({"name": name, "facility_type": ftype, "geometry": pt})

        if len(fac_rows) < 3:
            _, fallback_fac = _build_fallback_chennai_graph()
            facilities_gdf = fallback_fac
        else:
            facilities_gdf = gpd.GeoDataFrame(fac_rows[:25], crs="EPSG:4326")
    except Exception as exc:
        source = f"fallback_offline ({type(exc).__name__})"
        graph, facilities_gdf = _build_fallback_chennai_graph()

    ox.save_graphml(graph, filepath=graphml_path)
    _, edges_gdf = ox.graph_to_gdfs(graph)
    edges_clean = edges_gdf.reset_index()[["u", "v", "key", "length", "geometry"]].copy()
    if "name" in edges_gdf.columns:
        edges_clean["name"] = edges_gdf.reset_index()["name"].astype(str)
    else:
        edges_clean["name"] = "Chennai Road"
    edges_clean.to_file(roads_geojson_path, driver="GeoJSON")
    facilities_gdf.to_file(facilities_path, driver="GeoJSON")

    meta_path.write_text(
        json.dumps(
            {
                "aoi": "Chennai (Adyar / Velachery)",
                "center": [CHENNAI_CENTER_LAT, CHENNAI_CENTER_LON],
                "radius_m": CHENNAI_RADIUS_M,
                "source": source,
                "road_edges": int(len(edges_clean)),
                "facilities": int(len(facilities_gdf)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "source": source,
        "graphml": str(graphml_path),
        "roads_geojson": str(roads_geojson_path),
        "facilities_geojson": str(facilities_path),
    }


def generate_resources_inventory() -> Path:
    """Create Chennai emergency response inventory JSON."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    inventory_path = CACHE_DIR / "resources_inventory.json"
    inventory = {
        "staging_bases": [
            {
                "id": "RES-BOAT-01",
                "resource_type": "rescue_boat",
                "name": "NDRF Inflatable Rescue Boat Unit Alpha",
                "units_available": 4,
                "capacity_people_per_unit": 8,
                "speed_kmh": 18.0,
                "base_name": "Adyar Fire & Rescue Staging Station",
                "lat": 12.9918,
                "lon": 80.2242,
            },
            {
                "id": "RES-AMB-01",
                "resource_type": "ambulance",
                "name": "108 Emergency Medical Ambulance Fleet",
                "units_available": 5,
                "capacity_people_per_unit": 2,
                "speed_kmh": 32.0,
                "base_name": "Guindy Multi-Specialty Emergency Hospital",
                "lat": 12.9862,
                "lon": 80.2145,
            },
            {
                "id": "RES-NDRF-01",
                "resource_type": "ndrf_team",
                "name": "SDRF / NDRF Swift-Water Extraction Team",
                "units_available": 3,
                "capacity_people_per_unit": 12,
                "speed_kmh": 24.0,
                "base_name": "Velachery Government Relief & Medical Camp",
                "lat": 12.9768,
                "lon": 80.2212,
            },
            {
                "id": "RES-AIR-01",
                "resource_type": "airlift",
                "name": "Coast Guard Relief Helicopter & Supply Drop",
                "units_available": 1,
                "capacity_people_per_unit": 14,
                "speed_kmh": 140.0,
                "base_name": "Taramani Helipad & Relief Depot",
                "lat": 12.9782,
                "lon": 80.2272,
            },
        ]
    }
    inventory_path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    return inventory_path


def generate_synthetic_satellite_geotiffs() -> dict[str, str]:
    """Generate georeferenced pre/post Optical, Sentinel-1 SAR, and Hyperspectral GeoTIFFs."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    h, w = 256, 256
    transform = from_bounds(*AOI_BOUNDS, w, h)
    crs = "EPSG:4326"

    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:h, 0:w]

    # Define two realistic Chennai flood zones: Adyar river overflow (north-central) + Velachery lake basin (south-west)
    flood_mask_1 = ((xx - 135) ** 2) / (52**2) + ((yy - 95) ** 2) / (30**2) <= 1.0
    flood_mask_2 = ((xx - 95) ** 2) / (38**2) + ((yy - 175) ** 2) / (32**2) <= 1.0
    flood_mask = flood_mask_1 | flood_mask_2

    # 1. Optical 4-band (Red, Green, Blue, NIR) pre & post
    pre_red = rng.uniform(0.18, 0.28, (h, w)).astype(np.float32)
    pre_green = rng.uniform(0.20, 0.30, (h, w)).astype(np.float32)
    pre_blue = rng.uniform(0.14, 0.22, (h, w)).astype(np.float32)
    pre_nir = rng.uniform(0.38, 0.55, (h, w)).astype(np.float32)

    post_red = pre_red.copy()
    post_green = pre_green.copy()
    post_blue = pre_blue.copy()
    post_nir = pre_nir.copy()

    # Inundated areas show high Green/Blue absorption drop in NIR (strong positive NDWI shift)
    post_green[flood_mask] = rng.uniform(0.24, 0.34, int(flood_mask.sum())).astype(np.float32)
    post_blue[flood_mask] = rng.uniform(0.22, 0.31, int(flood_mask.sum())).astype(np.float32)
    post_red[flood_mask] = rng.uniform(0.12, 0.19, int(flood_mask.sum())).astype(np.float32)
    post_nir[flood_mask] = rng.uniform(0.04, 0.10, int(flood_mask.sum())).astype(np.float32)

    opt_pre_path = SAMPLE_DIR / "sat_optical_pre.tif"
    opt_post_path = SAMPLE_DIR / "sat_optical_post.tif"
    for path, bands in [
        (opt_pre_path, [pre_red, pre_green, pre_blue, pre_nir]),
        (opt_post_path, [post_red, post_green, post_blue, post_nir]),
    ]:
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=4,
            dtype="float32",
            crs=crs,
            transform=transform,
        ) as dst:
            for idx, arr in enumerate(bands, start=1):
                dst.write(arr, idx)

    # 2. Sentinel-1 SAR (VV, VH linear backscatter) pre & post
    sar_pre_vv = rng.gamma(shape=4.0, scale=0.06, size=(h, w)).astype(np.float32)
    sar_pre_vh = rng.gamma(shape=3.0, scale=0.02, size=(h, w)).astype(np.float32)
    sar_post_vv = sar_pre_vv.copy()
    sar_post_vh = sar_pre_vh.copy()
    # Standing flood water acts as specular reflector -> sharp drop in SAR backscatter (dB drop)
    sar_post_vv[flood_mask] *= 0.14
    sar_post_vh[flood_mask] *= 0.18

    sar_pre_path = SAMPLE_DIR / "sat_sar_pre.tif"
    sar_post_path = SAMPLE_DIR / "sat_sar_post.tif"
    for path, bands in [
        (sar_pre_path, [sar_pre_vv, sar_pre_vh]),
        (sar_post_path, [sar_post_vv, sar_post_vh]),
    ]:
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=2,
            dtype="float32",
            crs=crs,
            transform=transform,
        ) as dst:
            for idx, arr in enumerate(bands, start=1):
                dst.write(arr, idx)

    # 3. 6-band Hyperspectral/Multispectral GeoTIFF (Blue, Green, Red, RedEdge, NIR, SWIR)
    swir = rng.uniform(0.22, 0.35, (h, w)).astype(np.float32)
    swir[flood_mask] = rng.uniform(0.02, 0.06, int(flood_mask.sum())).astype(np.float32)
    red_edge = (post_red + post_nir) * 0.5
    hyper_path = SAMPLE_DIR / "sat_hyperspectral_post.tif"
    with rasterio.open(
        hyper_path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=6,
        dtype="float32",
        crs=crs,
        transform=transform,
    ) as dst:
        for idx, arr in enumerate(
            [post_blue, post_green, post_red, red_edge, post_nir, swir], start=1
        ):
            dst.write(arr, idx)

    return {
        "optical_pre": str(opt_pre_path),
        "optical_post": str(opt_post_path),
        "sar_pre": str(sar_pre_path),
        "sar_post": str(sar_post_path),
        "hyperspectral_post": str(hyper_path),
    }


def generate_sample_uav_telemetry_and_checkpoints() -> dict[str, str]:
    """Create Chennai UAV flight telemetry + ground-truth MPE checkpoint file."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    intrinsics = {
        "fx": 920.0,
        "fy": 920.0,
        "cx": 640.0,
        "cy": 360.0,
        "width": 1280,
        "height": 720,
    }
    frames = []
    num_frames = 90
    fps = 15.0
    for idx in range(num_frames):
        t = idx / fps
        frac = idx / max(1, num_frames - 1)
        frames.append(
            {
                "frame_idx": idx,
                "timestamp_sec": round(t, 4),
                "lat": round(12.9785 + frac * 0.0085, 7),
                "lon": round(80.2175 + math.sin(frac * math.pi) * 0.0035, 7),
                "alt_agl_m": round(82.0 + math.sin(frac * 2.0 * math.pi) * 1.5, 2),
                "alt_msl_m": 92.0,
                "yaw_deg": round(18.0 + frac * 12.0, 2),
                "pitch_deg": 0.0,
                "roll_deg": 0.0,
                "gimbal_pitch_deg": -58.0,
                "gimbal_yaw_deg": 0.0,
            }
        )

    telemetry_path = SAMPLE_DIR / "uav_telemetry.json"
    telemetry_path.write_text(
        json.dumps({"fps": fps, "intrinsics": intrinsics, "frames": frames}, indent=2),
        encoding="utf-8",
    )
    return {"telemetry": str(telemetry_path)}


def prepare_all(force_osm_refresh: bool = False) -> dict[str, Any]:
    """Run all Phase 1 Chennai data & cache generation steps."""
    osm = fetch_chennai_osm_cache(force_refresh=force_osm_refresh)
    inv = generate_resources_inventory()
    sat = generate_synthetic_satellite_geotiffs()
    uav = generate_sample_uav_telemetry_and_checkpoints()
    return {
        "osm": osm,
        "resources_inventory": str(inv),
        "satellite": sat,
        "uav": uav,
    }


if __name__ == "__main__":
    result = prepare_all()
    print(json.dumps(result, indent=2))
