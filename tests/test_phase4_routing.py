"""Phase 4 tests: OSMnx road blocking, safe rescue routing, cut-off isolation, and user blockage rerouting."""

from __future__ import annotations

from pathlib import Path

from geo.spatial_router import SpatialRouter


def test_road_accessibility_and_flood_blocking(tmp_path: Path) -> None:
    router = SpatialRouter()
    stats = router.road_stats()
    assert stats["total_segments"] > 0
    assert stats["blocked_segments"] > 0, "Expected flooded Chennai edges intersecting SAR/Optical polygons"

    out_path = router.export_roads_accessibility(tmp_path / "roads_accessibility.geojson")
    assert out_path.exists()


def test_nearest_facilities_and_zone_isolation() -> None:
    router = SpatialRouter()
    facilities = router.find_nearest_accessible_facilities(12.9815, 80.2180, limit=3)
    assert len(facilities) >= 1
    assert facilities[0]["name"]

    isolation = router.assess_zone_isolation(12.9815, 80.2180)
    assert isolation["recommended_transport"] in {"ambulance", "rescue_boat", "airlift"}
    assert isinstance(isolation["road_accessible"], bool)


def test_safe_route_and_dynamic_user_blockage_rerouting() -> None:
    baseline = SpatialRouter()
    # 1. Passable eastern corridor: Taramani Depot (12.9782, 80.2272) -> Velachery Camp (12.9768, 80.2212)
    route_base = baseline.compute_safe_route(
        zone_id="Z-OPEN",
        origin_name="Taramani Helipad & Relief Depot",
        origin_lat=12.9782,
        origin_lon=80.2272,
        dest_lat=12.9768,
        dest_lon=80.2212,
        transport_mode="ambulance",
    )
    assert route_base.passable is True
    assert route_base.distance_km > 0.2
    assert len(route_base.geometry_geojson["geometry"]["coordinates"]) >= 2

    # 2. Flooded western corridor: Guindy Hospital -> Velachery Camp is cut off by floodwaters
    route_flooded = baseline.compute_safe_route(
        zone_id="Z-FLOOD",
        origin_name="Guindy Hospital",
        origin_lat=12.9862,
        origin_lon=80.2145,
        dest_lat=12.9768,
        dest_lon=80.2212,
        transport_mode="ambulance",
    )
    assert route_flooded.passable is False
    assert route_flooded.blocked_edges_avoided > 0

    # 3. Dynamically block remaining passable edges (simulating UI road-blockage toggle)
    block_ids = {
        feat["properties"]["edge_id"]
        for feat in baseline.roads_geojson["features"]
        if feat["properties"]["passable"]
    }
    fully_blocked = SpatialRouter(extra_blocked_edge_ids=block_ids)
    route_blocked = fully_blocked.compute_safe_route(
        zone_id="Z-OPEN",
        origin_name="Taramani Helipad & Relief Depot",
        origin_lat=12.9782,
        origin_lon=80.2272,
        dest_lat=12.9768,
        dest_lon=80.2212,
        transport_mode="ambulance",
    )
    assert route_blocked.passable is False

    # 4. Boat/airlift route remains passable when ground corridors are severed
    boat_route = fully_blocked.compute_safe_route(
        zone_id="Z-OPEN",
        origin_name="Adyar Rescue Station",
        origin_lat=12.9918,
        origin_lon=80.2242,
        dest_lat=12.9768,
        dest_lon=80.2212,
        transport_mode="rescue_boat",
    )
    assert boat_route.passable is True
    assert boat_route.transport_mode == "rescue_boat"
