"""OSMnx + NetworkX spatial reasoning, flood road-blocking, and safe rescue routing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import networkx as nx
import osmnx as ox
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from geo.camera_math import haversine_m
from schemas.contracts import RoutePlan

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "data" / "cache"
OUTPUTS_DIR = ROOT_DIR / "outputs"


def _nearest_node(graph: nx.MultiDiGraph, lat: float, lon: float) -> Any:
    """Find nearest graph node to (lat, lon) without requiring scikit-learn."""
    best_node = None
    best_dist = float("inf")
    for nid, data in graph.nodes(data=True):
        n_lat = float(data.get("y", 0.0))
        n_lon = float(data.get("x", 0.0))
        d = haversine_m(lat, lon, n_lat, n_lon)
        if d < best_dist:
            best_dist = d
            best_node = nid
    if best_node is None:
        raise RuntimeError("Road graph has no nodes")
    return best_node


def _edge_geometry(graph: nx.MultiDiGraph, u: Any, v: Any, data: dict[str, Any]) -> LineString:
    geom = data.get("geometry")
    if isinstance(geom, LineString):
        return geom
    u_data = graph.nodes[u]
    v_data = graph.nodes[v]
    return LineString(
        [(float(u_data["x"]), float(u_data["y"])), (float(v_data["x"]), float(v_data["y"]))]
    )


class SpatialRouter:
    """Evaluates road passability against flood polygons and computes safe rescue routes."""

    def __init__(
        self,
        graphml_path: Path = CACHE_DIR / "chennai_roads.graphml",
        facilities_path: Path = CACHE_DIR / "chennai_facilities.geojson",
        sar_flood_path: Path = OUTPUTS_DIR / "sat_sar_flood.geojson",
        optical_damage_path: Path = OUTPUTS_DIR / "sat_optical_damage.geojson",
        extra_blocked_edge_ids: set[str] | None = None,
    ) -> None:
        self.graphml_path = graphml_path
        self.facilities_path = facilities_path
        self.graph: nx.MultiDiGraph = ox.load_graphml(graphml_path)
        self.facilities_gdf: gpd.GeoDataFrame = (
            gpd.read_file(facilities_path) if facilities_path.exists() else gpd.GeoDataFrame()
        )
        self.extra_blocked_edge_ids: set[str] = set(extra_blocked_edge_ids or set())
        self.flood_union = self._load_flood_union(sar_flood_path, optical_damage_path)
        self.roads_geojson = self._annotate_edges()

    @staticmethod
    def _load_flood_union(sar_path: Path, opt_path: Path) -> Any:
        geoms: list[Any] = []
        for path in (sar_path, opt_path):
            if path.exists():
                gdf = gpd.read_file(path)
                for geom in gdf.geometry:
                    if geom is not None and not geom.is_empty:
                        geoms.append(geom)
        return unary_union(geoms) if geoms else None

    def _annotate_edges(self) -> dict[str, Any]:
        """Mark flooded and user-blocked edges in-place and build GeoJSON FeatureCollection."""
        features: list[dict[str, Any]] = []
        seen_undirected: set[tuple[str, str, int]] = set()

        for u, v, key, data in self.graph.edges(keys=True, data=True):
            edge_id = f"{u}-{v}-{key}"
            rev_id = f"{v}-{u}-{key}"
            geom = _edge_geometry(self.graph, u, v, data)
            length_m = float(data.get("length", geom.length * 110000.0))

            user_blocked = edge_id in self.extra_blocked_edge_ids or rev_id in self.extra_blocked_edge_ids
            flooded = bool(self.flood_union is not None and geom.intersects(self.flood_union))

            passable = not (user_blocked or flooded)
            block_reason = (
                "user_blocked" if user_blocked else ("flooded" if flooded else None)
            )

            data["edge_id"] = edge_id
            data["passable"] = passable
            data["block_reason"] = block_reason
            data["length"] = length_m

            canon = tuple(sorted((str(u), str(v)))) + (int(key),)
            if canon not in seen_undirected:
                seen_undirected.add(canon)
                features.append(
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[round(x, 7), round(y, 7)] for x, y in geom.coords],
                        },
                        "properties": {
                            "edge_id": edge_id,
                            "reverse_edge_id": rev_id,
                            "name": str(data.get("name", "Chennai Road")),
                            "length_m": round(length_m, 1),
                            "passable": passable,
                            "block_reason": block_reason,
                        },
                    }
                )
        return {"type": "FeatureCollection", "features": features}

    def passable_subgraph(self) -> nx.MultiDiGraph:
        """Return view/copy of graph retaining only passable road edges."""
        g_ok = nx.MultiDiGraph(crs=self.graph.graph.get("crs", "EPSG:4326"))
        for nid, ndata in self.graph.nodes(data=True):
            g_ok.add_node(nid, **ndata)
        for u, v, key, data in self.graph.edges(keys=True, data=True):
            if data.get("passable", True):
                g_ok.add_edge(u, v, key=key, **data)
        return g_ok

    def road_stats(self) -> dict[str, Any]:
        total = len(self.roads_geojson["features"])
        blocked = sum(1 for f in self.roads_geojson["features"] if not f["properties"]["passable"])
        flooded_km = sum(
            f["properties"]["length_m"] / 1000.0
            for f in self.roads_geojson["features"]
            if f["properties"]["block_reason"] == "flooded"
        )
        return {
            "total_segments": total,
            "passable_segments": total - blocked,
            "blocked_segments": blocked,
            "flooded_road_km": round(flooded_km, 3),
        }

    def find_nearest_accessible_facilities(
        self,
        lat: float,
        lon: float,
        facility_type: str | None = None,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Rank nearby hospitals/shelters/fire stations and test road reachability."""
        if self.facilities_gdf.empty:
            return []

        g_passable = self.passable_subgraph()
        src_node = _nearest_node(self.graph, lat, lon)
        results: list[dict[str, Any]] = []

        for _, row in self.facilities_gdf.iterrows():
            ftype = str(row.get("facility_type", "shelter"))
            if facility_type and ftype != facility_type:
                continue
            geom = row.geometry
            if geom is None:
                continue
            pt = geom.centroid if geom.geom_type != "Point" else geom
            f_lat, f_lon = float(pt.y), float(pt.x)
            straight_m = haversine_m(lat, lon, f_lat, f_lon)

            dst_node = _nearest_node(self.graph, f_lat, f_lon)
            road_reachable = False
            road_dist_m: float | None = None
            try:
                road_dist_m = float(
                    nx.shortest_path_length(g_passable, src_node, dst_node, weight="length")
                )
                road_reachable = True
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                road_reachable = False

            results.append(
                {
                    "name": str(row.get("name", "Facility")),
                    "facility_type": ftype,
                    "lat": round(f_lat, 6),
                    "lon": round(f_lon, 6),
                    "straight_distance_km": round(straight_m / 1000.0, 3),
                    "road_reachable": road_reachable,
                    "road_distance_km": round(road_dist_m / 1000.0, 3) if road_dist_m is not None else None,
                }
            )

        results.sort(key=lambda r: (not r["road_reachable"], r["straight_distance_km"]))
        return results[:limit]

    def compute_safe_route(
        self,
        zone_id: str,
        origin_name: str,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
        transport_mode: Literal["ambulance", "rescue_boat", "airlift"] = "ambulance",
        speed_kmh: float = 28.0,
    ) -> RoutePlan:
        """Compute shortest passable road route (avoiding flooded/blocked edges) or water/air route."""
        if transport_mode in ("rescue_boat", "airlift"):
            dist_km = haversine_m(origin_lat, origin_lon, dest_lat, dest_lon) / 1000.0
            eff_speed = 18.0 if transport_mode == "rescue_boat" else 140.0
            eta_min = (dist_km / max(eff_speed, 1.0)) * 60.0 + 2.0
            return RoutePlan(
                zone_id=zone_id,
                origin_name=origin_name,
                origin_lat=origin_lat,
                origin_lon=origin_lon,
                dest_lat=dest_lat,
                dest_lon=dest_lon,
                transport_mode=transport_mode,
                distance_km=round(dist_km, 3),
                eta_min=round(eta_min, 1),
                passable=True,
                geometry_geojson={
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [
                            [round(origin_lon, 7), round(origin_lat, 7)],
                            [round(dest_lon, 7), round(dest_lat, 7)],
                        ],
                    },
                    "properties": {"zone_id": zone_id, "mode": transport_mode},
                },
                blocked_edges_avoided=0,
            )

        orig_node = _nearest_node(self.graph, origin_lat, origin_lon)
        dest_node = _nearest_node(self.graph, dest_lat, dest_lon)

        # Count how many blocked edges the unrestricted shortest path would touch
        blocked_on_unrestricted = 0
        try:
            unrestricted = nx.shortest_path(self.graph, orig_node, dest_node, weight="length")
            for a, b in zip(unrestricted[:-1], unrestricted[1:]):
                edge_dict = self.graph.get_edge_data(a, b) or {}
                if any(not ed.get("passable", True) for ed in edge_dict.values()):
                    blocked_on_unrestricted += 1
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            pass

        g_passable = self.passable_subgraph()
        try:
            path_nodes = nx.shortest_path(g_passable, orig_node, dest_node, weight="length")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            direct_km = haversine_m(origin_lat, origin_lon, dest_lat, dest_lon) / 1000.0
            return RoutePlan(
                zone_id=zone_id,
                origin_name=origin_name,
                origin_lat=origin_lat,
                origin_lon=origin_lon,
                dest_lat=dest_lat,
                dest_lon=dest_lon,
                transport_mode="ambulance",
                distance_km=round(direct_km, 3),
                eta_min=999.0,
                passable=False,
                geometry_geojson={
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [
                            [round(origin_lon, 7), round(origin_lat, 7)],
                            [round(dest_lon, 7), round(dest_lat, 7)],
                        ],
                    },
                    "properties": {"zone_id": zone_id, "mode": "blocked"},
                },
                blocked_edges_avoided=blocked_on_unrestricted,
            )

        coords: list[list[float]] = [[round(origin_lon, 7), round(origin_lat, 7)]]
        total_m = haversine_m(
            origin_lat,
            origin_lon,
            float(g_passable.nodes[path_nodes[0]]["y"]),
            float(g_passable.nodes[path_nodes[0]]["x"]),
        )
        for a, b in zip(path_nodes[:-1], path_nodes[1:]):
            edge_dict = g_passable.get_edge_data(a, b)
            best_edge = min(edge_dict.values(), key=lambda ed: float(ed.get("length", 1e9)))
            total_m += float(best_edge.get("length", 0.0))
            geom = _edge_geometry(g_passable, a, b, best_edge)
            for x, y in geom.coords:
                coords.append([round(float(x), 7), round(float(y), 7)])
        total_m += haversine_m(
            float(g_passable.nodes[path_nodes[-1]]["y"]),
            float(g_passable.nodes[path_nodes[-1]]["x"]),
            dest_lat,
            dest_lon,
        )
        coords.append([round(dest_lon, 7), round(dest_lat, 7)])

        dist_km = total_m / 1000.0
        eta_min = (dist_km / max(speed_kmh, 1.0)) * 60.0 + 1.5
        return RoutePlan(
            zone_id=zone_id,
            origin_name=origin_name,
            origin_lat=origin_lat,
            origin_lon=origin_lon,
            dest_lat=dest_lat,
            dest_lon=dest_lon,
            transport_mode="ambulance",
            distance_km=round(dist_km, 3),
            eta_min=round(eta_min, 1),
            passable=True,
            geometry_geojson={
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {"zone_id": zone_id, "mode": "ambulance"},
            },
            blocked_edges_avoided=blocked_on_unrestricted,
        )

    def assess_zone_isolation(self, lat: float, lon: float) -> dict[str, Any]:
        """Determine whether a disaster zone is road-accessible or requires rescue boat / airlift."""
        zone_pt = Point(lon, lat)
        in_flood = bool(self.flood_union is not None and self.flood_union.contains(zone_pt))
        nearest_hosp = self.find_nearest_accessible_facilities(lat, lon, facility_type="hospital", limit=2)
        nearest_any = self.find_nearest_accessible_facilities(lat, lon, facility_type=None, limit=3)

        any_road_ok = any(f["road_reachable"] for f in nearest_any)
        # If zone centroid itself lies in flood polygon OR no nearby road corridor reaches a shelter/hospital
        if not any_road_ok:
            recommended = "airlift" if in_flood else "rescue_boat"
            road_accessible = False
        elif in_flood:
            recommended = "rescue_boat"
            road_accessible = False
        else:
            recommended = "ambulance"
            road_accessible = True

        # Local flooded road length within ~350 m buffer
        buf = zone_pt.buffer(0.0032)
        local_flood_km = 0.0
        for feat in self.roads_geojson["features"]:
            if feat["properties"]["block_reason"] == "flooded":
                line = LineString(feat["geometry"]["coordinates"])
                if line.intersects(buf):
                    local_flood_km += feat["properties"]["length_m"] / 1000.0

        return {
            "in_flood_polygon": in_flood,
            "road_accessible": road_accessible,
            "recommended_transport": recommended,
            "local_flooded_road_km": round(local_flood_km, 3),
            "nearest_hospitals": nearest_hosp,
            "nearest_facilities": nearest_any,
        }

    def export_roads_accessibility(self, output_path: Path = OUTPUTS_DIR / "roads_accessibility.geojson") -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.roads_geojson, indent=2), encoding="utf-8")
        return output_path


if __name__ == "__main__":
    router = SpatialRouter()
    out = router.export_roads_accessibility()
    stats = router.road_stats()
    hosp = router.find_nearest_accessible_facilities(12.9820, 80.2195, facility_type="hospital", limit=2)
    iso = router.assess_zone_isolation(12.9820, 80.2195)
    route = router.compute_safe_route(
        zone_id="ZONE-1",
        origin_name="Guindy Emergency Hospital",
        origin_lat=12.9862,
        origin_lon=80.2145,
        dest_lat=12.9820,
        dest_lon=80.2195,
    )
    print(json.dumps({"stats": stats, "hospitals": hosp, "isolation": iso, "route_passable": route.passable, "route_km": route.distance_km}, indent=2))
