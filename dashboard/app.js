/* Interactive Leaflet + H.264 UAV Video Sync + Dynamic Road Blockage Rerouting */

let missionData = null;
let blockedEdgeIds = new Set();

const map = L.map("map", { zoomControl: true }).setView([12.9825, 80.2205], 15);
L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  attribution: "&copy; OpenStreetMap contributors",
}).addTo(map);

const layers = {
  sar: L.layerGroup().addTo(map),
  optical: L.layerGroup(),
  roads: L.layerGroup().addTo(map),
  routes: L.layerGroup().addTo(map),
  facilities: L.layerGroup().addTo(map),
  zones: L.layerGroup().addTo(map),
  detections: L.layerGroup().addTo(map),
};

const detectionMarkers = new Map();

function showToast(msg, durationMs = 3200) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => el.classList.add("hidden"), durationMs);
}

async function fetchJson(url, opts = {}) {
  const resp = await fetch(url, opts);
  if (!resp.ok) {
    const txt = await resp.text();
    throw new Error(`HTTP ${resp.status}: ${txt}`);
  }
  return resp.json();
}

function renderKPIs(data) {
  const dets = data.detections || [];
  const people = dets.filter((d) => d.object_class === "person").length;
  const vehicles = dets.filter((d) => d.object_class === "vehicle").length;
  document.getElementById("kpiDetections").textContent = `${dets.length} Objects`;
  document.getElementById("kpiDetBreakdown").textContent = `${people} person · ${vehicles} vehicle`;

  const sat = data.satellite_summary || {};
  document.getElementById("kpiFloodArea").textContent = `${(sat.flood_area_sq_km || 0).toFixed(2)} km²`;
  const sarDb = sat.band_indices?.mean_sar_drop_db_flooded ?? "--";
  const dNdwi = sat.band_indices?.mean_delta_ndwi_flooded ?? "--";
  document.getElementById("kpiSatIndices").textContent = `SAR ${sarDb} dB · ΔNDWI ${dNdwi}`;

  const rs = data.road_stats || {};
  document.getElementById("kpiRoads").textContent = `${rs.passable_segments ?? 0}/${rs.total_segments ?? 0} Open`;
  document.getElementById("kpiFloodedRoads").textContent = `${rs.blocked_segments ?? 0} blocked (${rs.flooded_road_km ?? 0} km flooded)`;

  const mpe = data.mpe_metrics || {};
  const mpeVal = mpe.mean_positional_error_m ?? "--";
  document.getElementById("kpiMpe").textContent = `${mpeVal} m`;
  document.getElementById("kpiMpeStatus").textContent = mpe.passes_10m_target
    ? `PASS (<= ${mpe.target_mpe_m} m target)`
    : "REVIEW NEEDED";

  const int8 = data.edge_benchmark?.variants?.onnx_int8 || {};
  document.getElementById("kpiFps").textContent = `${int8.fps ?? "--"} FPS`;
  document.getElementById("kpiLatency").textContent = `${int8.mean_latency_ms ?? "--"} ms/frame (${int8.model_size_mb ?? "--"} MB)`;

  const llm = data.llm_status || {};
  const traceModes = [...new Set((data.agent_trace || []).map((t) => t.llm_mode))];
  const llmEl = document.getElementById("llmBadge");
  if (traceModes.includes("gemini_live") || traceModes.includes("gemini_cached")) {
    llmEl.textContent = `LLM: ${llm.gemini_model || "gemini-3.8-flash"} (Active)`;
    llmEl.className = "pill pill-ok";
  } else {
    llmEl.textContent = `LLM: Offline Fallback (${llm.gemini_model || "gemini-3.8-flash"} ready)`;
    llmEl.className = "pill pill-warn";
  }
}

function renderVideoAndDetections(data) {
  const video = document.getElementById("uavVideo");
  const targetSrc = `${data.video_url || "/outputs/annotated_uav.mp4"}?t=${Date.now()}`;
  if (!video.getAttribute("data-loaded")) {
    video.src = targetSrc;
    video.setAttribute("data-loaded", "1");
  }

  const dets = data.detections || [];
  document.getElementById("detCountLabel").textContent = `${dets.length} records`;
  const listEl = document.getElementById("detectionList");
  listEl.innerHTML = "";

  dets.forEach((det) => {
    const item = document.createElement("div");
    item.className = "det-item";
    item.dataset.id = det.id;
    item.dataset.ts = det.timestamp_sec;
    item.innerHTML = `
      <div>
        <strong>${det.id}</strong> &middot; <span style="color:${det.object_class === "person" ? "#fbbf24" : "#34d399"}">${det.object_class}</span>
        <div class="muted" style="font-size:11px">${det.lat.toFixed(5)}, ${det.lon.toFixed(5)} &middot; ${det.damage_level}</div>
      </div>
      <div style="text-align:right">
        <span class="badge">t=${det.timestamp_sec.toFixed(2)}s</span>
        <div class="muted" style="font-size:11px">${(det.confidence * 100).toFixed(0)}%</div>
      </div>
    `;
    item.addEventListener("click", () => {
      video.currentTime = det.timestamp_sec;
      const marker = detectionMarkers.get(det.id);
      if (marker) {
        map.panTo([det.lat, det.lon]);
        marker.openPopup();
      }
      document.querySelectorAll(".det-item").forEach((n) => n.classList.remove("active"));
      item.classList.add("active");
    });
    listEl.appendChild(item);
  });

  video.ontimeupdate = () => {
    const t = video.currentTime;
    document.getElementById("videoTimeBadge").textContent = `t = ${t.toFixed(2)}s`;
    document.querySelectorAll(".det-item").forEach((n) => {
      const dt = Math.abs(parseFloat(n.dataset.ts) - t);
      n.classList.toggle("active", dt < 0.25);
    });
  };
}

async function renderSatelliteAndFacilities() {
  layers.sar.clearLayers();
  layers.optical.clearLayers();
  layers.facilities.clearLayers();

  try {
    const sar = await fetchJson("/api/layers/sar_flood");
    L.geoJSON(sar, {
      style: { color: "#38bdf8", weight: 2, fillColor: "#0284c7", fillOpacity: 0.34 },
      onEachFeature: (f, l) => l.bindPopup(`<b>Sentinel-1 SAR Flood Zone</b><br>Damage: ${f.properties.damage_level}<br>Area: ${f.properties.area_sq_km} km²`),
    }).addTo(layers.sar);
  } catch (e) { console.warn(e); }

  try {
    const opt = await fetchJson("/api/layers/optical_damage");
    L.geoJSON(opt, {
      style: { color: "#f59e0b", weight: 2, fillColor: "#d97706", fillOpacity: 0.28 },
      onEachFeature: (f, l) => l.bindPopup(`<b>Optical ΔNDWI Damage</b><br>Tier: ${f.properties.damage_level}`),
    }).addTo(layers.optical);
  } catch (e) { console.warn(e); }

  try {
    const fac = await fetchJson("/api/layers/facilities");
    L.geoJSON(fac, {
      pointToLayer: (f, latlng) =>
        L.circleMarker(latlng, {
          radius: 7,
          color: "#ffffff",
          weight: 2,
          fillColor: f.properties.facility_type === "hospital" ? "#ef4444" : "#a855f7",
          fillOpacity: 0.95,
        }),
      onEachFeature: (f, l) =>
        l.bindPopup(`<b>${f.properties.name}</b><br>Type: ${f.properties.facility_type}`),
    }).addTo(layers.facilities);
  } catch (e) { console.warn(e); }
}

function renderDynamicMapLayers(data) {
  layers.roads.clearLayers();
  layers.routes.clearLayers();
  layers.zones.clearLayers();
  layers.detections.clearLayers();
  detectionMarkers.clear();

  // Roads (clickable to toggle blockage)
  if (data.roads_geojson) {
    L.geoJSON(data.roads_geojson, {
      style: (feat) => ({
        color: feat.properties.passable ? "#22c55e" : "#ef4444",
        weight: feat.properties.passable ? 4 : 5,
        opacity: 0.85,
        dashArray: feat.properties.passable ? null : "6 5",
      }),
      onEachFeature: (feat, layer) => {
        const p = feat.properties;
        const container = document.createElement("div");
        container.innerHTML = `
          <b>${p.name}</b><br>
          Edge: <code>${p.edge_id}</code><br>
          Status: <b>${p.passable ? "PASSABLE" : `BLOCKED (${p.block_reason})`}</b><br>
          Length: ${p.length_m} m<br>
        `;
        const btn = document.createElement("button");
        btn.className = "btn btn-primary";
        btn.style.marginTop = "6px";
        btn.textContent = blockedEdgeIds.has(p.edge_id)
          ? "Unblock Road & Reroute"
          : "Block Road & Reroute Agents";
        btn.onclick = () => toggleRoadBlockage(p.edge_id);
        container.appendChild(btn);
        layer.bindPopup(container);
      },
    }).addTo(layers.roads);
  }

  // Priority Zones
  (data.zones || []).forEach((z) => {
    const circle = L.circle([z.center_lat, z.center_lon], {
      radius: 90,
      color: z.priority_rank === 1 ? "#ef4444" : "#f59e0b",
      weight: 2,
      fillOpacity: 0.16,
    }).bindPopup(
      `<b>#${z.priority_rank} ${z.zone_id}</b><br>Score: ${z.priority_score}<br>Damage: ${z.damage_level}<br>Trapped: ~${z.trapped_people}<br>Mode: ${z.recommended_transport}`
    );
    circle.addTo(layers.zones);
  });

  // Rescue Routes
  (data.dispatch_orders || []).forEach((ord) => {
    const gj = ord.route?.geometry_geojson;
    if (!gj) return;
    L.geoJSON(gj, {
      style: {
        color: ord.route.transport_mode === "ambulance" ? "#f97316" : "#06b6d4",
        weight: 4,
        dashArray: ord.route.transport_mode === "ambulance" ? null : "8 6",
      },
      onEachFeature: (_, l) =>
        l.bindPopup(
          `<b>${ord.order_id} &rarr; ${ord.zone_id}</b><br>${ord.unit_count}x ${ord.resource_type}<br>${ord.route.distance_km} km &middot; ETA ${ord.route.eta_min} min`
        ),
    }).addTo(layers.routes);
  });

  // Georeferenced Detections
  (data.detections || []).forEach((det) => {
    const m = L.circleMarker([det.lat, det.lon], {
      radius: 5,
      color: "#0b111b",
      weight: 1.5,
      fillColor: det.object_class === "person" ? "#fbbf24" : "#10b981",
      fillOpacity: 0.92,
    }).bindPopup(
      `<b>${det.id} (${det.object_class})</b><br>Conf: ${(det.confidence * 100).toFixed(1)}%<br>Time: ${det.timestamp_sec.toFixed(2)}s<br>Coords: ${det.lat.toFixed(6)}, ${det.lon.toFixed(6)}`
    );
    m.on("click", () => {
      document.getElementById("uavVideo").currentTime = det.timestamp_sec;
    });
    m.addTo(layers.detections);
    detectionMarkers.set(det.id, m);
  });
}

function renderSidebar(data) {
  // 1. Zones & Dispatch
  const zonesEl = document.getElementById("zonesList");
  zonesEl.innerHTML = "";
  (data.zones || []).forEach((z) => {
    const sevClass = `sev-${z.damage_level.split(" ")[0]}`;
    const card = document.createElement("div");
    card.className = "card";
    card.style.cursor = "pointer";
    card.innerHTML = `
      <div class="card-title-row">
        <strong>#${z.priority_rank} ${z.zone_id} (${z.cluster_id})</strong>
        <span class="sev-badge ${sevClass}">${z.damage_level}</span>
      </div>
      <div>Score: <b>${z.priority_score}</b> &middot; ~${z.trapped_people} trapped &middot; Mode: <b>${z.recommended_transport}</b></div>
      <div class="muted" style="margin-top:4px;font-size:11px">${z.rationale}</div>
    `;
    card.onclick = () => map.setView([z.center_lat, z.center_lon], 16);
    zonesEl.appendChild(card);
  });

  const dispEl = document.getElementById("dispatchList");
  dispEl.innerHTML = "";
  (data.dispatch_orders || []).forEach((o) => {
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `
      <div class="card-title-row">
        <strong>${o.order_id} &rarr; ${o.zone_id}</strong>
        <span class="badge">${o.unit_count}x ${o.resource_type}</span>
      </div>
      <div>From: ${o.route.origin_name}</div>
      <div class="muted" style="font-size:11px;margin-top:3px">${o.rationale}</div>
    `;
    dispEl.appendChild(card);
  });

  // 2. Agent Trace
  const traceEl = document.getElementById("agentTraceList");
  traceEl.innerHTML = "";
  (data.agent_trace || []).forEach((t) => {
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `
      <div class="card-title-row">
        <strong>${t.step_idx}. ${t.agent_name}</strong>
        <span class="badge">${t.llm_mode} &middot; ${t.duration_ms} ms</span>
      </div>
      <div class="muted" style="font-size:11px;margin-bottom:4px">Tools: ${(t.tool_calls || []).join(", ")}</div>
      <div>${t.rationale}</div>
    `;
    traceEl.appendChild(card);
  });

  // 3. Metrics & Benchmarks
  const mpe = data.mpe_metrics || {};
  document.getElementById("mpeSummaryBox").innerHTML = `
    <table class="mini-table">
      <tr><th>Metric</th><th>Value</th></tr>
      <tr><td>Exact Geometric Mean Error</td><td>${mpe.exact_mean_error_m ?? "--"} m</td></tr>
      <tr><td>MPE (w/ GNSS + IMU noise)</td><td><b>${mpe.mean_positional_error_m ?? "--"} m</b></td></tr>
      <tr><td>Median / P90 Error</td><td>${mpe.median_error_m ?? "--"} m / ${mpe.p90_error_m ?? "--"} m</td></tr>
      <tr><td>YOLO11n End-to-End MPE (${mpe.yolo_detection_count_evaluated ?? 0} dets)</td><td>${mpe.yolo_detection_mpe_m ?? "--"} m</td></tr>
      <tr><td>Target (&le; 10.0 m)</td><td><b>${mpe.passes_10m_target ? "PASSED" : "FAILED"}</b></td></tr>
    </table>
  `;
  document.getElementById("mpeChartImg").src = `/outputs/mpe_report.png?t=${Date.now()}`;
  document.getElementById("satChartImg").src = `/outputs/satellite_comparison.png?t=${Date.now()}`;

  const vars = data.edge_benchmark?.variants || {};
  let rows = "";
  Object.entries(vars).forEach(([k, v]) => {
    rows += `<tr><td>${k}</td><td>${v.model_size_mb} MB</td><td>${v.mean_latency_ms} ms</td><td><b>${v.fps}</b></td></tr>`;
  });
  document.getElementById("edgeBenchTable").innerHTML = `
    <table class="mini-table">
      <tr><th>Variant</th><th>Size</th><th>Latency</th><th>FPS</th></tr>
      ${rows}
    </table>
  `;
}

function renderAll(data) {
  missionData = data;
  blockedEdgeIds = new Set(data.blocked_edge_ids || []);
  renderKPIs(data);
  renderVideoAndDetections(data);
  renderDynamicMapLayers(data);
  renderSidebar(data);
}

async function toggleRoadBlockage(edgeId) {
  if (blockedEdgeIds.has(edgeId)) {
    blockedEdgeIds.delete(edgeId);
  } else {
    blockedEdgeIds.add(edgeId);
  }
  showToast("Updating road blockages & rerouting 5-agent crew...");
  try {
    const updated = await fetchJson("/api/reroute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ blocked_edge_ids: Array.from(blockedEdgeIds) }),
    });
    renderAll(updated);
    showToast(`Rerouted! Active user road blocks: ${blockedEdgeIds.size}`);
  } catch (err) {
    showToast(`Reroute failed: ${err.message}`, 5000);
  }
}

async function initDashboard() {
  try {
    const data = await fetchJson("/api/mission/summary");
    renderAll(data);
    await renderSatelliteAndFacilities();
  } catch (err) {
    showToast(`Failed to load mission: ${err.message}`, 5000);
  }
}

// Event Listeners
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

document.querySelectorAll(".layer-toggles input").forEach((chk) => {
  chk.addEventListener("change", () => {
    const grp = layers[chk.dataset.layer];
    if (!grp) return;
    if (chk.checked) map.addLayer(grp);
    else map.removeLayer(grp);
  });
});

document.getElementById("btnRunPipeline").addEventListener("click", async (e) => {
  const btn = e.currentTarget;
  btn.disabled = true;
  showToast("Running full end-to-end pipeline (YOLO11n + Georef + SAR/Optical + Agents)...", 8000);
  try {
    const data = await fetchJson("/api/run-pipeline", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    document.getElementById("uavVideo").removeAttribute("data-loaded");
    renderAll(data);
    await renderSatelliteAndFacilities();
    showToast("Full pipeline completed!");
  } catch (err) {
    showToast(`Pipeline error: ${err.message}`, 5000);
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("btnResetRoads").addEventListener("click", async () => {
  blockedEdgeIds.clear();
  const updated = await fetchJson("/api/reroute", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ blocked_edge_ids: [] }),
  });
  renderAll(updated);
  showToast("Cleared user road blockages & restored routes.");
});

document.getElementById("uploadVideoInput").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const form = new FormData();
  form.append("video", file);
  showToast(`Uploading ${file.name} and running ONNX + Agent pipeline...`, 10000);
  try {
    const resp = await fetch("/api/upload-run", { method: "POST", body: form });
    if (!resp.ok) throw new Error(await resp.text());
    const data = await resp.json();
    document.getElementById("uavVideo").removeAttribute("data-loaded");
    renderAll(data);
    showToast(`Processed ${file.name} cleanly!`);
  } catch (err) {
    showToast(`Upload run failed: ${err.message}`, 5000);
  }
});

initDashboard();
