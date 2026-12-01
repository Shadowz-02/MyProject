# Agentic AI-Powered Disaster Assessment & Emergency Response System

**PromptWars × TechSpark** solution aligned with **ISRO's Disaster Management Support Programme (DMSP)** — zero paid APIs, web-hostable via FastAPI + Leaflet, and reproducible on CPU-only hardware.

## Architecture & Capabilities
1. **Multimodal & Multi-Temporal Data (`data/fetch_and_prepare.py`)**: Combines Chennai (Adyar/Velachery) road graphs & critical facilities (OpenStreetMap/OSMnx), pre/post Optical GeoTIFFs, Sentinel-1 SAR VV/VH backscatter GeoTIFFs, 6-band Hyperspectral GeoTIFFs, and UAV video + GNSS/IMU/gimbal telemetry.
2. **Edge-Optimised Vision (`vision/`)**: Exports `yolo11n` to ONNX FP32 and dynamically quantized ONNX INT8 (`export_and_benchmark.py`), detects people & vehicles on UAV feeds, and outputs browser-playable H.264 annotated MP4 (`uav_detector.py`).
3. **Multi-Sensor Satellite Analysis (`vision/satellite_analyzer.py`)**: Computes Optical ΔNDWI, cloud-penetrating Sentinel-1 SAR backscatter log-ratio (dB), and Hyperspectral MNDWI/NDVI/NDMI/Red-Edge indices with 4-tier Joint Damage Scale polygons.
4. **Pinhole Camera Georeferencing (`geo/georeferencer.py`, `geo/evaluate_mpe.py`)**: Projects detection bottom-center pixels via `K⁻¹`, `R(yaw, pitch, roll)`, horizon-angle guard, and `pyproj` AEQD → WGS84 (`detections.geojson` / `detections.csv`), verified against the **≤ 10 m MPE** target.
5. **Spatial Reasoning & 5-Agent LangGraph Crew (`geo/spatial_router.py`, `agents/`)**: Intersects flooded/user-blocked road corridors with OSMnx/NetworkX and coordinates 5 specialized agents (`Image Interpretation`, `Damage Analysis`, `Spatial Reasoning`, `Prioritization`, `Emergency Response Planning`) powered by free-tier `gemini-3.8-flash` (`GEMINI_API_KEY` via `.env`, SHA-256 disk cache, exponential-backoff retry, and `LLM_MODE=offline` fallback).
6. **Web-Hostable Command Dashboard (`app/main.py`, `dashboard/`)**: FastAPI + Leaflet interface with synchronized H.264 UAV playback, clickable road-blockage what-if rerouting, live agent trace, MPE/FPS benchmarks, and GeoJSON/CSV downloads.

## Quick Start (Local or Hosted)

```bash
# 1. Create Python 3.12 virtual environment via uv
uv venv --python 3.12 .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate

# 2. Install CPU-only PyTorch + dependencies
uv pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Add your free Gemini API key (or set LLM_MODE=offline)

# 4. Run full end-to-end pipeline & test suite
python -m app.pipeline
pytest tests/ -v

# 5. Start the web server (http://localhost:8000)
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Docker Deployment
```bash
docker build -t promptwars-disaster-ai .
docker run -p 8000:8000 --env-file .env promptwars-disaster-ai
```

## Optional Cloud GPU Fine-Tuning
Use [notebooks/colab_train_export.ipynb](notebooks/colab_train_export.ipynb) on a free Google Colab T4 GPU to fine-tune `yolo11n` on FloodNet / RescueNet / xBD and export `.onnx` / TensorRT `.engine` weights into `models/`.
