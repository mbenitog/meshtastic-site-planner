# Ultra backend: coverage over the measured 2.5 m surface of Spain

A FastAPI service (`backend/ultra`) with a native ITM/Longley-Rice engine for
CPU and GPU. The browser/WASM planner is unaffected and stays the default.

## Running it

```bash
git submodule update --init splat
python3 -m venv .venv && . .venv/bin/activate
pip install -r backend/requirements-ultra.txt
bash engine/build_native.sh          # the GPU runner needs ocl-icd-opencl-dev
uvicorn backend.ultra.main:app --port 8000
```

or with Docker: `docker compose up --build`, adding `-f docker-compose.gpu.yml`
for GPUs. Settings are in [ENV_VARS.md](../ENV_VARS.md). Tests:
`python -m pytest tests/ultra`.

The site expects the API at `<its own origin>/ultra-api`, so proxy that path to
the service, or type another address in *Simulation Options*:

```nginx
location /ultra-api/ {
    proxy_pass http://127.0.0.1:8000/ultra-api/;
}
```

## From request to map

1. **Surface** (`ign.py`, `surface.py`). IGN's WCS layers are fetched in fixed
   blocks of 1000 x 1000 cells, cached for good and shared by every site:
   - `Elevacion*_5`: bare ground.
   - `mdsn_e025`, `mdsn_v025`: height of buildings and of vegetation, 2.5 m.
   - `mds05`: absolute surface, 5 m, used where the 2.5 m survey is missing.

   Mainland, Balearics, Ceuta and Melilla use EPSG:25830; the Canaries,
   EPSG:4083. Land beyond the border comes from the global 30 m terrain model,
   without buildings. A download that keeps failing fails the job: it is never taken
   for flat ground.
   The cell grows with the radius: 2.5 m up to 50 km and 5 m up to 150.
2. **Coverage** (`engine.py`, `coverage.py`). One persistent process per GPU
   takes tiles from a queue. The kernel walks each path directly over the
   surface in device memory. It looks for the horizons with two small tables of
   the highest ground around each block, which let it skip most of the path. An interrupted job resumes when requested again.
3. **Map** (`render.py`). `signal.bin` holds the levels in compressed
   chunks (`signalfile.py`), at full detail and repeatedly halved. Map tiles are rendered on request from the level
   that matches the zoom, so changing colours never recomputes anything and the
   browser never loads the whole grid.

Jobs run one at a time.

## Model notes

- Level = transmit power + both antenna gains (dBi) - cable loss + calibration
  - ITM path loss.
- Antenna heights count from the top of whatever is at that point: the roof, if
  it is a building.
- With trees enabled, canopy is an obstacle, a mast stands in a 10 m clearing,
  and a receiver under trees loses up to 30 dB more depending on their height
  (ITU-R P.833, assuming arrival at about 15 degrees). This is an estimate.
- `rough_terrain` (GPU only, experimental) adds what the vertical cut between the
  node and a cell leaves out, or ITM ignores:
  - Ridges between the first and the last one (ITU-R P.526 string analysis),
    weighted to match a parabolic equation solution over real profiles.
  - Diffuse scattering on slopes the node lights up, within 10 km of each cell
    (`scatter.py`, `scatter.cl`), with the coefficient measured at 900 MHz on
    wooded slopes: -21.1 dB, +-2.9 (Driessen, IEEE JSAC 18-3, 2000). Bare rock
    or meadows may differ. It is worked out on a 40 m grid (80 m for ranges over
    50 km), so it does not see streets or single buildings.

  It has not been checked against field measurements. The search for sites
  ignores it.
- The CPU and GPU runners agree within 1 dB in 99.9 % of cells. SPLAT!'s ITM
  code keeps state in static variables; `itwom_threadsafe.cpp` makes them
  per-thread, without which multi-threaded results are wrong.

## API

| Route | |
| --- | --- |
| `POST /ultra/jobs` | Coverage of one node. An identical request reuses the result. |
| `POST /ultra/best-site` | Best places for a node within `search_radius_km`, by area added to `existing_jobs`. |
| `GET /ultra/jobs/{id}`, `POST .../cancel` | State and result. |
| `GET /ultra/tiles/{z}/{x}/{y}.png?jobs=a,b` | Map tiles. `mode` is `signal`, `count` or `gaps`. |
| `GET /ultra/combined/stats?jobs=a,b` | Areas covered jointly, redundantly and by each node alone. |
| `POST /ultra/jobs/{id}/measurements` | Compare readings (`lat`, `lon`, `rssi`, `snr`) with the prediction. |
| `GET /ultra/jobs/{id}/export.zip` | Georeferenced PNG for GIS. |
| `GET /ultra/signal?jobs=&lat=&lon=` | Level of each job at a point. |
| `POST /ultra/profile` | Surface and ground heights between two points. |
| `GET /ultra/jobs/{id}/preview` | Small lat/lon grid. |
| `DELETE /ultra/jobs/{id}` | Forget a result and free its space. |
| `POST /elevation/probe` | Ground and surface height at a point. |

Measurements: when RSSI is reported with a negative SNR the signal is taken as
RSSI + SNR; with SNR alone, a 250 kHz channel and a 6 dB noise figure are
assumed.
