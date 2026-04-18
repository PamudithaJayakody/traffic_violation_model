# Traffic Violation API (Backend for SafeLink)

Backend for the **traffic violation** module of SafeLink. Handles report submission (with optional photo/video), listing, stats, and a placeholder for your **traffic violation** and **license plate** ML models.

## Run locally

```bash
cd traffic-violation-api
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 3001
```

## Connect the mobile app

In `SafeLink_Mobile_App/.env` set:

- **Android emulator:** `API_BASE_URL=http://10.0.2.2:3001`
- **Physical device (same Wi‑Fi):** `API_BASE_URL=http://YOUR_PC_IP:3001`
- **iOS simulator:** `API_BASE_URL=http://localhost:3001`

Then rebuild the app so it uses this API for traffic violation endpoints.

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST   | `/api/traffic-violations` | Submit report (JSON or multipart with optional `evidence` file) |
| GET    | `/api/traffic-violations` | List all reports |
| GET    | `/api/traffic-violations/stats` | Stats (total, underReview, resolved, pending) |
| GET    | `/api/traffic-violations/{id}` | Get one report |

## Your model files (already wired)

The API uses your two Ultralytics YOLO `.pt` models:

| File | Purpose |
|------|--------|
| **best_traffic.pt** | Traffic violation detection → `violation_category` |
| **best_plate.pt** | License plate detection → crop → OCR → `license_plate` |

**Option A — Copy into project (recommended)**  
Copy both files into the `models/` folder:

```
traffic-violation-api/
  models/
    best_traffic.pt
    best_plate.pt
```

**Option B — Use from Downloads**  
If the files stay in your `Downloads` folder, the code will use them automatically (it checks `~/Downloads` if not found in `models/`).

**Option C — Custom paths**  
Set environment variables before starting the server:

```bash
set TRAFFIC_MODEL_PATH=C:\Users\PAMUDITHA JAYAKODY\Downloads\best_traffic.pt
set PLATE_MODEL_PATH=C:\Users\PAMUDITHA JAYAKODY\Downloads\best_plate.pt
uvicorn main:app --reload --host 0.0.0.0 --port 3001
```

Inference runs in `ml_inference.py`: traffic model gives the top violation class; plate model detects plate region, then EasyOCR extracts text. For video uploads, the first frame is used.

## Data storage

Reports are stored **in memory** by default. For production, replace `reports_db` with a database (e.g. PostgreSQL, Firebase Firestore) and store uploaded files in S3 or similar.
