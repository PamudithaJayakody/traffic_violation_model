"""
Traffic Violation API — backend for SafeLink traffic violation module.
Run: uvicorn main:app --reload --host 0.0.0.0 --port 3001

Set mobile app .env: API_BASE_URL=http://10.0.2.2:3001 (Android emulator)
  or API_BASE_URL=http://YOUR_IP:3001 for device.
"""

import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Traffic Violation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory store (replace with DB in production)
STORAGE_DIR = Path(__file__).resolve().parent / "uploads"
STORAGE_DIR.mkdir(exist_ok=True)

reports_db: list[dict] = []

# ML: uses best_traffic.pt and best_plate.pt (see ml_inference.py)
try:
    from ml_inference import run_violation_and_plate_analysis
except ImportError:
    def run_violation_and_plate_analysis(file_path: str) -> dict:
        return {}


# ---------- Request/Response models ----------
class CreatePayload(BaseModel):
    location: str
    vehicleType: str = "Car"
    violationCategory: str
    latitude: float | None = None
    longitude: float | None = None
    description: str | None = None
    licensePlate: str | None = None


def report_to_response(r: dict) -> dict:
    return {
        "id": r["id"],
        "userId": r.get("userId", ""),
        "title": r.get("title") or r.get("violationCategory", ""),
        "status": r["status"],
        "location": r["location"],
        "latitude": r.get("latitude"),
        "longitude": r.get("longitude"),
        "vehicleType": r["vehicleType"],
        "violationCategory": r["violationCategory"],
        "evidenceUrl": r.get("evidenceUrl"),
        "licensePlate": r.get("licensePlate"),
        "description": r.get("description"),
        "createdAt": r["createdAt"],
        "updatedAt": r.get("updatedAt"),
    }


@app.post("/api/traffic-violations")
async def create_violation(request: Request):
    """Create a violation report. Accepts JSON (no file) or multipart/form-data (with optional evidence)."""
    report_id = f"RPT-{datetime.utcnow().strftime('%Y')}-{uuid.uuid4().hex[:6].upper()}"
    now = datetime.utcnow().isoformat() + "Z"

    content_type = request.headers.get("content-type", "")
    evidence_url = None
    ml_license_plate = None
    ml_category = None
    location = ""
    vehicle_type = "Car"
    violation_category = ""
    lat = None
    lon = None
    description = None

    if "multipart/form-data" in content_type:
        form = await request.form()
        location = form.get("location", "")
        vehicle_type = form.get("vehicleType", "Car") or "Car"
        violation_category = form.get("violationCategory", "")
        lat = form.get("latitude")
        lon = form.get("longitude")
        description = form.get("description")
        ml_license_plate = form.get("licensePlate")

        if not location or not violation_category:
            raise HTTPException(status_code=400, detail="location and violationCategory required")

        ml_category = violation_category
        evidence = form.get("evidence")
        if evidence and hasattr(evidence, "filename") and evidence.filename:
            ext = Path(evidence.filename).suffix or ".jpg"
            safe_name = f"{report_id}{ext}"
            file_path = STORAGE_DIR / safe_name
            with file_path.open("wb") as f:
                shutil.copyfileobj(evidence.file, f)
            evidence_url = f"/uploads/{safe_name}"
            try:
                result = run_violation_and_plate_analysis(str(file_path))
                if result.get("license_plate"):
                    ml_license_plate = result["license_plate"]
                if result.get("violation_category"):
                    ml_category = result["violation_category"]
            except Exception as e:
                print("ML analysis skipped or failed:", e)
    else:
        body = await request.json()
        location = body.get("location", "")
        vehicle_type = body.get("vehicleType", "Car") or "Car"
        violation_category = body.get("violationCategory", "")
        lat = body.get("latitude")
        lon = body.get("longitude")
        description = body.get("description")
        ml_license_plate = body.get("licensePlate")
        ml_category = violation_category

        if not location or not violation_category:
            raise HTTPException(status_code=400, detail="location and violationCategory required")

    report = {
        "id": report_id,
        "userId": "",
        "title": ml_category,
        "status": "Pending",
        "location": location,
        "latitude": float(lat) if lat is not None else None,
        "longitude": float(lon) if lon is not None else None,
        "vehicleType": vehicle_type,
        "violationCategory": ml_category,
        "evidenceUrl": evidence_url,
        "licensePlate": ml_license_plate,
        "description": description,
        "createdAt": now,
        "updatedAt": now,
    }
    reports_db.append(report)

    return {"success": True, "data": report_to_response(report)}


@app.get("/api/traffic-violations")
async def list_violations():
    """List all reports (filter by userId when auth is added)."""
    return {
        "success": True,
        "data": [report_to_response(r) for r in reports_db],
    }


@app.get("/api/traffic-violations/stats")
async def get_stats():
    """Aggregate counts for contribution stats."""
    total = len(reports_db)
    under_review = sum(1 for r in reports_db if r["status"] == "Under Review")
    resolved = sum(
        1
        for r in reports_db
        if r["status"] in ("Action Taken", "Resolved")
    )
    pending = sum(1 for r in reports_db if r["status"] == "Pending")
    return {
        "success": True,
        "data": {
            "total": total,
            "underReview": under_review,
            "resolved": resolved,
            "pending": pending,
        },
    }


@app.get("/api/traffic-violations/{report_id}")
async def get_violation(report_id: str):
    """Get a single report by id."""
    for r in reports_db:
        if r["id"] == report_id:
            return report_to_response(r)
    raise HTTPException(status_code=404, detail="Report not found")


# Serve uploaded files (optional; in production use S3 or CDN)
@app.get("/uploads/{filename}")
async def get_upload(filename: str):
    path = STORAGE_DIR / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    from fastapi.responses import FileResponse
    return FileResponse(path)
