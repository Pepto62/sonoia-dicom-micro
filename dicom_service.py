# dicom_service.py
# Microservicio en nube (Render): ZIP(DICOM) -> ZIP(PNG)
# Endpoint: POST /convert  JSON: { "file_url": "...", "format":"png", "max_images":24, "resize_max":1400 }

import io
import os
import zipfile
from datetime import datetime
from typing import List

import httpx
import numpy as np
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut
from PIL import Image
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl

app = FastAPI(title="SonoIA DICOM Micro", version="1.0")

UPLOAD_ENDPOINT = os.getenv("SONOIA_UPLOAD_ENDPOINT", "https://sonoia.io/uploads_dicom/dicom_upload.php")

class ConvertReq(BaseModel):
    file_url: HttpUrl
    format: str = "png"
    max_images: int = 24
    resize_max: int = 1400

def safe_name(s: str) -> str:
    s = "".join(c if c.isalnum() or c in ("", "-", ".") else "" for c in (s or ""))
    s = s.strip("_")
    return (s[:80] if s else "img")

def dicom_to_png_bytes(ds, resize_max: int) -> bytes:
    arr = ds.pixel_array
    try:
        arr = apply_voi_lut(arr, ds)
    except Exception:
        pass

    arr = arr.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    arr = arr * slope + intercept

    phot = str(getattr(ds, "PhotometricInterpretation", "")).upper()
    if phot == "MONOCHROME1":
        arr = np.max(arr) - arr

    finite = np.isfinite(arr)
    vals = arr[finite]
    if vals.size < 5:
        arr = np.zeros_like(arr, dtype=np.float32)
        vals = arr.flatten()

    p1, p99 = np.percentile(vals, [1, 99]) if vals.size > 10 else (float(np.min(vals)), float(np.max(vals)))
    if p99 <= p1:
        p1, p99 = float(np.min(vals)), float(np.max(vals)) if vals.size else (0.0, 1.0)
    if p99 <= p1:
        p1, p99 = 0.0, 1.0

    arr = np.clip(arr, p1, p99)
    arr = (arr - p1) / (p99 - p1 + 1e-6)
    arr8 = (arr * 255.0).astype(np.uint8)

    img = Image.fromarray(arr8, mode="L")

    w, h = img.size
    mx = max(w, h)
    if resize_max and mx > resize_max:
        scale = resize_max / mx
        img = img.resize((int(w * scale), int(h * scale)))

    out = io.BytesIO()
    img.save(out, format="PNG", optimize=True)
    return out.getvalue()

@app.get("/health")
def health():
    return {"ok": True, "ts": datetime.utcnow().isoformat() + "Z"}

@app.post("/convert")
async def convert(req: ConvertReq):
    if req.format.lower() != "png":
        raise HTTPException(400, "Solo soporta format=png por ahora")

    # 1) descargar ZIP DICOM
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.get(str(req.file_url))
        if r.status_code < 200 or r.status_code >= 300:
            raise HTTPException(502, f"No pude descargar file_url (HTTP {r.status_code})")
        zip_bytes = r.content

    # 2) convertir primeros N a PNG y generar ZIP
    zin = zipfile.ZipFile(io.BytesIO(zip_bytes), "r")
    names = [n for n in zin.namelist() if not n.endswith("/")]
    if not names:
        raise HTTPException(400, "ZIP vacío")

    out_zip = io.BytesIO()
    png_names: List[str] = []
    ok_count = 0
    fail = 0

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for n in names:
            if ok_count >= max(1, int(req.max_images)):
                break
            try:
                data = zin.read(n)
                ds = pydicom.dcmread(io.BytesIO(data), force=True)
                _ = ds.pixel_array
                pngb = dicom_to_png_bytes(ds, int(req.resize_max))
                base = os.path.splitext(os.path.basename(n))[0]
                out_name = safe_name(base) + ".png"
                zout.writestr(out_name, pngb)
                png_names.append(out_name)
                ok_count += 1
            except Exception:
                fail += 1
                continue

    zin.close()

    if ok_count == 0:
        raise HTTPException(400, f"No pude convertir ningún DICOM (fallaron {fail} archivos)")

    out_zip.seek(0)

    # 3) subir ZIP de PNG a tu Hostinger (reusa dicom_upload.php)
    files = {"file": ("pngs.zip", out_zip.read(), "application/zip")}
    async with httpx.AsyncClient(timeout=120) as client:
        rr = await client.post(UPLOAD_ENDPOINT, files=files)
        if rr.status_code < 200 or rr.status_code >= 300:
            raise HTTPException(502, f"No pude subir ZIP convertido a Hostinger (HTTP {rr.status_code})")
        try:
            up = rr.json()
        except Exception:
            raise HTTPException(502, "Respuesta inválida de dicom_upload.php (no JSON)")

    if not up.get("ok") or not up.get("file_url"):
        raise HTTPException(502, "dicom_upload.php no devolvió ok/file_url")

    return {
        "ok": True,
        "png_zip_url": up["file_url"],
        "png_count": ok_count,
        "png_names": png_names
    }