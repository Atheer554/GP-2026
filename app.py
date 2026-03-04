from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from pathlib import Path
import shutil
import base64
import cv2
import numpy as np
from datetime import datetime

# ✅ استيراد pipeline بدون تعديل
from src.inference.pipeline import predict

app = FastAPI(title="Breast AI Pipeline API")

# مجلد مؤقت للصور المرفوعة
UPLOAD_DIR = Path("temp_uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


# ----------------------------
# Helper: Encode image → Base64
# ----------------------------
def encode_image_to_base64(img_path):
    img = cv2.imread(str(img_path))
    _, buffer = cv2.imencode(".png", img)
    return base64.b64encode(buffer).decode("utf-8")


# ----------------------------
# API Endpoint
# ----------------------------
@app.post("/predict")
async def run_prediction(file: UploadFile = File(...)):

    try:
        # ----------------------------
        # Save uploaded image temporarily
        # ----------------------------
        temp_path = UPLOAD_DIR / file.filename

        with temp_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # ----------------------------
        # Run pipeline
        # ----------------------------
        result = predict(temp_path)

        timestamp = datetime.utcnow().isoformat()

        response = {
            "timestamp": timestamp,
            "stage1": result.get("stage1"),
            "stage2": result.get("stage2"),
            "exit": result.get("exit", False),
        }

        # ----------------------------
        # Encode segmentation images if exist
        # ----------------------------
        if not result.get("exit", False) and "segmentation" in result:

            seg = result["segmentation"]

            if "mask_path" in seg:
                response["mask_base64"] = encode_image_to_base64(seg["mask_path"])

            if "overlay_path" in seg:
                response["overlay_base64"] = encode_image_to_base64(seg["overlay_path"])

        # ----------------------------
        # Encode crop image if exist
        # ----------------------------
        if not result.get("exit", False) and "stage2" in result:

            if "crop_path" in result["stage2"]:
                response["crop_base64"] = encode_image_to_base64(
                    result["stage2"]["crop_path"]
                )

        return JSONResponse(content=response)

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )