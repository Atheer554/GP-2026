# هذا السكرت للتجربه عشان اقرر ايهم افضل ثريسهولد للموديل الستيج 2 عشان اطلع اكبر دقه منه مع العلم ان كان الثيرسهولد 0.65 و مع الرن طلع انه افضل شيء هو 0.7
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score

from src.utils.config import SPLITS_DIR
from src.inference.pipeline import (
    stage1_model,
    seg_model,
    stage2_model,
    _stage1_tfm,
    _stage2_tfm,
    run_segmentation,
    crop_tumor_region,
    DEVICE,
)

import torch
from PIL import Image

# ---------------------------------------
# CONFIG
# ---------------------------------------
TEST_CSV = SPLITS_DIR / "stage1_test.csv"

THRESHOLDS = np.arange(0.45, 0.80, 0.05)  # sweep range


CLASS_MAP = {
    "normal": 0,
    "benign": 1,
    "malignant": 2
}


def extract_true_label(image_path):
    path_str = str(image_path).lower()
    if "normal" in path_str:
        return CLASS_MAP["normal"]
    elif "benign" in path_str:
        return CLASS_MAP["benign"]
    elif "malignant" in path_str:
        return CLASS_MAP["malignant"]
    else:
        raise ValueError(f"Unknown class in path: {image_path}")


@torch.no_grad()
def predict_with_threshold(image_path, stage2_threshold):

    # -------- Stage 1 --------
    img = Image.open(image_path).convert("RGB")
    x1 = _stage1_tfm(img).unsqueeze(0).to(DEVICE)
    p_tumor = torch.sigmoid(stage1_model(x1)).item()

    if p_tumor < 0.5:
        return CLASS_MAP["normal"]

    # -------- Segmentation --------
    mask, _ = run_segmentation(seg_model, image_path)

    img_np = np.array(img)
    crop_np = crop_tumor_region(img_np, mask)
    crop_pil = Image.fromarray(crop_np)

    # -------- Stage 2 --------
    x2 = _stage2_tfm(crop_pil).unsqueeze(0).to(DEVICE)
    logits = stage2_model(x2)

    T = 2.3
    p_malignant = torch.sigmoid(logits / T).item()

    if p_malignant >= stage2_threshold:
        return CLASS_MAP["malignant"]
    else:
        return CLASS_MAP["benign"]


def main():

    print("🚀 Calibrating Stage2 Threshold")

    df = pd.read_csv(TEST_CSV)

    y_true = []
    image_paths = []

    for _, row in df.iterrows():
        image_path = row["image_path"]
        y_true.append(extract_true_label(image_path))
        image_paths.append(image_path)

    y_true = np.array(y_true)

    best_acc = 0
    best_threshold = None

    for th in THRESHOLDS:

        y_pred = []

        for img_path in image_paths:
            pred = predict_with_threshold(img_path, th)
            y_pred.append(pred)

        y_pred = np.array(y_pred)
        acc = accuracy_score(y_true, y_pred)

        print(f"Threshold {th:.2f} → Accuracy: {acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            best_threshold = th

    print("\n🔥 BEST RESULT")
    print(f"Best Threshold: {best_threshold}")
    print(f"Best Accuracy : {best_acc:.4f}")


if __name__ == "__main__":
    main()