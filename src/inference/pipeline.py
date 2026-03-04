import torch
import timm
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import segmentation_models_pytorch as smp
from torchvision import transforms

from src.utils.config import CHECKPOINTS_DIR

# =========================================================
# Configuration
# =========================================================
STAGE1_THRESHOLD = 0.5
STAGE2_THRESHOLD = 0.75
SEG_THRESHOLD = 0.25   # ← consistent with training

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================================================
# Image Transforms
# =========================================================
_stage1_tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5),
                         std=(0.5, 0.5, 0.5)),
])

_stage2_tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5),
                         std=(0.5, 0.5, 0.5)),
])


# =========================================================
# Model Loading (LOAD ONCE)
# =========================================================
def load_stage1(device):
    model = timm.create_model(
        "efficientnet_b0",
        pretrained=False,
        num_classes=1
    )
    ckpt = torch.load(
        CHECKPOINTS_DIR / "stage1_best.pt",
        map_location=device
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval().to(device)
    return model


def load_segmentation(device):
    model = smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    ).to(device)

    ckpt = torch.load(
        CHECKPOINTS_DIR / "seg_best.pt",
        map_location=device
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def load_stage2(device):
    model = timm.create_model(
        "efficientnet_b0",
        pretrained=False,
        num_classes=1
    )
    ckpt = torch.load(
        CHECKPOINTS_DIR / "stage2_best.pt",
        map_location=device
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval().to(device)
    return model


# =========================================================
# Load models ONCE (Global Cache)
# =========================================================
print("🚀 Loading models...")
stage1_model = load_stage1(DEVICE)
seg_model = load_segmentation(DEVICE)
stage2_model = load_stage2(DEVICE)
print("✅ Models loaded successfully")


# =========================================================
# Segmentation
# =========================================================
@torch.no_grad()
def run_segmentation(model, image_path, size=256,
                     out_mask_path=None, out_overlay_path=None):

    # --- Read image ---
    img = cv2.imread(str(image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    orig_h, orig_w = img.shape[:2]

    # --- Preprocess ---
    img_resized = cv2.resize(img, (size, size))
    x = img_resized.astype("float32") / 255.0
    x = np.transpose(x, (2, 0, 1))  # HWC → CHW
    x = torch.from_numpy(x).unsqueeze(0).to(DEVICE)

    # --- Inference ---
    logits = model(x)
    prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

    # --- Resize back ---
    prob_up = cv2.resize(prob, (orig_w, orig_h))
    mask = (prob_up > SEG_THRESHOLD).astype(np.uint8) * 255

    # --- Save mask ---
    if out_mask_path:
        cv2.imwrite(str(out_mask_path), mask)

    # --- Save overlay ---
    if out_overlay_path:
        overlay = img.copy()
        overlay[mask > 0] = (255, 0, 0)
        blended = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)
        blended_bgr = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_overlay_path), blended_bgr)

    return mask, prob_up


# =========================================================
# Crop Tumor Region
# =========================================================
def crop_tumor_region(img_np, mask, pad_ratio=0.35):

    coords = np.column_stack(np.where(mask > 0))

    if len(coords) == 0:
        print("⚠ No tumor region found — fallback to original")
        return img_np

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    h = y_max - y_min
    w = x_max - x_min

    pad_y = int(h * pad_ratio)
    pad_x = int(w * pad_ratio)

    y_min = max(0, y_min - pad_y)
    y_max = min(img_np.shape[0], y_max + pad_y)

    x_min = max(0, x_min - pad_x)
    x_max = min(img_np.shape[1], x_max + pad_x)

    return img_np[y_min:y_max, x_min:x_max]


# =========================================================
# Full Prediction Pipeline
# =========================================================
@torch.no_grad()
def predict(image_path, save_dir="outputs"):

    image_path = Path(image_path)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------
    # Stage 1 — Tumor vs Normal
    # -----------------------------------------------------
    img = Image.open(image_path).convert("RGB")
    x1 = _stage1_tfm(img).unsqueeze(0).to(DEVICE)

    p_tumor = torch.sigmoid(stage1_model(x1)).item()

    if p_tumor < STAGE1_THRESHOLD:
        return {
            "stage1": {"pred": "normal", "prob_tumor": p_tumor},
            "exit": True,
            "message": "No tumor detected"
        }

    # -----------------------------------------------------
    # Segmentation
    # -----------------------------------------------------
    mask_path = save_dir / f"{image_path.stem}_mask.png"
    overlay_path = save_dir / f"{image_path.stem}_overlay.png"

    mask, prob_map = run_segmentation(
        seg_model,
        image_path,
        out_mask_path=mask_path,
        out_overlay_path=overlay_path
    )

    # -----------------------------------------------------
    # Crop Tumor Region
    # -----------------------------------------------------
    img_np = np.array(img)
    tumor_crop_np = crop_tumor_region(img_np, mask)

    tumor_crop_pil = Image.fromarray(tumor_crop_np)

    crop_path = save_dir / f"{image_path.stem}_crop.png"
    tumor_crop_pil.save(crop_path)

    # -----------------------------------------------------
    # Stage 2 — Benign vs Malignant
    # -----------------------------------------------------
    x2 = _stage2_tfm(tumor_crop_pil).unsqueeze(0).to(DEVICE)

    T = 1.8
    # جربي 1.5 → 2.5

    logits = stage2_model(x2)
    p_malignant = torch.sigmoid(logits / T).item()
    stage2_pred = (
        "malignant"
        if p_malignant >= STAGE2_THRESHOLD
        else "benign"
    )

    # -----------------------------------------------------
    # Final Output
    # -----------------------------------------------------
    return {
        "stage1": {"pred": "tumor", "prob_tumor": p_tumor},
        "segmentation": {
            "mask_path": str(mask_path),
            "overlay_path": str(overlay_path),
        },
        "stage2": {
            "pred": stage2_pred,
            "prob_malignant": p_malignant,
            "crop_path": str(crop_path),
        },
        "exit": False
    }


# =========================================================
# Debug Run
# =========================================================
if __name__ == "__main__":

    test_img = r"C:\Users\USER\Desktop\breast-ai-pipeline\data\source\Dataset_BUSI_with_GT\benign\benign (139).png"
    result = predict(test_img)
    print(result)