import torch
import pandas as pd
import numpy as np
import cv2
from pathlib import Path
import segmentation_models_pytorch as smp
from torchmetrics.classification import BinaryJaccardIndex
from sklearn.metrics import f1_score
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.utils.config import SPLITS_DIR, CHECKPOINTS_DIR


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEG_THRESHOLD = 0.25


# SAME TRANSFORM USED IN TRAINING VALIDATION
val_tfms = A.Compose([
    A.Resize(256, 256),
    A.Normalize(),
    ToTensorV2(),
])


def load_model():
    model = smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    ).to(DEVICE)

    ckpt = torch.load(
        CHECKPOINTS_DIR / "seg_best.pt",
        map_location=DEVICE
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def main():

    print("🚀 Evaluating segmentation on stage1_test images")

    df = pd.read_csv(SPLITS_DIR / "stage1_test.csv")

    model = load_model()
    metric_iou = BinaryJaccardIndex().to(DEVICE)

    dice_scores = []
    count = 0

    for _, row in df.iterrows():

        image_path = Path(row["image_path"])

        # Skip normal cases
        if "normal" in str(image_path).lower():
            continue

        mask_path = Path(str(image_path).replace(".png", "_mask.png"))
        if not mask_path.exists():
            continue

        # -------- IMAGE --------
        img = cv2.imread(str(image_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        augmented = val_tfms(image=img, mask=None)
        x = augmented["image"].unsqueeze(0).to(DEVICE)

        # -------- GROUND TRUTH --------
        gt_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        gt_mask = (gt_mask > 0).astype("float32")

        gt_aug = val_tfms(image=img, mask=gt_mask)
        gt_mask = gt_aug["mask"].unsqueeze(0).unsqueeze(0).to(DEVICE)

        # -------- INFERENCE --------
        with torch.no_grad():
            logits = model(x)
            probs = torch.sigmoid(logits)
            preds = (probs > SEG_THRESHOLD).int()

        metric_iou.update(preds, gt_mask.int())

        preds_flat = preds.view(-1).cpu().numpy()
        gt_flat = gt_mask.view(-1).cpu().numpy()

        dice = f1_score(gt_flat, preds_flat)
        dice_scores.append(dice)

        count += 1

    iou = metric_iou.compute().item()
    dice = np.mean(dice_scores)

    print(f"\nImages evaluated: {count}")
    print(f"IoU on stage1_test: {iou:.4f}")
    print(f"Dice on stage1_test: {dice:.4f}")


if __name__ == "__main__":
    main()