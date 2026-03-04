import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path
import pandas as pd
import torch
import cv2
import numpy as np
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from torchmetrics.classification import BinaryJaccardIndex
from src.utils.config import SPLITS_DIR, CHECKPOINTS_DIR


# =========================================================
# CONFIG
# =========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4
EPOCHS = 20
LR = 1e-4
SEG_THRESHOLD = 0.25


# =========================================================
# BUILD ALIGNED DATAFRAME
# =========================================================
def build_aligned_dataframe():

    stage1_train = pd.read_csv(SPLITS_DIR / "stage1_train.csv")
    stage1_val   = pd.read_csv(SPLITS_DIR / "stage1_val.csv")
    stage2_train = pd.read_csv(SPLITS_DIR / "stage2_train.csv")
    stage2_val   = pd.read_csv(SPLITS_DIR / "stage2_val.csv")

    df = pd.concat(
        [stage1_train, stage1_val, stage2_train, stage2_val],
        ignore_index=True
    )

    # Remove normal cases
    df = df[~df["image_path"].str.lower().str.contains("normal")]

    # Remove duplicates
    df = df.drop_duplicates(subset=["image_path"])
    df = df.reset_index(drop=True)

    print("Aligned tumor images:", len(df))
    return df


# =========================================================
# DATASET
# =========================================================
class AlignedSegDataset(Dataset):

    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]
        image_path = row["image_path"]
        mask_path = image_path.replace(".png", "_mask.png")

        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = (mask > 0).astype("float32")

        if self.transform:
            augmented = self.transform(image=img, mask=mask)
            img = augmented["image"]
            mask = augmented["mask"]

        return img, mask


# =========================================================
# TRANSFORMS
# IMPORTANT: Resize MUST be last geometry op
# =========================================================
train_tfms = A.Compose([
    A.RandomScale(scale_limit=0.2, p=0.5),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.4),
    A.CLAHE(p=0.3),
    A.GaussianBlur(p=0.2),
    A.Affine(scale=(0.9, 1.1), rotate=(-10, 10), p=0.5),

    A.Resize(256, 256),   # Ensures fixed tensor size

    A.Normalize(),
    ToTensorV2(),
])

val_tfms = A.Compose([
    A.Resize(256, 256),
    A.Normalize(),
    ToTensorV2(),
])


# =========================================================
# TRAINING LOOP
# =========================================================
def main():

    print("🚀 Fine-tuning aligned segmentation model")
    print("Device:", DEVICE)

    df = build_aligned_dataframe()

    # 90 / 10 split
    val_size = int(0.1 * len(df))
    train_df = df[:-val_size]
    val_df   = df[-val_size:]

    train_ds = AlignedSegDataset(train_df, transform=train_tfms)
    val_ds   = AlignedSegDataset(val_df, transform=val_tfms)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Load previous segmentation model for fine-tuning
    model = smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1
    ).to(DEVICE)

    ckpt_path = CHECKPOINTS_DIR / "seg_best.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        print("🔥 Loaded previous segmentation checkpoint")

    dice_loss = smp.losses.DiceLoss(mode="binary")
    bce_loss  = torch.nn.BCEWithLogitsLoss()

    def loss_fn(logits, targets):
        return 0.7 * dice_loss(logits, targets) + 0.3 * bce_loss(logits, targets)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    metric_iou = BinaryJaccardIndex().to(DEVICE)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    best_iou = 0.0

    for epoch in range(1, EPOCHS + 1):

        print(f"\nEpoch {epoch}/{EPOCHS}")

        # ---------------- TRAIN ----------------
        model.train()
        train_loss = 0.0

        for x, y in train_loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE).unsqueeze(1)

            logits = model(x)
            loss = loss_fn(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x.size(0)

        train_loss /= len(train_ds)

        # ---------------- VALIDATION ----------------
        model.eval()
        val_loss = 0.0
        metric_iou.reset()

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(DEVICE)
                y = y.to(DEVICE).unsqueeze(1)

                logits = model(x)
                loss = loss_fn(logits, y)

                val_loss += loss.item() * x.size(0)

                probs = torch.sigmoid(logits)
                preds = (probs > SEG_THRESHOLD).int()

                metric_iou.update(preds, y.int())

        val_loss /= len(val_ds)
        val_iou = metric_iou.compute().item()

        print(f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val IoU: {val_iou:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(
                {"model_state": model.state_dict()},
                CHECKPOINTS_DIR / "seg_best.pt"
            )
            print("✅ Saved new best segmentation model | IoU:", best_iou)

    print("\n🔥 Fine-tuning complete")


if __name__ == "__main__":
    main()