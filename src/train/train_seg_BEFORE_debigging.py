#this is the seg code after fine-tunning on tthe SEG image split but because  it overfitted with its own split had to re train on THIS chekpoin yet to see more images and what ever with it tp fixed AND TO CALIFY THIS CODE IS NO LONGER NEEDED BUT ONLY TO CLEARAFY WHERE THE LAST CHECKPOIN WAS FROM 
import torch
import cv2
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from torchmetrics.classification import BinaryJaccardIndex

from src.utils.config import SPLITS_DIR, CHECKPOINTS_DIR
from src.datasets.seg_dataset import SegDataset


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    train_csv = SPLITS_DIR / "seg_train.csv"
    val_csv = SPLITS_DIR / "seg_val.csv"

    print("train_csv:", train_csv)
    print("val_csv  :", val_csv)

    # ----------------------------
    # Transforms
    # ----------------------------
    train_tfms = A.Compose([
    A.Resize(256, 256),

    A.HorizontalFlip(p=0.5),
    A.ShiftScaleRotate(
        shift_limit=0.05,
        scale_limit=0.1,
        rotate_limit=10,
        p=0.5
    ),

    A.RandomBrightnessContrast(p=0.3),

    A.GaussNoise(p=0.2),          # Ultrasound noisy بطبيعته
    A.ElasticTransform(p=0.2),    # يساعد boundaries

    A.Normalize(),
    ToTensorV2(),
])


    val_tfms = A.Compose([
        A.Resize(256, 256),
        A.Normalize(),
        ToTensorV2(),
    ])

    # ----------------------------
    # Datasets
    # ----------------------------
    train_ds = SegDataset(train_csv, transform=train_tfms)
    val_ds = SegDataset(val_csv, transform=val_tfms)

    print("train_ds:", len(train_ds), "val_ds:", len(val_ds))

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)

    # ----------------------------
    # Model
    # ----------------------------
    model = smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    ).to(device)

    print("model ready")
    
    # ✅ LOAD CHECKPOINT HERE
    ckpt_path = CHECKPOINTS_DIR / "seg_best.pt"

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print("🔥 Fine-tuning from previous best model")
    else:
        print("⚠ No checkpoint found — training from scratch")
    # ----------------------------
   
    # Loss
    # ----------------------------
    dice_loss = smp.losses.DiceLoss(mode="binary")
    focal_loss = smp.losses.FocalLoss(mode="binary")

    def loss_fn(logits, targets):
        return dice_loss(logits, targets) + focal_loss(logits, targets)

    # ----------------------------
    # Optimizer + Scheduler
    # ----------------------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
        
    )

    # ----------------------------
    # Metric
    # ----------------------------
    metric_iou = BinaryJaccardIndex().to(device)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    best_iou = 0.0
    epochs = 20

    # ============================
    # Training Loop
    # ============================
    for epoch in range(1, epochs + 1):

        print(f"\n🚀 Epoch {epoch}/{epochs}")

        # ---------------- TRAIN ----------------
        model.train()
        train_loss = 0.0

        for x, y in train_loader:

            x = x.to(device)
            y = y.to(device).unsqueeze(1)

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

                x = x.to(device)
                y = y.to(device).unsqueeze(1)

                logits = model(x)
                loss = loss_fn(logits, y)

                val_loss += loss.item() * x.size(0)

                probs = torch.sigmoid(logits)
                preds = (probs > 0.25).int()

                metric_iou.update(preds, y.int())

                # ✅ Debug image every 10 epochs
                if epoch % 10 == 0:
                    pred_img = preds[0, 0].cpu().numpy() * 255
                    cv2.imwrite(f"debug_pred_epoch{epoch}.png", pred_img)

        val_loss /= len(val_ds)
        val_iou = metric_iou.compute().item()

        scheduler.step(val_iou)

        print(
            f"train loss: {train_loss:.4f} | "
            f"val loss: {val_loss:.4f} | "
            f"val IoU: {val_iou:.4f}"
        )

        # ---------------- SAVE BEST ----------------
        if val_iou > best_iou:
            best_iou = val_iou
            ckpt_path = CHECKPOINTS_DIR / "seg_best.pt"

            torch.save({"model_state": model.state_dict()}, ckpt_path)

            print("✅ Saved best model:", ckpt_path)
            print("🔥 New best IoU:", best_iou)


if __name__ == "__main__":
    main()