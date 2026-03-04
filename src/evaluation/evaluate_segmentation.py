import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
from torchmetrics.classification import BinaryJaccardIndex
from sklearn.metrics import f1_score

from src.utils.config import SPLITS_DIR, CHECKPOINTS_DIR
from src.datasets.seg_dataset import SegDataset


def main():

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # =====================================
    # Paths
    # =====================================
    test_csv = SPLITS_DIR / "seg_test.csv"
    ckpt_path = CHECKPOINTS_DIR / "seg_best.pt"

    SAVE_DIR = Path("results/segmentation")
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    SAMPLE_DIR = SAVE_DIR / "samples"
    SAMPLE_DIR.mkdir(exist_ok=True)

    # =====================================
    # Transform (must match validation)
    # =====================================
    test_tfms = A.Compose([
        A.Resize(256, 256),
        A.Normalize(),
        ToTensorV2(),
    ])

    # =====================================
    # Dataset
    # =====================================
    test_ds = SegDataset(test_csv, transform=test_tfms)

    test_loader = DataLoader(
        test_ds,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )

    print("Test size:", len(test_ds))

    # =====================================
    # Model
    # =====================================
    model = smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    ).to(device)

    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    # =====================================
    # Metrics
    # =====================================
    metric_iou = BinaryJaccardIndex().to(device)

    all_dice = []
    pixel_correct = 0
    pixel_total = 0

    per_image_metrics = []

    sample_saved = 0

    with torch.no_grad():

        for x, y in test_loader:

            x = x.to(device)
            y = y.to(device).unsqueeze(1)

            logits = model(x)
            probs = torch.sigmoid(logits)

            preds = (probs > 0.25).int()

            # IoU
            metric_iou.update(preds, y.int())

            # Dice
            preds_flat = preds.view(-1).cpu().numpy()
            y_flat = y.view(-1).cpu().numpy()

            dice = f1_score(y_flat, preds_flat)
            all_dice.append(dice)

            # Pixel accuracy
            pixel_correct += (preds == y.int()).sum().item()
            pixel_total += torch.numel(preds)

            # =====================================
            # Save sample predictions
            # =====================================
            for i in range(x.size(0)):

                if sample_saved < 6:

                    pred_mask = preds[i, 0].cpu().numpy()
                    gt_mask = y[i, 0].cpu().numpy()
                    img = x[i].cpu().numpy().transpose(1, 2, 0)

                    fig, axs = plt.subplots(1, 3, figsize=(10, 3))

                    axs[0].imshow(img)
                    axs[0].set_title("Image")

                    axs[1].imshow(gt_mask, cmap="gray")
                    axs[1].set_title("Ground Truth")

                    axs[2].imshow(pred_mask, cmap="gray")
                    axs[2].set_title("Prediction")

                    for ax in axs:
                        ax.axis("off")

                    plt.tight_layout()
                    plt.savefig(SAMPLE_DIR / f"sample_{sample_saved}.png")
                    plt.close()

                    sample_saved += 1

            # =====================================
            # Per-image metrics
            # =====================================
            for i in range(preds.shape[0]):

                p = preds[i].view(-1).cpu().numpy()
                g = y[i].view(-1).cpu().numpy()

                dice_i = f1_score(g, p)

                intersection = np.logical_and(p, g).sum()
                union = np.logical_or(p, g).sum()

                iou_i = intersection / union if union > 0 else 1

                per_image_metrics.append({
                    "IoU": iou_i,
                    "Dice": dice_i
                })

    # =====================================
    # Final metrics
    # =====================================
    test_iou = metric_iou.compute().item()
    test_dice = np.mean(all_dice)
    pixel_acc = pixel_correct / pixel_total

    print("\n===== SEGMENTATION TEST RESULTS =====")
    print(f"IoU        : {test_iou:.4f}")
    print(f"Dice Score : {test_dice:.4f}")
    print(f"Pixel Acc  : {pixel_acc:.4f}")

    # =====================================
    # Save CSV metrics
    # =====================================
    df = pd.DataFrame(per_image_metrics)
    df.to_csv(SAVE_DIR / "metrics_per_image.csv", index=False)

    # =====================================
    # Save summary file
    # =====================================
    metrics_file = SAVE_DIR / "segmentation_metrics.txt"

    with open(metrics_file, "w") as f:
        f.write("===== SEGMENTATION TEST RESULTS =====\n\n")
        f.write(f"Test Size  : {len(test_ds)}\n")
        f.write(f"IoU        : {test_iou:.4f}\n")
        f.write(f"Dice Score : {test_dice:.4f}\n")
        f.write(f"Pixel Acc  : {pixel_acc:.4f}\n")

    # =====================================
    # Create graphs for report
    # =====================================
    plt.figure()
    plt.hist(df["Dice"], bins=20)
    plt.title("Dice Score Distribution")
    plt.xlabel("Dice")
    plt.ylabel("Count")
    plt.savefig(SAVE_DIR / "dice_distribution.png")
    plt.close()

    plt.figure()
    plt.hist(df["IoU"], bins=20)
    plt.title("IoU Distribution")
    plt.xlabel("IoU")
    plt.ylabel("Count")
    plt.savefig(SAVE_DIR / "iou_distribution.png")
    plt.close()

    plt.figure()
    plt.scatter(df["IoU"], df["Dice"])
    plt.xlabel("IoU")
    plt.ylabel("Dice")
    plt.title("IoU vs Dice")
    plt.savefig(SAVE_DIR / "iou_vs_dice.png")
    plt.close()

    print("\nSaved:")
    print(" - segmentation_metrics.txt")
    print(" - metrics_per_image.csv")
    print(" - sample predictions")
    print(" - dice_distribution.png")
    print(" - iou_distribution.png")
    print(" - iou_vs_dice.png")

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()