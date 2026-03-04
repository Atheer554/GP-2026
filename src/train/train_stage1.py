from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
import timm
from torchmetrics.classification import BinaryAccuracy, BinaryAUROC

from src.utils.config import SPLITS_DIR, CHECKPOINTS_DIR
from src.datasets.stage1_dataset import Stage1Dataset

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    train_csv = SPLITS_DIR / "stage1_train.csv"
    val_csv   = SPLITS_DIR / "stage1_val.csv"

    tfm_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)),
    ])

    tfm_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)),
    ])

    train_ds = Stage1Dataset(train_csv, transform=tfm_train)
    val_ds   = Stage1Dataset(val_csv, transform=tfm_val)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)

    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=1)
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    acc = BinaryAccuracy().to(device)
    auc = BinaryAUROC().to(device)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    best_auc = 0.0
    epochs = 5

    for epoch in range(1, epochs + 1):
        # ---- train ----
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y = y.float().to(device).unsqueeze(1)

            logits = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x.size(0)

        train_loss /= len(train_ds)

        # ---- val ----
        model.eval()
        val_loss = 0.0
        acc.reset(); auc.reset()

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.float().to(device).unsqueeze(1)

                logits = model(x)
                loss = criterion(logits, y)

                probs = torch.sigmoid(logits)

                val_loss += loss.item() * x.size(0)
                acc.update(probs, y.int())
                auc.update(probs, y.int())

        val_loss /= len(val_ds)
        val_acc = acc.compute().item()
        val_auc = auc.compute().item()

        print(f"Epoch {epoch}/{epochs} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | val acc {val_acc:.4f} | val auc {val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            ckpt_path = CHECKPOINTS_DIR / "stage1_best.pt"
            torch.save({"model_state": model.state_dict()}, ckpt_path)
            print("✅ saved:", ckpt_path, "| best_auc:", best_auc)

if __name__ == "__main__":
    main()
