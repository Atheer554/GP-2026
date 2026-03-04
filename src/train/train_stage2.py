import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
import timm
from torchmetrics.classification import BinaryAccuracy, BinaryAUROC

from src.utils.config import SPLITS_DIR, CHECKPOINTS_DIR
from src.datasets.stage2_dataset import Stage2Dataset


def main():
    print("🚀 Stage 2 training started")

    # ----------------------------
    # Device
    # ----------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("🖥 Device:", device)

    # ----------------------------
    # CSV paths
    # ----------------------------
    train_csv = SPLITS_DIR / "stage2_train.csv"
    val_csv   = SPLITS_DIR / "stage2_val.csv"

    print("📄 Train CSV:", train_csv)
    print("📄 Val CSV  :", val_csv)

    # ----------------------------
    # Transforms
    # ----------------------------
    tfm_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5),
                             std=(0.5, 0.5, 0.5)),
    ])

    tfm_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5),
                             std=(0.5, 0.5, 0.5)),
    ])

    # ----------------------------
    # Datasets
    # ----------------------------
    train_ds = Stage2Dataset(train_csv, transform=tfm_train)
    val_ds   = Stage2Dataset(val_csv, transform=tfm_val)

    print("📊 train_ds size:", len(train_ds))
    print("📊 val_ds size  :", len(val_ds))

    if len(train_ds) == 0:
        print("❌ ERROR: train_ds is EMPTY")
        return

    # ----------------------------
    # DataLoaders
    # ----------------------------
    train_loader = DataLoader(train_ds, batch_size=16,
                              shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds, batch_size=16,
                              shuffle=False, num_workers=0)

    print("✅ DataLoaders ready")

    # ----------------------------
    # Model
    # ----------------------------
    model = timm.create_model(
        "efficientnet_b0",
        pretrained=True,
        num_classes=1
    ).to(device)

    print("✅ Model created")

    # ----------------------------
    # Fine-tuning from checkpoint
    # ----------------------------
    ckpt_path = CHECKPOINTS_DIR / "stage2_best.pt"

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print("🔥 Fine-tuning from existing checkpoint")
    else:
        print("⚠ No previous checkpoint found")

    # ----------------------------
    # Loss / Optimizer
    # ----------------------------
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

    print("✅ Loss & Optimizer ready")

    # ----------------------------
    # Metrics
    # ----------------------------
    acc = BinaryAccuracy().to(device)
    auc = BinaryAUROC().to(device)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    best_auc = 0.0
    epochs = 20

    # ============================
    # Training Loop
    # ============================
    for epoch in range(1, epochs + 1):

        print(f"\n🚀 Epoch {epoch}/{epochs}")

        # ---- TRAIN ----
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

        # ---- VALIDATION ----
        model.eval()
        val_loss = 0.0
        acc.reset()
        auc.reset()

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.float().to(device).unsqueeze(1)

                logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item() * x.size(0)

                probs = torch.sigmoid(logits)

                acc.update(probs, y.int())
                auc.update(probs, y.int())

        val_loss /= len(val_ds)
        val_acc = acc.compute().item()
        val_auc = auc.compute().item()

        print(
            f"📉 train loss: {train_loss:.4f} | "
            f"val loss: {val_loss:.4f} | "
            f"val acc: {val_acc:.4f} | "
            f"val auc: {val_auc:.4f}"
        )

        # ---- SAVE BEST ----
        if val_auc > best_auc:
            best_auc = val_auc

            torch.save(
                {"model_state": model.state_dict()},
                ckpt_path
            )

            print("✅ Saved BEST model | AUC:", best_auc)


if __name__ == "__main__":
    main()