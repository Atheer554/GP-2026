import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
import timm

from src.utils.config import SPLITS_DIR, CHECKPOINTS_DIR
from src.datasets.stage2_dataset import Stage2Dataset


def main():

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # -----------------------------------
    # Transforms (same as training)
    # -----------------------------------
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5),
                             std=(0.5, 0.5, 0.5)),
    ])

    train_csv = SPLITS_DIR / "stage2_train.csv"
    val_csv   = SPLITS_DIR / "stage2_val.csv"

    train_ds = Stage2Dataset(train_csv, transform=tfm)
    val_ds   = Stage2Dataset(val_csv, transform=tfm)

    train_loader = DataLoader(train_ds, batch_size=16,
                              shuffle=True, num_workers=0)

    val_loader = DataLoader(val_ds, batch_size=16,
                            shuffle=False, num_workers=0)

    # -----------------------------------
    # Load Model
    # -----------------------------------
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
    model = model.to(device)

    print("🔥 Loaded previous Stage2 checkpoint")

    # -----------------------------------
    # Freeze backbone
    # -----------------------------------
    for param in model.parameters():
        param.requires_grad = False

    # Only unfreeze classifier layer
    for param in model.classifier.parameters():
        param.requires_grad = True

    print("✅ Backbone frozen. Training classifier head only.")

    # -----------------------------------
    # Loss & Optimizer
    # -----------------------------------
    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=1e-5   # very small LR
    )

    best_val_loss = float("inf")
    epochs = 6

    # -----------------------------------
    # Training Loop
    # -----------------------------------
    for epoch in range(1, epochs + 1):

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

        # -------- Validation --------
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.float().to(device).unsqueeze(1)

                logits = model(x)
                loss = criterion(logits, y)

                val_loss += loss.item() * x.size(0)

        val_loss /= len(val_ds)

        print(f"Epoch {epoch}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f}")

        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {"model_state": model.state_dict()},
                CHECKPOINTS_DIR / "stage2_best.pt"
            )
            print("✅ Updated best Stage2 model")

    print("\n🔥 Fine-tuning complete.")


if __name__ == "__main__":
    main()