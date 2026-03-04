from pathlib import Path
import pandas as pd
import numpy as np
import torch
import timm
from PIL import Image
from torchvision import transforms

from src.utils.config import CHECKPOINTS_DIR, SPLITS_DIR
from src.evaluation.evaluator import ClassificationEvaluator


# =========================================================
# CONFIG
# =========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEST_CSV = SPLITS_DIR / "stage2_test.csv"
THRESHOLD = 0.5  # يمكنك تعديله لاحقاً


# =========================================================
# Transform (must match training)
# =========================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5),
                         std=(0.5, 0.5, 0.5)),
])


# =========================================================
# Load Model
# =========================================================
def load_model():
    model = timm.create_model(
        "efficientnet_b0",
        pretrained=False,
        num_classes=1
    )

    ckpt = torch.load(
        CHECKPOINTS_DIR / "stage2_best.pt",
        map_location=DEVICE
    )

    model.load_state_dict(ckpt["model_state"])
    model.to(DEVICE)
    model.eval()

    return model


# =========================================================
# Main
# =========================================================
def main():

    print("🚀 Evaluating Stage2 (Benign vs Malignant)")

    df = pd.read_csv(TEST_CSV)
    model = load_model()

    y_true = []
    y_pred = []
    y_probs = []

    for _, row in df.iterrows():

        image_path = row["image_path"]

        # label extraction
        if "malignant" in image_path.lower():
            label = 1
        else:
            label = 0  # benign

        img = Image.open(image_path).convert("RGB")
        x = transform(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = model(x)
            prob = torch.sigmoid(logits).item()

        pred = 1 if prob >= THRESHOLD else 0

        y_true.append(label)
        y_pred.append(pred)
        y_probs.append(prob)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_probs = np.array(y_probs)

    # =====================================================
    # Unified Evaluation
    # =====================================================
    evaluator = ClassificationEvaluator(
        y_true=y_true,
        y_pred=y_pred,
        y_probs=y_probs,
        class_names=["benign", "malignant"],
        save_dir="results/stage2"
    )

    evaluator.run_full_evaluation()


if __name__ == "__main__":
    main()