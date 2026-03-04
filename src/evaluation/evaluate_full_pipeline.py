from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import classification_report
from src.evaluation.evaluator import ClassificationEvaluator
from src.utils.config import SPLITS_DIR
from src.inference.pipeline import predict


# =========================================================
# CONFIG
# =========================================================
TEST_CSV = SPLITS_DIR / "stage1_test.csv"


CLASS_MAP = {
    "normal": 0,
    "benign": 1,
    "malignant": 2
}


# =========================================================
# Label Extraction
# =========================================================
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


def extract_pred_label(pred_output):
    if pred_output["exit"]:
        return CLASS_MAP["normal"]
    else:
        return CLASS_MAP[pred_output["stage2"]["pred"]]


# =========================================================
# MAIN
# =========================================================
def main():

    print("🚀 Evaluating Full Pipeline")

    df = pd.read_csv(TEST_CSV)

    y_true = []
    y_pred = []

    for _, row in df.iterrows():

        image_path = row["image_path"]

        true_label = extract_true_label(image_path)
        pred_output = predict(image_path)
        pred_label = extract_pred_label(pred_output)

        y_true.append(true_label)
        y_pred.append(pred_label)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # For multi-class we don't use probabilities here
    y_probs = None

    evaluator = ClassificationEvaluator(
        y_true=y_true,
        y_pred=y_pred,
        y_probs=np.zeros_like(y_true),  # dummy for compatibility
        class_names=["normal", "benign", "malignant"],
        save_dir="results/pipeline"
    )

    evaluator.run_full_evaluation()

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=["normal", "benign", "malignant"]
    ))


if __name__ == "__main__":
    main()