import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)


class ClassificationEvaluator:

    def __init__(self, y_true, y_pred, y_probs, class_names, save_dir):
        self.y_true = np.array(y_true)
        self.y_pred = np.array(y_pred)
        self.y_probs = np.array(y_probs)
        self.class_names = class_names
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def compute_metrics(self):
        metrics = {}

        metrics["accuracy"] = accuracy_score(self.y_true, self.y_pred)
        metrics["precision"] = precision_score(
            self.y_true, self.y_pred, average="weighted")
        metrics["recall"] = recall_score(
            self.y_true, self.y_pred, average="weighted")
        metrics["f1"] = f1_score(
            self.y_true, self.y_pred, average="weighted")

        if len(self.class_names) == 2:
            metrics["auc"] = roc_auc_score(self.y_true, self.y_probs)
        else:
            metrics["auc"] = None

        self.metrics = metrics
        return metrics

    def save_confusion_matrix(self):
        cm = confusion_matrix(self.y_true, self.y_pred)

        plt.figure()
        sns.heatmap(cm, annot=True, fmt="d",
                    xticklabels=self.class_names,
                    yticklabels=self.class_names)
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig(self.save_dir / "confusion_matrix.png")
        plt.close()

    def save_roc_curve(self):
        if len(self.class_names) != 2:
            return

        fpr, tpr, _ = roc_curve(self.y_true, self.y_probs)
        plt.figure()
        plt.plot(fpr, tpr)
        plt.plot([0, 1], [0, 1])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.tight_layout()
        plt.savefig(self.save_dir / "roc_curve.png")
        plt.close()

    def save_pr_curve(self):
        if len(self.class_names) != 2:
            return

        precision, recall, _ = precision_recall_curve(
            self.y_true, self.y_probs)
        plt.figure()
        plt.plot(recall, precision)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.tight_layout()
        plt.savefig(self.save_dir / "pr_curve.png")
        plt.close()

    def save_predictions_csv(self):
        df = pd.DataFrame({
            "y_true": self.y_true,
            "y_pred": self.y_pred,
            "probability": self.y_probs
        })
        df.to_csv(self.save_dir / "predictions.csv", index=False)

    def save_metrics_txt(self):
        report = classification_report(
            self.y_true,
            self.y_pred,
            target_names=self.class_names
        )

        with open(self.save_dir / "metrics.txt", "w") as f:
            for k, v in self.metrics.items():
                f.write(f"{k}: {v}\n")
            f.write("\n")
            f.write(report)

    def run_full_evaluation(self):
        self.compute_metrics()
        self.save_confusion_matrix()
        self.save_roc_curve()
        self.save_pr_curve()
        self.save_predictions_csv()
        self.save_metrics_txt()

        print(f"✅ Results saved to {self.save_dir}")