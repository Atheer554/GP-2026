from pathlib import Path
import pandas as pd
from src.utils.config import SPLITS_DIR

stage1_csv = SPLITS_DIR / "stage1_test.csv"
seg_csv = SPLITS_DIR / "seg_test.csv"

s1 = pd.read_csv(stage1_csv)
seg = pd.read_csv(seg_csv)

s1_images = set(s1["image_path"])
seg_images = set(seg["image_path"])

print("Stage1 test size:", len(s1_images))
print("Seg test size:", len(seg_images))
print("Overlap:", len(s1_images & seg_images))