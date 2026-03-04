from pathlib import Path
import random
import pandas as pd

from src.utils.config import SOURCE_DIR, SPLITS_DIR, MASK_KEYWORD, IMAGE_EXTENSIONS

random.seed(42)

def is_img(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and (MASK_KEYWORD not in p.stem)

def is_mask(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and (MASK_KEYWORD in p.stem)

def split_df(df: pd.DataFrame, prefix: str, train=0.7, val=0.15):
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    n = len(df)
    n_train = int(train * n)
    n_val = int(val * n)

    train_df = df.iloc[:n_train]
    val_df = df.iloc[n_train:n_train + n_val]
    test_df = df.iloc[n_train + n_val:]

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    train_path = SPLITS_DIR / f"{prefix}_train.csv"
    val_path   = SPLITS_DIR / f"{prefix}_val.csv"
    test_path  = SPLITS_DIR / f"{prefix}_test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"[{prefix}] train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    print(f"  saved: {train_path.name}, {val_path.name}, {test_path.name}")

def build_stage1():
    rows = []

    # normal -> 0
    normal_dir = SOURCE_DIR / "normal"
    for p in normal_dir.iterdir():
        if is_img(p):
            rows.append({"image_path": str(p), "label": 0})

    # benign + malignant images (NOT masks) -> tumor -> 1
    for cls in ["benign", "malignant"]:
        cls_dir = SOURCE_DIR / cls
        for p in cls_dir.iterdir():
            if is_img(p):
                rows.append({"image_path": str(p), "label": 1})

    df = pd.DataFrame(rows)
    split_df(df, "stage1")

def build_seg():
    rows = []

    for cls in ["benign", "malignant"]:
        cls_dir = SOURCE_DIR / cls
        for mask in cls_dir.iterdir():
            if not is_mask(mask):
                continue

            # mask like: xxx_mask.png -> image like: xxx.png
            img_name = mask.name.replace(MASK_KEYWORD, "")
            img_path = cls_dir / img_name

            if img_path.exists() and is_img(img_path):
                rows.append({"image_path": str(img_path), "mask_path": str(mask)})
            else:
                # keep silent, or print if you want to debug mismatches
                pass

    df = pd.DataFrame(rows)
    split_df(df, "seg")

def build_stage2():
    rows = []

    # benign -> 0, malignant -> 1 (images only)
    for cls, label in [("benign", 0), ("malignant", 1)]:
        cls_dir = SOURCE_DIR / cls
        for p in cls_dir.iterdir():
            if is_img(p):
                rows.append({"image_path": str(p), "label": label})

    df = pd.DataFrame(rows)
    split_df(df, "stage2")

if __name__ == "__main__":
    print("SOURCE_DIR =", SOURCE_DIR)
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"Dataset folder not found: {SOURCE_DIR}")

    build_stage1()
    build_seg()
    build_stage2()

    print("✅ Done. CSVs are in:", SPLITS_DIR)
