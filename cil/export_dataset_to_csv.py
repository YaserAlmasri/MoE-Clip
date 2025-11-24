# tools/export_ppe_to_csv.py
from pathlib import Path
import pandas as pd
from datasets import load_from_disk  # This now imports Hugging Face 'datasets', not the repo's module.

# 1) Path to your HF dataset on local machine (Arrow format saved via save_to_disk)
DATASET_DIR = r"C:\Users\COE-MSI-X\Downloads\ppe_triage_balanced_dataset_fix-20251124T080729Z-1-001\ppe_triage_balanced_dataset_fix"  # <-- change this
OUT_DIR = Path(r"C:\Users\COE-MSI-X\Desktop\MoE-Adapters4CL-MoE-Adapters\cil\continual_clip\data\ppe")  # will create data/ppe/train.csv and data/ppe/test.csv

OUT_DIR.mkdir(parents=True, exist_ok=True)

def extract_reason_row(row):
    """Concatenate any available violation 'reason' fields into one string."""
    reasons = []
    for key in ["rule_1_violation", "rule_2_violation", "rule_3_violation", "rule_4_violation"]:
        v = row.get(key)
        if isinstance(v, dict) and v.get("reason"):
            reasons.append(v["reason"])
    return "; ".join(reasons) if reasons else ""

def main():
    ds = load_from_disk(DATASET_DIR)

    for split in ["train", "test"]:
        if split not in ds:
            print(f"Split '{split}' not found; skipping.")
            continue

        df = ds[split].to_pandas()

        # Extract image file path from PIL Image objects
        # Most PIL Images created by HF keep the original filename in .filename
        def img_path(obj):
            try:
                return getattr(obj, "filename", "")
            except Exception:
                return ""

        df["image_path"] = [img_path(img) for img in df["image"]]
        # If some entries are blank (no filename), you may need to reconstruct from your own storage scheme.

        # Pull caption if it exists
        if "image_caption" not in df.columns:
            df["image_caption"] = ""

        # Build 'reason' column from rule_violation dicts
        df["reason"] = df.apply(extract_reason_row, axis=1)

        # Keep only the columns we want (path,label,caption,reason)
        df_out = df[["image_path", "label", "image_caption", "reason"]]

        # Save without header, as our dataset loader expects headerless CSVs
        out_csv = OUT_DIR / f"{split}.csv"
        df_out.to_csv(out_csv, index=False, header=False, encoding="utf-8")
        print(f"Saved: {out_csv}  ({len(df_out)} rows)")

if __name__ == "__main__":
    main()
