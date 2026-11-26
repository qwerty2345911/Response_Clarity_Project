
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "01_Data"
PROCESSED_DIR = DATA_DIR / "processed"
SPLIT_DIR = DATA_DIR / "data_splits"

TRAIN_INPUT = PROCESSED_DIR / "train_cleaned.csv"
TEST_INPUT = PROCESSED_DIR / "test_cleaned.csv"

RANDOM_SEED = 42

TRAIN_SIZE = 2700
VAL_SIZE = 748
TEST_SIZE = 308

LABEL_COLUMN = "evasion_label"


def validate_index(df, name):
    if "index" not in df.columns:
        raise ValueError(f"{name} data missing index column.")

    if df["index"].isna().any():
        raise ValueError(f"{name} data has missing index values.")

    if not df["index"].is_unique:
        raise ValueError(f"{name} data has duplicate index values.")

    if df["index"].astype(str).str.strip().eq("").any():
        raise ValueError(f"{name} data has empty index values.")


def validate_sample_ids(train_df, val_df, test_df):
    all_sample_ids = pd.concat(
        [
            train_df["sample_id"],
            val_df["sample_id"],
            test_df["sample_id"]
        ],
        ignore_index=True
    )

    if all_sample_ids.isna().any():
        raise ValueError("Missing sample_id found.")

    if not all_sample_ids.is_unique:
        raise ValueError("Duplicate sample_id found across splits.")

    if len(all_sample_ids) != 3756:
        raise ValueError(
            f"Expected 3756 unique sample IDs, "
            f"but found {len(all_sample_ids)}."
        )

    return all_sample_ids


def main():
    if not TRAIN_INPUT.exists():
        raise FileNotFoundError(
            f"Training file not found: {TRAIN_INPUT}"
        )

    if not TEST_INPUT.exists():
        raise FileNotFoundError(
            f"Test file not found: {TEST_INPUT}"
        )

    train_all = pd.read_csv(TRAIN_INPUT)
    test_original = pd.read_csv(TEST_INPUT)

    if LABEL_COLUMN not in train_all.columns:
        raise ValueError(
            f"Training data missing column: {LABEL_COLUMN}"
        )

    if train_all[LABEL_COLUMN].isna().any():
        raise ValueError("Missing evasion labels found in training data.")

    if "clarity_label" not in test_original.columns:
        raise ValueError("Test data missing clarity_label.")

    required_majority_columns = [
        "evasion_label_majority",
        "majority_vote_count"
    ]

    missing_majority_columns = [
        col for col in required_majority_columns
        if col not in test_original.columns
    ]

    if missing_majority_columns:
        raise ValueError(
            f"Test data missing majority-vote columns: "
            f"{missing_majority_columns}"
        )

    validate_index(train_all, "train")
    validate_index(test_original, "test")

    train_all["sample_id"] = (
        "train_" + train_all["index"].astype(str)
    )

    test_original["sample_id"] = (
        "test_" + test_original["index"].astype(str)
    )

    if len(train_all) != TRAIN_SIZE + VAL_SIZE:
        raise ValueError(
            f"Expected {TRAIN_SIZE + VAL_SIZE} training samples, "
            f"but found {len(train_all)}."
        )

    if len(test_original) != TEST_SIZE:
        raise ValueError(
            f"Expected {TEST_SIZE} test samples, "
            f"but found {len(test_original)}."
        )

    train_df, val_df = train_test_split(
        train_all,
        train_size=TRAIN_SIZE,
        test_size=VAL_SIZE,
        stratify=train_all[LABEL_COLUMN],
        random_state=RANDOM_SEED
    )

    train_df = train_df.sort_index().reset_index(drop=True)
    val_df = val_df.sort_index().reset_index(drop=True)
    test_df = test_original.reset_index(drop=True)

    if len(train_df) != TRAIN_SIZE:
        raise ValueError("Incorrect training set size.")

    if len(val_df) != VAL_SIZE:
        raise ValueError("Incorrect validation set size.")

    if len(test_df) != TEST_SIZE:
        raise ValueError("Incorrect test set size.")

    train_indices = set(train_df["index"])
    val_indices = set(val_df["index"])
    original_train_indices = set(train_all["index"])

    if not train_indices.isdisjoint(val_indices):
        raise ValueError("Index overlap found between train and validation.")

    if train_indices.union(val_indices) != original_train_indices:
        raise ValueError(
            "Some original training samples are missing from the split."
        )

    if set(test_df["index"]) != set(test_original["index"]):
        raise ValueError("Some original test samples are missing.")

    all_sample_ids = validate_sample_ids(
        train_df,
        val_df,
        test_df
    )

    expected_labels = set(train_all[LABEL_COLUMN].unique())

    if set(train_df[LABEL_COLUMN].unique()) != expected_labels:
        raise ValueError("Training split has inconsistent label classes.")

    if set(val_df[LABEL_COLUMN].unique()) != expected_labels:
        raise ValueError("Validation split has inconsistent label classes.")

    if len(expected_labels) != 9:
        raise ValueError(
            f"Expected 9 evasion classes, found {len(expected_labels)}."
        )

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    train_path = SPLIT_DIR / "train.csv"
    val_path = SPLIT_DIR / "validation.csv"
    test_path = SPLIT_DIR / "test.csv"

    train_df.to_csv(
        train_path,
        index=False,
        encoding="utf-8-sig"
    )

    val_df.to_csv(
        val_path,
        index=False,
        encoding="utf-8-sig"
    )

    test_df.to_csv(
        test_path,
        index=False,
        encoding="utf-8-sig"
    )

    train_counts = train_df[LABEL_COLUMN].value_counts()
    val_counts = val_df[LABEL_COLUMN].value_counts()

    statistics = pd.DataFrame({
        "Train_Count": train_counts,
        "Validation_Count": val_counts
    }).fillna(0).astype(int)

    statistics["Train_Percentage"] = (
        statistics["Train_Count"] / len(train_df) * 100
    ).round(2)

    statistics["Validation_Percentage"] = (
        statistics["Validation_Count"] / len(val_df) * 100
    ).round(2)

    statistics["Total"] = (
        statistics["Train_Count"] +
        statistics["Validation_Count"]
    )

    statistics = statistics.sort_index()

    statistics_path = SPLIT_DIR / "split_statistics.csv"

    statistics.to_csv(
        statistics_path,
        encoding="utf-8-sig"
    )

    summary = {
        "project": "Response Clarity Classification",
        "random_seed": RANDOM_SEED,
        "splitting_strategy": "Stratified sampling",
        "label_column": LABEL_COLUMN,
        "dataset_sizes": {
            "original_train": len(train_all),
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
            "total": len(all_sample_ids)
        },
        "number_of_evasion_classes": len(expected_labels),
        "train_evasion_distribution": {
            str(k): int(v)
            for k, v in train_df[LABEL_COLUMN].value_counts().items()
        },
        "validation_evasion_distribution": {
            str(k): int(v)
            for k, v in val_df[LABEL_COLUMN].value_counts().items()
        },
        "test_clarity_distribution": {
            str(k): int(v)
            for k, v in test_df["clarity_label"].value_counts().items()
        },
        "sample_id": {
            "column": "sample_id",
            "train_validation_prefix": "train_",
            "test_prefix": "test_",
            "total_unique_ids": int(all_sample_ids.nunique())
        }
    }

    summary_path = SPLIT_DIR / "split_summary.json"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    protocol = f"""# Data Splitting Protocol

## Dataset

Source: QEvasion Hugging Face dataset.

The processed original training set contains {len(train_all)} samples.
The processed original test set contains {len(test_df)} samples.

## Splitting strategy

The original training split ({len(train_all)} samples) was divided into:

- Training set: {len(train_df)} samples
- Validation set: {len(val_df)} samples

Stratified sampling was performed based on `{LABEL_COLUMN}`.

Random seed: {RANDOM_SEED}

All {len(test_df)} samples from the original official test split were preserved.

Project-derived majority-vote columns and `sample_id` were added to the
processed test data. The original raw test file remains unchanged.

## Final dataset sizes

| Split | Samples |
|---|---:|
| Training | {len(train_df)} |
| Validation | {len(val_df)} |
| Test | {len(test_df)} |
| **Total** | **{len(all_sample_ids)}** |

## Sample ID

A project-generated `sample_id` column is included in all final split files.

- Training and validation IDs use the `train_` prefix.
- Test IDs use the `test_` prefix.

The IDs support sample identification, prediction alignment,
model-output merging, and error analysis.

All {all_sample_ids.nunique()} sample IDs are unique across the three splits.

## Data integrity

- Training and validation samples do not overlap.
- All original training samples are assigned to either training or validation.
- All original test samples are retained.
- The official test split is not used for training or validation.
- The original raw dataset files remain unchanged.
"""

    protocol_path = SPLIT_DIR / "split_protocol.md"

    with open(protocol_path, "w", encoding="utf-8") as f:
        f.write(protocol)


if __name__ == "__main__":
    main()
