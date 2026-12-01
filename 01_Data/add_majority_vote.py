
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "01_Data" / "processed"
TEST_FILE = DATA_DIR / "test_cleaned.csv"

ANNOTATOR_COLUMNS = [
    "annotator1",
    "annotator2",
    "annotator3"
]


def get_vote_result(row):
    labels = [
        str(row[col]).strip()
        for col in ANNOTATOR_COLUMNS
        if pd.notna(row[col]) and str(row[col]).strip() != ""
    ]

    if len(labels) != 3:
        return pd.Series(["Missing_Annotation", 0])

    counts = pd.Series(labels).value_counts()
    max_votes = counts.iloc[0]

    if max_votes >= 2:
        return pd.Series([counts.index[0], int(max_votes)])

    return pd.Series(["No_Majority", 0])


def main():
    if not TEST_FILE.exists():
        raise FileNotFoundError(f"Test file not found: {TEST_FILE}")

    df = pd.read_csv(TEST_FILE)

    missing_columns = [
        col for col in ANNOTATOR_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing annotator columns: {missing_columns}"
        )

    df[["evasion_label_majority", "majority_vote_count"]] = df.apply(
        get_vote_result,
        axis=1
    )

    df.to_csv(
        TEST_FILE,
        index=False,
        encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
