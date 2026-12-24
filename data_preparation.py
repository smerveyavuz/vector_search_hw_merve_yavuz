from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"


def prepare_data():
    # Read compressed JSON Lines files
    reviews = pd.read_json(
        DATA_DIR / "reviews.jsonl.gz", lines=True
    )

    metadata = pd.read_json(
        DATA_DIR / "meta.jsonl.gz", lines=True
    )

    review_count = len(reviews)

    # Rename columns to avoid naming conflicts
    reviews = reviews.rename(columns={
        "title": "review_title",
        "text": "review_text"
    })

    metadata = metadata.rename(columns={
        "title": "product_title"
    })

    # Select required metadata columns
    metadata = metadata[
        ["parent_asin", "product_title", "main_category"]
    ]

    # Left join reviews with product metadata
    merged = reviews.merge(
        metadata,
        left_on="asin",
        right_on="parent_asin",
        how="left",
        suffixes=("", "_meta")
    )

    joined_count = len(merged)

    # Remove records with missing product information
    merged = merged.dropna(
        subset=["product_title", "main_category"]
    ).copy()

    # Create combined text for embedding generation
    merged["combined_text"] = (
        merged["review_title"].fillna("") + " " +
        merged["review_text"].fillna("") + " " +
        merged["product_title"]
    )

    clean_count = len(merged)

    counts = {
        "Reviews": review_count,
        "After left join": joined_count,
        "After dropping missing records": clean_count
    }

    return merged.reset_index(drop=True), counts


if __name__ == "__main__":
    df, counts = prepare_data()

    print("\nDATA PREPARATION RESULTS")
    print("-" * 45)

    for step, count in counts.items():
        print(f"{step}: {count}")

    print("\nSample records:")
    print(df[["product_title", "rating", "main_category"]].head())

    assert list(counts.values()) == [540, 540, 500], \
        "Record counts do not match expected values."

    print("\nData preparation completed successfully.")