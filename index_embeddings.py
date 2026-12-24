from elasticsearch import Elasticsearch, helpers
from sentence_transformers import SentenceTransformer

from data_preparation import prepare_data


ES_URL = "http://localhost:9200"
INDEX_NAME = "beauty_reviews"
MODEL_NAME = "all-MiniLM-L6-v2"


def create_index(es):
    mappings = {
        "properties": {
            "product_title": {"type": "text"},
            "review_title": {"type": "text"},
            "review_text": {"type": "text"},
            "rating": {"type": "float"},
            "main_category": {"type": "keyword"},
            "combined_text": {"type": "text"},
            "embedding": {
                "type": "dense_vector",
                "dims": 384,
                "index": True,
                "similarity": "cosine"
            }
        }
    }

    if es.indices.exists(index=INDEX_NAME):
        es.indices.delete(index=INDEX_NAME)

    es.indices.create(
        index=INDEX_NAME,
        mappings=mappings,
        settings={
            "number_of_shards": 1,
            "number_of_replicas": 0
        }
    )

    print(f"Index created: {INDEX_NAME}")


def main():
    es = Elasticsearch(
    ES_URL,
    request_timeout=120,
    max_retries=3,
    retry_on_timeout=True)

    if not es.ping():
        raise ConnectionError("Elasticsearch connection failed.")

    print("Elasticsearch connection successful.")

    df, counts = prepare_data()

    for step, count in counts.items():
        print(f"{step}: {count}")

    assert len(df) == 500

    print("\nLoading SentenceTransformers model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    print("Generating embeddings...")

    embeddings = model.encode(
        df["combined_text"].tolist(),
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    print(f"Embedding shape: {embeddings.shape}")

    assert embeddings.shape == (500, 384)

    create_index(es)

    actions = []

    for i, row in df.iterrows():
        actions.append({
            "_index": INDEX_NAME,
            "_id": str(i),
            "_source": {
                "product_title": row["product_title"],
                "review_title": str(row["review_title"]),
                "review_text": str(row["review_text"]),
                "rating": float(row["rating"]),
                "main_category": row["main_category"],
                "combined_text": row["combined_text"],
                "embedding": embeddings[i].tolist()
            }
        })

    success, errors = helpers.bulk(
        es,
        actions,
        refresh=True
    )

    indexed_count = es.count(
        index=INDEX_NAME
    )["count"]

    print("\nINDEXING RESULTS")
    print("-" * 45)
    print(f"Successfully indexed: {success}")
    print(f"Errors: {errors}")
    print(f"Total indexed records: {indexed_count}")

    assert indexed_count == 500

    print("\nIndexing completed successfully.")


if __name__ == "__main__":
    main()