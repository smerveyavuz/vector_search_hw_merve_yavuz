from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
from index_embeddings import MODEL_NAME, ES_URL, INDEX_NAME


def main():
    es = Elasticsearch(
        ES_URL,
        request_timeout=120,
        max_retries=3,
        retry_on_timeout=True
    )

    model = SentenceTransformer(MODEL_NAME, device="cpu")

    query = input("Enter your search query: ").strip()

    query_vector = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    response = es.search(
        index=INDEX_NAME,
        knn={
            "field": "embedding",
            "query_vector": query_vector,
            "k": 5,
            "num_candidates": 100
        },
        source_excludes=["embedding"],
        size=5
    )

    print("\nVECTOR SEARCH RESULTS")
    print("=" * 60)
    print(f"Search query: {query}")

    for i, hit in enumerate(response["hits"]["hits"], 1):
        source = hit["_source"]

        print(f"\nResult {i}")
        print(f"Score: {hit['_score']:.4f}")
        print(f"Product: {source.get('product_title')}")
        print(f"Rating: {source.get('rating')}")
        print(f"Category: {source.get('main_category')}")
        print("-" * 60)


if __name__ == "__main__":
    main()