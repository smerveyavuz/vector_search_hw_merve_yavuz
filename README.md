# Semantic Vector Search with Elasticsearch

## Project Overview

This project implements a semantic vector search pipeline using Amazon Beauty product reviews, Sentence Transformers, and Elasticsearch.

The objective is to transform textual product and review data into dense vector embeddings and retrieve semantically relevant products based on natural language queries.

## Technologies

- Python 3.14
- Pandas
- NumPy
- PyTorch
- Sentence Transformers
- Elasticsearch 8.16.1
- Docker Compose
- Visual Studio Code

## Project Architecture

```text
Amazon Product Metadata + Reviews
                |
                v
        Data Preparation
                |
                v
       Cleaned Dataset
         (500 records)
                |
                v
      Sentence Transformers
                |
                v
    384-Dimensional Embeddings
                |
                v
         Elasticsearch
                |
                v
      Semantic Vector Search
```

## Project Structure

```text
vector_search_hw_merve_yavuz/
├── data/
│   ├── meta.jsonl.gz
│   └── reviews.jsonl.gz
├── screenshots/
├── data_preparation.py
├── index_embeddings.py
├── vector_search.py
├── docker-compose.yaml
├── requirements.txt
├── .gitignore
└── README.md
```

## Data Preparation

Product metadata and customer reviews were processed and combined using Pandas. Missing records were removed to obtain a clean dataset suitable for embedding generation.

| Processing Stage | Record Count |
|---|---:|
| Initial records | 540 |
| Intermediate dataset | 540 |
| Final cleaned dataset | 500 |

## Embedding Generation

Sentence Transformers was used to convert textual data into numerical vector representations.

- Total records: 500
- Embedding dimensions: 384
- Embedding shape: (500, 384)
- Device: CPU
- Normalized embeddings: Enabled

## Elasticsearch Index Configuration

| Parameter | Value |
|---|---|
| Elasticsearch version | 8.16.1 |
| Index name | beauty_reviews |
| Vector field | embedding |
| Field type | dense_vector |
| Dimensions | 384 |
| Similarity metric | cosine |
| Index algorithm | int8_hnsw |
| Indexed documents | 500 |
| Indexing errors | 0 |

## Semantic Vector Search

User queries are converted into vector embeddings using the same embedding model. Elasticsearch retrieves the five most relevant documents based on vector similarity.

The search results include:

- Similarity score
- Product title
- Customer rating
- Product category

Example search queries:

- Long lasting moisturizing lipstick
- Moisturizing products for dry skin
- Natural hair care products

## Installation and Execution

Create a Python virtual environment:

```powershell
py -m venv .venv
```

Install the required dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

Place the source dataset files in the `data/` directory.

Start Elasticsearch and ensure that it is accessible at:

```text
http://localhost:9200
```

Run data preparation:

```powershell
.\.venv\Scripts\python.exe data_preparation.py
```

Generate embeddings and index documents:

```powershell
.\.venv\Scripts\python.exe index_embeddings.py
```

Execute semantic vector search:

```powershell
.\.venv\Scripts\python.exe vector_search.py
```

## Validation Results

| Validation | Result |
|---|---|
| Data preparation | Successful |
| Embedding generation | Successful |
| Document indexing | Successful |
| Indexed document count | 500 |
| Vector search | Successful |
| Index mapping validation | Successful |
| Cluster health | Green |
| Active shard percentage | 100% |
| Unassigned shards | 0 |

## Environment Note

A Docker Compose configuration was prepared for Elasticsearch and Kibana. Due to a Docker Desktop engine issue, Elasticsearch 8.16.1 was executed directly on Windows for the implementation and testing of the pipeline.

All reported validation results were obtained from the local Elasticsearch instance. The Docker Compose environment and Kibana were not validated.

## Screenshots

Execution results, indexing results, vector search outputs, index mapping, and cluster health validation are available in the `screenshots/` directory.

## Conclusion

The project successfully demonstrates an end-to-end semantic vector search pipeline, covering data preparation, embedding generation, document indexing, and similarity-based retrieval using Elasticsearch.

## Author

**Merve Yavuz**

Data Engineering Bootcamp — Week 15

Semantic Vector Search Homework
