# Week 11 - Vector Embeddings with ChromaDB

## Domain
Education (10 sample text documents).

## What the project does
- Creates 10 `.txt` documents and 10 test queries.
- Generates embeddings with Sentence Transformers (`all-MiniLM-L6-v2`).
- Stores documents, embeddings, and metadata in a persistent ChromaDB collection.
- Retrieves the Top-5 documents for each query using semantic similarity.
- Compares the results with TF-IDF keyword search.
- Saves the embedding matrix and search results.
- Generates a companion Jupyter notebook.

## Recommended setup (Windows)
Use Python 3.11 or 3.12 for the smoothest compatibility with PyTorch and Sentence Transformers.

```bat
cd path\to\Vector_Embeddings
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python vector_store.py
```

The first run downloads the embedding model and may take a few minutes. Internet access is needed for the first model download.

## Outputs
- `dataset/documents/`: 10 education text files
- `dataset/queries.csv`: 10 test queries
- `dataset/embeddings.npy`: numerical embedding matrix
- `dataset/retrieved_results.csv`: Top-5 results from semantic and keyword search
- `chroma_db/`: persistent ChromaDB database
- `notebook/Week11_Vector_Embeddings.ipynb`: notebook for reviewing results

## Open the notebook
```bat
jupyter notebook
```
Then open `notebook/Week11_Vector_Embeddings.ipynb`.

## Important
Running `python vector_store.py` rebuilds the ChromaDB collection named `education_knowledge_base` and regenerates the output CSV and embeddings. Keep a backup if you want to preserve previous experiment results.
