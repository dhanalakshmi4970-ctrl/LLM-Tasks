# ============================================================
# TEXT EMBEDDING PROJECT
# ============================================================
# Task:
# 1. Collect 20 sentences on different topics
# 2. Generate embeddings
# 3. Compare sentence pairs
# 4. Calculate cosine similarity
# 5. Find top 5 most similar pairs
# 6. Save embeddings and similarity scores as CSV files
# ============================================================

# -----------------------------
# IMPORT REQUIRED LIBRARIES
# -----------------------------

import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# STEP 1: COLLECT 20 SENTENCES
# ============================================================

sentences = [
    "Artificial intelligence is transforming many industries.",
    "Machine learning is a branch of artificial intelligence.",
    "Deep learning uses neural networks to learn from data.",
    "Python is a popular programming language for artificial intelligence.",
    "Students use online platforms to learn programming skills.",
    
    "The weather is sunny and pleasant today.",
    "Heavy rainfall caused flooding in several areas.",
    "Climate change is affecting weather patterns around the world.",
    "Scientists study the atmosphere to understand climate change.",
    "Renewable energy can help reduce environmental pollution.",
    
    "Football is one of the most popular sports in the world.",
    "Cricket is widely followed by millions of fans.",
    "The players practiced every day before the tournament.",
    "The team won the final match after a difficult competition.",
    "Sports can improve physical fitness and teamwork.",
    
    "The university library contains thousands of books.",
    "Reading books can improve knowledge and vocabulary.",
    "The restaurant serves fresh food to its customers.",
    "The new smartphone has a powerful processor and camera.",
    "Electric vehicles can reduce dependence on fossil fuels."
]


# ============================================================
# DISPLAY THE SENTENCES
# ============================================================

print("\n" + "=" * 70)
print("TEXT EMBEDDING PROJECT")
print("=" * 70)

print("\n20 Sentences:")
print("-" * 70)

for i, sentence in enumerate(sentences, start=1):
    print(f"{i}. {sentence}")


# ============================================================
# STEP 2: LOAD THE EMBEDDING MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING EMBEDDING MODEL")
print("=" * 70)

# This model converts sentences into numerical vectors
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model loaded successfully!")


# ============================================================
# STEP 3: GENERATE EMBEDDINGS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING EMBEDDINGS")
print("=" * 70)

embeddings = model.encode(sentences)

print("Embeddings generated successfully!")

print("\nNumber of sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)


# ============================================================
# STEP 4: SAVE EMBEDDINGS TO CSV
# ============================================================

print("\n" + "=" * 70)
print("SAVING EMBEDDINGS")
print("=" * 70)

# Create column names for embedding dimensions
embedding_columns = [
    f"embedding_{i+1}"
    for i in range(embeddings.shape[1])
]

# Create DataFrame
embedding_df = pd.DataFrame(
    embeddings,
    columns=embedding_columns
)

# Add sentence number and original sentence
embedding_df.insert(
    0,
    "sentence",
    sentences
)

embedding_df.insert(
    0,
    "sentence_id",
    range(1, len(sentences) + 1)
)

# Save embeddings
embedding_df.to_csv(
    "sentence_embeddings.csv",
    index=False
)

print("Embedding CSV file created:")
print("sentence_embeddings.csv")


# ============================================================
# STEP 5: CREATE SENTENCE PAIRS
# ============================================================

print("\n" + "=" * 70)
print("CREATING SENTENCE PAIRS")
print("=" * 70)

# At least 10 sentence pairs
pairs = [
    (1, 2),
    (2, 3),
    (1, 3),
    (6, 7),
    (7, 8),
    (8, 9),
    (11, 12),
    (11, 15),
    (16, 17),
    (4, 5),
    (10, 20),
    (18, 19),
    (1, 18),
    (3, 16),
    (11, 18)
]


# ============================================================
# STEP 6: CALCULATE COSINE SIMILARITY
# ============================================================

print("\n" + "=" * 70)
print("CALCULATING COSINE SIMILARITY")
print("=" * 70)

similarity_results = []

for sentence1_id, sentence2_id in pairs:

    # Get embeddings
    embedding1 = embeddings[sentence1_id - 1]
    embedding2 = embeddings[sentence2_id - 1]

    # Calculate cosine similarity
    similarity = cosine_similarity(
        [embedding1],
        [embedding2]
    )[0][0]

    similarity_results.append({
        "sentence_1_id": sentence1_id,
        "sentence_1": sentences[sentence1_id - 1],
        "sentence_2_id": sentence2_id,
        "sentence_2": sentences[sentence2_id - 1],
        "cosine_similarity": similarity
    })


# ============================================================
# STEP 7: CREATE SIMILARITY DATAFRAME
# ============================================================

similarity_df = pd.DataFrame(similarity_results)

# Sort from highest similarity to lowest
similarity_df = similarity_df.sort_values(
    by="cosine_similarity",
    ascending=False
)

# Reset numbering
similarity_df = similarity_df.reset_index(drop=True)

# Add pair number
similarity_df.insert(
    0,
    "pair_id",
    range(1, len(similarity_df) + 1)
)


# ============================================================
# STEP 8: SAVE SIMILARITY RESULTS TO CSV
# ============================================================

similarity_df.to_csv(
    "sentence_similarity.csv",
    index=False
)

print("Similarity CSV file created:")
print("sentence_similarity.csv")


# ============================================================
# STEP 9: DISPLAY ALL SIMILARITY SCORES
# ============================================================

print("\n" + "=" * 70)
print("SENTENCE PAIR SIMILARITY SCORES")
print("=" * 70)

for _, row in similarity_df.iterrows():

    print(
        f"\nPair {row['pair_id']}:"
    )

    print(
        f"Sentence 1: {row['sentence_1']}"
    )

    print(
        f"Sentence 2: {row['sentence_2']}"
    )

    print(
        f"Cosine Similarity: "
        f"{row['cosine_similarity']:.4f}"
    )


# ============================================================
# STEP 10: FIND TOP 5 MOST SIMILAR PAIRS
# ============================================================

top_5 = similarity_df.head(5)


print("\n" + "=" * 70)
print("TOP 5 MOST SIMILAR SENTENCE PAIRS")
print("=" * 70)

for _, row in top_5.iterrows():

    print(
        f"\nRank {row['pair_id']}"
    )

    print(
        f"Sentence 1: {row['sentence_1']}"
    )

    print(
        f"Sentence 2: {row['sentence_2']}"
    )

    print(
        f"Similarity Score: "
        f"{row['cosine_similarity']:.4f}"
    )


# ============================================================
# STEP 11: SAVE TOP 5 RESULTS
# ============================================================

top_5.to_csv(
    "top_5_similar_pairs.csv",
    index=False
)

print("\nTop 5 CSV file created:")
print("top_5_similar_pairs.csv")


# ============================================================
# STEP 12: SAVE EMBEDDINGS AS NUMPY FILE
# ============================================================

np.save(
    "sentence_embeddings.npy",
    embeddings
)

print("\nNumPy embedding file created:")
print("sentence_embeddings.npy")


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 70)

print("\nFiles created automatically:")

print("1. sentence_embeddings.csv")
print("2. sentence_similarity.csv")
print("3. top_5_similar_pairs.csv")
print("4. sentence_embeddings.npy")

print("\nThese files are saved in the same folder as this Python file.")

print("\n" + "=" * 70)
print("END OF PROGRAM")
print("=" * 70)