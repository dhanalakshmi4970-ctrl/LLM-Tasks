import os
import re
import pandas as pd
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize

# Download NLTK data
nltk.download("punkt")

# Project paths
base_dir = os.path.dirname(os.path.abspath(__file__))
dataset_dir = os.path.join(base_dir, "dataset")

input_path = os.path.join(dataset_dir, "rawtext.txt")
clean_path = os.path.join(dataset_dir, "clean_text.csv")
tokens_path = os.path.join(dataset_dir, "tokens.csv")

# Read raw text
with open(input_path, "r", encoding="utf-8") as file:
    text = file.read()

print("========== ORIGINAL TEXT ==========\n")
print(text)

# Text Cleaning
text = text.lower()
text = re.sub(r"\d+", "", text)
text = re.sub(r"[^\w\s]", "", text)
text = re.sub(r"\s+", " ", text).strip()

print("\n========== CLEANED TEXT ==========\n")
print(text)

# Sentence Tokenization
sentences = sent_tokenize(text)

print("\n========== SENTENCE TOKENS ==========\n")
for i, sentence in enumerate(sentences, start=1):
    print(f"{i}. {sentence}")

# Word Tokenization
tokens = word_tokenize(text)

print("\n========== WORD TOKENS ==========\n")
for token in tokens:
    print(token)

# Save cleaned text
clean_df = pd.DataFrame({"Clean_Text": [text]})
clean_df.to_csv(clean_path, index=False)

# Save tokens
tokens_df = pd.DataFrame({"Token": tokens})
tokens_df.to_csv(tokens_path, index=False)

print("\n clean_text.csv created successfully.")
print(" tokens.csv created successfully.")
print(" Text Preprocessing Completed Successfully!")