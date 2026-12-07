import pandas as pd
from transformers import AutoTokenizer

# =====================================
# STEP 1: LOAD THE CLEAN TEXT DATASET
# =====================================

df = pd.read_csv("./dataset/clean_text.csv")

print("DATASET:")
print(df)

texts = df["clean_text"].dropna().tolist()

print("\nNumber of texts:", len(texts))


# =====================================
# STEP 2: SELECT FIRST TEXT
# =====================================

text = texts[0]

print("\nORIGINAL TEXT:")
print(text)


# =====================================
# STEP 3: LOAD BERT TOKENIZER
# =====================================

bert = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)

print("\nBERT tokenizer loaded")


# =====================================
# STEP 4: BERT TEXT TO TOKENS
# =====================================

bert_tokens = bert.tokenize(text)

print("\nBERT TOKENS:")
print(bert_tokens)


# =====================================
# STEP 5: BERT TOKENS TO TOKEN IDs
# =====================================

bert_ids = bert.encode(
    text,
    add_special_tokens=True
)

print("\nBERT TOKEN IDS:")
print(bert_ids)


# =====================================
# STEP 6: BERT TOKEN IDS TO TEXT
# =====================================

bert_decode = bert.decode(bert_ids)

print("\nBERT DECODED TEXT:")
print(bert_decode)


# =====================================
# STEP 7: LOAD GPT-2 TOKENIZER
# =====================================

gpt2 = AutoTokenizer.from_pretrained("gpt2")

print("\nGPT-2 tokenizer loaded")


# =====================================
# STEP 8: GPT-2 TEXT TO TOKENS
# =====================================

gpt2_tokens = gpt2.tokenize(text)

print("\nGPT-2 TOKENS:")
print(gpt2_tokens)


# =====================================
# STEP 9: GPT-2 TOKENS TO TOKEN IDs
# =====================================

gpt2_ids = gpt2.encode(
    text,
    add_special_tokens=False
)

print("\nGPT-2 TOKEN IDS:")
print(gpt2_ids)


# =====================================
# STEP 10: GPT-2 TOKEN IDS TO TEXT
# =====================================

gpt2_decode = gpt2.decode(gpt2_ids)

print("\nGPT-2 DECODED TEXT:")
print(gpt2_decode)


# =====================================
# STEP 11: COMPARE BERT AND GPT-2
# =====================================

print("\n========== COMPARISON ==========")

print("\nOriginal:")
print(text)

print("\nBERT TOKENS:")
print(bert_tokens)

print("\nGPT-2 TOKENS:")
print(gpt2_tokens)

print("\nBERT TOKEN COUNT:", len(bert_tokens))

print("GPT-2 TOKEN COUNT:", len(gpt2_tokens))


# =====================================
# STEP 12: PROCESS ALL TEXTS
# =====================================

results = []

for text in texts:

    b_tokens = bert.tokenize(text)
    g_tokens = gpt2.tokenize(text)

    results.append({

        "Original Text": text,

        "BERT Tokens": " ".join(b_tokens),

        "GPT-2 Tokens": " ".join(g_tokens),

        "BERT Count": len(b_tokens),

        "GPT-2 Count": len(g_tokens)

    })


# =====================================
# STEP 13: CREATE COMPARISON DATAFRAME
# =====================================

comparison = pd.DataFrame(results)

print("\n========== ALL TEXT COMPARISON ==========")

print(comparison)


# =====================================
# STEP 14: SAVE comparison.csv
# =====================================

comparison.to_csv(
    "./dataset/comparison.csv",
    index=False
)

print("\ncomparison.csv created successfully!")


# =====================================
# STEP 15: CREATE token_ids.csv
# =====================================

token_rows = []

for text in texts:

    # BERT
    b_tokens = bert.tokenize(text)

    b_ids = bert.convert_tokens_to_ids(
        b_tokens
    )

    # GPT-2
    g_tokens = gpt2.tokenize(text)

    g_ids = gpt2.convert_tokens_to_ids(
        g_tokens
    )

    token_rows.append({

        "Original Text": text,

        "BERT Tokens": " ".join(b_tokens),

        "BERT Token IDs": str(b_ids),

        "GPT-2 Tokens": " ".join(g_tokens),

        "GPT-2 Token IDs": str(g_ids)

    })


token_ids = pd.DataFrame(token_rows)


token_ids.to_csv(
    "./dataset/token_ids.csv",
    index=False
)

print("token_ids.csv created successfully!")


# =====================================
# STEP 16: CREATE vocabulary.txt
# =====================================

bert_vocab = bert.get_vocab()

gpt2_vocab = gpt2.get_vocab()


with open(
    "./dataset/vocabulary.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("===== BERT VOCABULARY =====\n")

    for token, token_id in bert_vocab.items():

        f.write(
            f"{token} : {token_id}\n"
        )


    f.write(
        "\n===== GPT-2 VOCABULARY =====\n"
    )


    for token, token_id in gpt2_vocab.items():

        f.write(
            f"{token} : {token_id}\n"
        )


print("vocabulary.txt created successfully!")


# =====================================
# STEP 17: VOCABULARY SIZE
# =====================================

print("\n========== VOCABULARY INFORMATION ==========")

print(
    "BERT vocabulary size:",
    bert.vocab_size
)

print(
    "GPT-2 vocabulary size:",
    gpt2.vocab_size
)


print(
    "BERT tokens in dataset:",
    comparison["BERT Count"].sum()
)

print(
    "GPT-2 tokens in dataset:",
    comparison["GPT-2 Count"].sum()
)


# =====================================
# STEP 18: HIGHEST TOKEN COUNT
# =====================================

print(
    "\nHighest BERT count:",
    comparison["BERT Count"].max()
)

print(
    "Highest GPT-2 count:",
    comparison["GPT-2 Count"].max()
)


print("\n========== TASK COMPLETED SUCCESSFULLY ==========")