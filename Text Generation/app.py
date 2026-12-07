from transformers import pipeline
import pandas as pd


# ============================================================
# TEXT GENERATION USING HUGGING FACE
# ============================================================

print("==============================================")
print("       TEXT GENERATION USING HUGGING FACE")
print("==============================================")


# ============================================================
# LOAD HUGGING FACE TEXT GENERATION MODEL
# ============================================================

print("\nLoading DistilGPT-2 model...")

generator = pipeline(
    "text-generation",
    model="distilgpt2"
)

print("Model loaded successfully!")


# ============================================================
# GET PROMPT FROM USER
# ============================================================

prompt = input("\nEnter your prompt: ")


# ============================================================
# DEFINE TEMPERATURE AND TOP-K VALUES
# ============================================================

temperature_values = [0.2, 0.7, 1.0]

top_k_values = [20, 70, 100]


# ============================================================
# CREATE LIST TO STORE CSV RESULTS
# ============================================================

csvfile = []


# ============================================================
# GENERATE TEXT FOR DIFFERENT PARAMETERS
# ============================================================

print("\nGenerating text...")
print("----------------------------------------------")

for temperature in temperature_values:

    for top_k in top_k_values:

        print(
            f"Generating → Temperature: {temperature}, "
            f"Top-K: {top_k}"
        )

        output = generator(
            prompt,
            max_new_tokens=50,
            temperature=temperature,
            top_k=top_k,
            do_sample=True,
            num_return_sequences=1
        )

        generated_text = output[0]["generated_text"]


        # ====================================================
        # STORE EACH RESULT
        # ====================================================

        csvfile.append(
            {
                "Prompt": prompt,
                "Temperature": temperature,
                "Top-K": top_k,
                "Generated Text": generated_text
            }
        )


# ============================================================
# CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(csvfile)


# ============================================================
# SAVE RESULTS TO CSV
# ============================================================

df.to_csv(
    "generated_text.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n==============================================")
print("          TEXT GENERATION COMPLETED")
print("==============================================")

print(f"\nTotal generations created: {len(df)}")

print("\nResults:")
print(df.to_string(index=False))

print("\n==============================================")
print("CSV file saved successfully!")
print("File name: generated_text.csv")
print("==============================================")