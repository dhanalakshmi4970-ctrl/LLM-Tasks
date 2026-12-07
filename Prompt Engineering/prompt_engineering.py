from transformers import pipeline
import pandas as pd
import os


# ============================================================
# WEEK 6 - PROMPT ENGINEERING
# Designing Effective Prompts for Large Language Models
# ============================================================


# ------------------------------------------------------------
# 1. CREATE DATASET FOLDER
# ------------------------------------------------------------

os.makedirs("dataset", exist_ok=True)


# ------------------------------------------------------------
# 2. LOAD LANGUAGE MODEL
# ------------------------------------------------------------

print("========================================")
print("Loading model...")
print("========================================")

generator = pipeline(
    "text-generation",
    model="distilgpt2"
)

print("Model loaded successfully!")
print()


# ------------------------------------------------------------
# 3. TWO REAL-WORLD PROBLEMS
# ------------------------------------------------------------

problems = [

    {
        "problem_id": "P01",
        "domain": "Education",
        "problem": (
            "A student has 5 books, buys 3 more, "
            "and gives away 2 books. How many books remain?"
        )
    },

    {
        "problem_id": "P02",
        "domain": "Programming",
        "problem": (
            "Explain why a Python program that uses "
            "print(name) can raise a NameError when "
            "name has not been defined."
        )
    }

]


# ============================================================
# 4. ZERO-SHOT PROMPTING
# ============================================================
#
# Zero-Shot Prompting:
# The model receives the question WITHOUT any examples.
#
# We have 2 examples:
# P01-ZS
# P02-ZS
# ============================================================

zero_shot_prompts = [

    {
        "prompt_id": "P01-ZS",
        "problem_id": "P01",
        "technique": "Zero-Shot",
        "prompt": (
            "Solve this problem clearly: "
            "A student has 5 books, buys 3 more, "
            "and gives away 2 books. "
            "How many books remain?"
        )
    },

    {
        "prompt_id": "P02-ZS",
        "problem_id": "P02",
        "technique": "Zero-Shot",
        "prompt": (
            "Explain why print(name) can raise a "
            "NameError in Python when name has not "
            "been defined."
        )
    }

]


# ============================================================
# 5. ONE-SHOT PROMPTING
# ============================================================
#
# One-Shot Prompting:
# One example is given before the actual question.
#
# We have 2 examples:
# P01-OS
# P02-OS
# ============================================================

one_shot_prompts = [

    {
        "prompt_id": "P01-OS",
        "problem_id": "P01",
        "technique": "One-Shot",
        "prompt": """Example:

Problem:
A student has 4 books, buys 2 more, and gives away 1 book.

Answer:
4 + 2 - 1 = 5 books.

Now solve:

A student has 5 books, buys 3 more, and gives away 2 books.
How many books remain?"""
    },

    {
        "prompt_id": "P02-OS",
        "problem_id": "P02",
        "technique": "One-Shot",
        "prompt": """Example:

Code:
print(age)

Explanation:
If age has not been defined, Python raises NameError
because the variable does not exist.

Now explain:

Why can print(name) raise NameError when name has not
been defined?"""
    }

]


# ============================================================
# 6. FEW-SHOT PROMPTING
# ============================================================
#
# Few-Shot Prompting:
# Multiple examples are given before the actual question.
#
# Each prompt below contains TWO examples.
#
# We have 2 Few-Shot prompts:
# P01-FS
# P02-FS
# ============================================================

few_shot_prompts = [

    {
        "prompt_id": "P01-FS",
        "problem_id": "P01",
        "technique": "Few-Shot",
        "prompt": """Solve the question using the examples below.

Example 1:
A student has 5 books, buys 2 more, and gives away 1.
Calculation: 5 + 2 - 1 = 6 books.

Example 2:
A student has 10 books, buys 3 more, and gives away 4.
Calculation: 10 + 3 - 4 = 9 books.

Now solve:

A student has 5 books, buys 3 more, and gives away 2 books.
How many books remain?"""
    },

    {
        "prompt_id": "P02-FS",
        "problem_id": "P02",
        "technique": "Few-Shot",
        "prompt": """Explain the Python error using the examples below.

Example 1:
Code: print(age)
Explanation: NameError occurs if age was never defined.

Example 2:
Code: print(total)
Explanation: NameError occurs if total does not exist
in the current scope.

Now explain:

Why can print(name) raise NameError when name has not
been defined?"""
    }

]


# ============================================================
# 7. ROLE PROMPTING
# ============================================================
#
# Role Prompting:
# The model is given a specific role before answering.
#
# We have 2 examples:
# P01-ROLE
# P02-ROLE
# ============================================================

role_prompts = [

    {
        "prompt_id": "P01-ROLE",
        "problem_id": "P01",
        "technique": "Role Prompting",
        "prompt": (
            "You are a Mathematics Teacher. "
            "Explain to a beginner how to solve this problem: "
            "A student has 5 books, buys 3 more, "
            "and gives away 2 books. "
            "How many books remain?"
        )
    },

    {
        "prompt_id": "P02-ROLE",
        "problem_id": "P02",
        "technique": "Role Prompting",
        "prompt": (
            "You are a Python Programming Teacher. "
            "Explain simply why print(name) can cause "
            "a NameError when name has not been defined. "
            "Give a simple example."
        )
    }

]


# ============================================================
# 8. CHAIN-OF-THOUGHT / STEP-BY-STEP PROMPTING
# ============================================================
#
# This section asks the model to provide concise solution steps.
#
# We have 2 examples:
# P01-COT
# P02-COT
# ============================================================

cot_prompts = [

    {
        "prompt_id": "P01-COT",
        "problem_id": "P01",
        "technique": "Chain-of-Thought",
        "prompt": (
            "Solve this problem using concise solution steps "
            "and then give the final answer: "
            "A student has 5 books, buys 3 more, "
            "and gives away 2 books. "
            "How many books remain?"
        )
    },

    {
        "prompt_id": "P02-COT",
        "problem_id": "P02",
        "technique": "Chain-of-Thought",
        "prompt": (
            "Explain using concise steps why print(name) "
            "can cause a NameError when name has not "
            "been defined. End with a simple fix."
        )
    }

]


# ============================================================
# 9. COMBINE ALL PROMPTS
# ============================================================

prompts = (
    zero_shot_prompts
    + one_shot_prompts
    + few_shot_prompts
    + role_prompts
    + cot_prompts
)


# ============================================================
# 10. DISPLAY PROMPT SUMMARY
# ============================================================

print("========================================")
print("PROMPT SUMMARY")
print("========================================")

print("Zero-Shot prompts :", len(zero_shot_prompts))
print("One-Shot prompts  :", len(one_shot_prompts))
print("Few-Shot prompts  :", len(few_shot_prompts))
print("Role prompts      :", len(role_prompts))
print("CoT prompts       :", len(cot_prompts))
print("----------------------------------------")
print("Total prompts     :", len(prompts))
print("========================================")
print()


# ============================================================
# 11. SAVE ALL PROMPTS TO CSV
# ============================================================

prompts_df = pd.DataFrame(prompts)

prompts_df.to_csv(
    "dataset/prompts.csv",
    index=False
)

print("prompts.csv created successfully!")
print()


# ============================================================
# 12. GENERATE RESPONSES
# ============================================================

responses = []


for item in prompts:

    print(
        "Generating response for:",
        item["prompt_id"],
        "-",
        item["technique"]
    )

    try:

        result = generator(
            item["prompt"],
            max_new_tokens=80,
            temperature=0.7,
            do_sample=True,
            pad_token_id=generator.tokenizer.eos_token_id
        )

        generated_text = result[0]["generated_text"]

        # Remove the original prompt from the generated text
        response = generated_text[
            len(item["prompt"]):
        ].strip()

        responses.append(
            {
                "prompt_id": item["prompt_id"],
                "problem_id": item["problem_id"],
                "technique": item["technique"],
                "prompt": item["prompt"],
                "generated_response": response
            }
        )

    except Exception as e:

        print(
            "Error generating response for",
            item["prompt_id"],
            ":",
            e
        )

        responses.append(
            {
                "prompt_id": item["prompt_id"],
                "problem_id": item["problem_id"],
                "technique": item["technique"],
                "prompt": item["prompt"],
                "generated_response": "ERROR: " + str(e)
            }
        )


print()


# ============================================================
# 13. SAVE GENERATED RESPONSES
# ============================================================

responses_df = pd.DataFrame(responses)

responses_df.to_csv(
    "dataset/generated_responses.csv",
    index=False
)

print("generated_responses.csv created successfully!")
print()


# ============================================================
# 14. COMPARE PROMPTING TECHNIQUES
# ============================================================

comparison_rows = []


for problem in problems:

    pid = problem["problem_id"]

    problem_responses = responses_df[
        responses_df["problem_id"] == pid
    ]

    for _, row in problem_responses.iterrows():

        comparison_rows.append(
            {
                "problem_id": pid,
                "domain": problem["domain"],
                "technique": row["technique"],
                "response_length": len(
                    str(row["generated_response"]).split()
                ),
                "response": row["generated_response"]
            }
        )


comparison_df = pd.DataFrame(comparison_rows)

comparison_df.to_csv(
    "dataset/prompt_comparison.csv",
    index=False
)

print("prompt_comparison.csv created successfully!")
print()


# ============================================================
# 15. REASONING QUESTIONS
# ============================================================

reasoning_questions = [

    {
        "question_id": "R01",
        "question": (
            "A student has 8 notebooks and buys 5 more. "
            "Then 3 are given away. "
            "How many notebooks remain?"
        ),
        "expected_answer": "10"
    },

    {
        "question_id": "R02",
        "question": (
            "A shop has 20 pens. It sells 7 pens in the morning "
            "and 5 pens in the evening. "
            "How many pens remain?"
        ),
        "expected_answer": "8"
    },

    {
        "question_id": "R03",
        "question": (
            "A person has 15000 rupees and spends 4000 on rent "
            "and 2500 on food. "
            "How much money remains?"
        ),
        "expected_answer": "8500"
    }

]


# ============================================================
# 16. FUNCTION TO GENERATE A SINGLE RESPONSE
# ============================================================

def generate_single_prompt(prompt):

    try:

        result = generator(
            prompt,
            max_new_tokens=60,
            temperature=0.7,
            do_sample=True,
            pad_token_id=generator.tokenizer.eos_token_id
        )

        generated_text = result[0]["generated_text"]

        return generated_text[
            len(prompt):
        ].strip()

    except Exception as e:

        return "ERROR: " + str(e)


# ============================================================
# 17. EVALUATE NORMAL VS STEP-BY-STEP PROMPTING
# ============================================================

evaluation_rows = []


for item in reasoning_questions:

    normal_prompt = (
        "Answer this question directly and give only "
        "the final answer: "
        + item["question"]
    )

    cot_prompt = (
        "Solve this question using concise solution steps "
        "and then give the final answer: "
        + item["question"]
    )

    normal_response = generate_single_prompt(
        normal_prompt
    )

    cot_response = generate_single_prompt(
        cot_prompt
    )

    evaluation_rows.append(
        {
            "question_id": item["question_id"],
            "question": item["question"],
            "expected_answer": item["expected_answer"],
            "normal_prompt_response": normal_response,
            "chain_of_thought_response": cot_response,
            "normal_response_length": len(
                normal_response.split()
            ),
            "cot_response_length": len(
                cot_response.split()
            )
        }
    )


# ============================================================
# 18. SAVE EVALUATION RESULTS
# ============================================================

evaluation_df = pd.DataFrame(
    evaluation_rows
)

evaluation_df.to_csv(
    "dataset/evaluation_results.csv",
    index=False
)

print("evaluation_results.csv created successfully!")
print()


# ============================================================
# 19. REUSABLE PROMPT TEMPLATES
# ============================================================

templates = [

    {
        "template_id": "T01",
        "application": "Education",
        "template": (
            "You are a {role}. "
            "Explain {topic} to a {audience}. "
            "Give a simple explanation and one example."
        )
    },

    {
        "template_id": "T02",
        "application": "Customer Support",
        "template": (
            "You are a customer support assistant. "
            "A customer says: {customer_problem}. "
            "Respond politely, identify the issue, "
            "and suggest the next step."
        )
    },

    {
        "template_id": "T03",
        "application": "Programming",
        "template": (
            "You are a programming teacher. "
            "Explain {programming_topic} to a beginner. "
            "Include a short example and a simple solution."
        )
    }

]


# ============================================================
# 20. SAVE REUSABLE TEMPLATES
# ============================================================

templates_df = pd.DataFrame(
    templates
)

templates_df.to_csv(
    "dataset/reusable_prompt_templates.csv",
    index=False
)

print(
    "reusable_prompt_templates.csv "
    "created successfully!"
)

print()


# ============================================================
# 21. FINAL SUMMARY
# ============================================================

print("========================================")
print("PROMPT ENGINEERING TASK COMPLETED")
print("========================================")

print()
print("Prompting Techniques Used:")
print("1. Zero-Shot Prompting")
print("2. One-Shot Prompting")
print("3. Few-Shot Prompting")
print("4. Role Prompting")
print("5. Chain-of-Thought Prompting")

print()
print("Number of prompts:")
print("Zero-Shot       :", len(zero_shot_prompts))
print("One-Shot        :", len(one_shot_prompts))
print("Few-Shot        :", len(few_shot_prompts))
print("Role Prompting  :", len(role_prompts))
print("Chain-of-Thought:", len(cot_prompts))
print("TOTAL           :", len(prompts))

print()
print("Generated responses:", len(responses_df))
print("Evaluation questions:", len(evaluation_df))

print()
print("Files created inside dataset/:")
print("----------------------------------------")
print("1. prompts.csv")
print("2. generated_responses.csv")
print("3. prompt_comparison.csv")
print("4. evaluation_results.csv")
print("5. reusable_prompt_templates.csv")

print()
print("========================================")
print("DONE SUCCESSFULLY!")
print("========================================")