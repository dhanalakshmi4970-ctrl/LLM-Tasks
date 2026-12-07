
# ============================================================
# WEEK 10 - LANGCHAIN BASICS
# College Assistant Chatbot
# Automatic Project and Dataset Generation
# ============================================================

import pandas as pd
import nbformat as nbf

from pathlib import Path
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM


# ============================================================
# STEP 1: PROJECT PATHS AND FOLDER CREATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
NOTEBOOK_DIR = BASE_DIR / "notebook"

DATASET_DIR.mkdir(parents=True, exist_ok=True)
NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)

print("\n======================================")
print("   LANGCHAIN BASICS - WEEK 10")
print("======================================")

print("\nProject folders created successfully!")


# ============================================================
# STEP 2: CONNECT TO OLLAMA
# ============================================================

print("\nConnecting to Ollama...")

llm = OllamaLLM(
    model="llama3.2",
    temperature=0.7
)

print("Ollama model connected successfully!")


# ============================================================
# STEP 3: DEFINE FIVE PROMPT TEMPLATES
# ============================================================

templates = {

    "College Information": """
You are a college assistant.

Answer questions about college facilities,
campus information and student activities.

Use simple and understandable English.

Student Question: {question}

Answer:
""",

    "Course Information": """
You are an academic advisor.

Explain courses, subjects, programming languages
and syllabus in simple language.

Student Question: {question}

Answer:
""",

    "Admission Assistance": """
You are a college admission assistant.

Explain the general admission process,
eligibility criteria and required documents.

Do not invent college-specific admission details.

Student Question: {question}

Answer:
""",

    "Exam Assistance": """
You are an examination assistant.

Explain examination procedures, preparation tips
and effective study strategies.

Student Question: {question}

Answer:
""",

    "Career Guidance": """
You are a career counselor.

Suggest suitable career paths, skills
and job opportunities based on student interests.

Student Question: {question}

Answer:
"""
}

print("\nFive prompt templates created successfully!")


# ============================================================
# STEP 4: DEFINE COLLEGE CHATBOT FUNCTION
# ============================================================

def college_chatbot(category, question):

    if category not in templates:
        raise ValueError(f"Invalid category: {category}")

    prompt = PromptTemplate(
        input_variables=["question"],
        template=templates[category]
    )

    chain = prompt | llm

    response = chain.invoke({
        "question": question
    })

    return response


# ============================================================
# STEP 5: GENERATE prompts.csv
# ============================================================

prompt_data = []

for name, template in templates.items():

    prompt_data.append({
        "prompt_name": name,
        "prompt_template": template.strip()
    })

prompts_df = pd.DataFrame(prompt_data)

prompts_df.to_csv(
    DATASET_DIR / "prompts.csv",
    index=False
)

print("\nprompts.csv created successfully!")


# ============================================================
# STEP 6: GENERATE user_queries.csv
# ============================================================

queries_data = [

    ["College Information",
     "What facilities are available in a college?"],

    ["College Information",
     "Why is a library important for students?"],

    ["College Information",
     "What is the importance of a computer lab?"],

    ["College Information",
     "What extracurricular activities can students participate in?"],

    ["Course Information",
     "What are the important subjects in Computer Science?"],

    ["Course Information",
     "What is the difference between AI and Machine Learning?"],

    ["Course Information",
     "What is Database Management System?"],

    ["Course Information",
     "What programming languages should a CS student learn?"],

    ["Admission Assistance",
     "What documents are generally required for college admission?"],

    ["Admission Assistance",
     "What is the admission process for undergraduate courses?"],

    ["Admission Assistance",
     "What is the difference between merit admission and management admission?"],

    ["Admission Assistance",
     "Why is a transfer certificate required?"],

    ["Exam Assistance",
     "How can I prepare for semester examinations?"],

    ["Exam Assistance",
     "How can I improve my time management during exams?"],

    ["Exam Assistance",
     "What is the importance of previous year question papers?"],

    ["Exam Assistance",
     "How can I remember important concepts?"],

    ["Career Guidance",
     "What career opportunities are available for Computer Science students?"],

    ["Career Guidance",
     "What skills are required to become a software developer?"],

    ["Career Guidance",
     "How can I prepare for a technical interview?"],

    ["Career Guidance",
     "What is the scope of Artificial Intelligence?"]

]

queries_df = pd.DataFrame(
    queries_data,
    columns=["category", "question"]
)

queries_df.to_csv(
    DATASET_DIR / "user_queries.csv",
    index=False
)

print("user_queries.csv created successfully!")
print("Total user queries:", len(queries_df))


# ============================================================
# STEP 7: GENERATE CHATBOT RESPONSES FOR 20 QUERIES
# ============================================================

print("\n======================================")
print("       TESTING 20 USER QUERIES")
print("======================================")

results = []

for index, row in queries_df.iterrows():

    category = row["category"]
    question = row["question"]

    print(f"\nProcessing Question {index + 1}/20")
    print("Category:", category)
    print("Question:", question)

    answer = college_chatbot(category, question)

    results.append({

        "category": category,
        "question": question,
        "response": answer

    })

    print("Chatbot Response:", answer)


responses_df = pd.DataFrame(results)

responses_df.to_csv(
    DATASET_DIR / "chatbot_responses.csv",
    index=False
)

print("\nchatbot_responses.csv created successfully!")


# ============================================================
# STEP 8: ORIGINAL AND IMPROVED PROMPT COMPARISON
# ============================================================

print("\n======================================")
print("     PROMPT COMPARISON")
print("======================================")

# Original prompt

original_prompt = PromptTemplate.from_template(
    "Answer this student question: {question}"
)


# Improved prompt

improved_prompt = PromptTemplate.from_template("""
You are an experienced college academic assistant.

Instructions:

1. Use simple English.
2. Explain the concept step by step.
3. Include important points.
4. Give practical examples wherever possible.
5. Keep the answer organized and relevant.
6. Avoid unsupported information.

Student Question: {question}

Answer:
""")


# Create chains

original_chain = original_prompt | llm

improved_chain = improved_prompt | llm


comparison_question = "What is Artificial Intelligence?"


# Generate original response

original_response = original_chain.invoke({

    "question": comparison_question

})


# Generate improved response

improved_response = improved_chain.invoke({

    "question": comparison_question

})


print("\nOriginal Prompt Response:")
print(original_response)

print("\nImproved Prompt Response:")
print(improved_response)


# ============================================================
# STEP 9: SUMMARIZATION CHAIN
# ============================================================

print("\n======================================")
print("       SUMMARIZATION CHAIN")
print("======================================")


summary_prompt = PromptTemplate.from_template("""
You are a text summarization assistant.

Summarize the following text in simple English.

Include the important points and avoid unnecessary details.

Text:
{text}

Summary:
""")


summary_chain = summary_prompt | llm


summary_text = """
Artificial Intelligence is a branch of computer science
that develops machines capable of performing tasks
that normally require human intelligence.

It includes learning, reasoning, problem-solving
and decision-making.

AI is widely used in healthcare, education,
transportation and business.
"""


summary_result = summary_chain.invoke({

    "text": summary_text

})


print("\nOriginal Text:")
print(summary_text)

print("\nGenerated Summary:")
print(summary_result)


# ============================================================
# STEP 10: QUESTION ANSWERING CHAIN
# ============================================================

print("\n======================================")
print("       QUESTION ANSWERING CHAIN")
print("======================================")


qa_prompt = PromptTemplate.from_template("""
You are an educational question-answering assistant.

Answer the question using only the given context.

If the answer is not available in the context,
say that the information is not available.

Context:
{context}

Question:
{question}

Answer:
""")


qa_chain = qa_prompt | llm


qa_context = """
Python is a high-level programming language.

It is easy to learn and has a simple syntax.

Python is widely used in artificial intelligence,
machine learning, data science and web development.
"""


qa_question = "Where is Python commonly used?"


qa_result = qa_chain.invoke({

    "context": qa_context,
    "question": qa_question

})


print("\nContext:")
print(qa_context)

print("\nQuestion:")
print(qa_question)

print("\nAnswer:")
print(qa_result)


# ============================================================
# STEP 11: GENERATE chain_results.csv
# ============================================================

chain_data = [

    {
        "chain_name": "Original Prompt",
        "input": comparison_question,
        "output": original_response
    },

    {
        "chain_name": "Improved Prompt",
        "input": comparison_question,
        "output": improved_response
    },

    {
        "chain_name": "Summarization Chain",
        "input": summary_text,
        "output": summary_result
    },

    {
        "chain_name": "Question Answering Chain",
        "input": qa_question,
        "output": qa_result
    }

]


chain_df = pd.DataFrame(chain_data)

chain_df.to_csv(
    DATASET_DIR / "chain_results.csv",
    index=False
)

print("\nchain_results.csv created successfully!")


# ============================================================
# STEP 12: GENERATE JUPYTER NOTEBOOK
# ============================================================

print("\nGenerating Jupyter Notebook...")


notebook = nbf.v4.new_notebook()


notebook.cells = [

    nbf.v4.new_markdown_cell("""
# Week 10 – LangChain Basics

## Task Title
Building LLM Applications using LangChain Prompt Templates and Chains

## Objective

- Understand the fundamentals of LangChain.
- Create reusable prompt templates.
- Build simple LLM chains.
- Integrate the College Assistant Chatbot with LangChain.
- Prepare the application for future RAG integration.
"""),


    nbf.v4.new_markdown_cell("""
## 1. Import Required Libraries
"""),


    nbf.v4.new_code_cell("""
import pandas as pd
from pathlib import Path
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

llm = OllamaLLM(
    model="llama3.2",
    temperature=0.7
)

print("Libraries imported successfully!")
"""),


    nbf.v4.new_markdown_cell("""
## 2. Five Reusable Prompt Templates
"""),


    nbf.v4.new_code_cell("""
# Load prompt templates

BASE_DIR = Path.cwd()

if not (BASE_DIR / "dataset").exists():
    BASE_DIR = BASE_DIR.parent

DATASET_DIR = BASE_DIR / "dataset"

prompts_df = pd.read_csv(DATASET_DIR / "prompts.csv")

display(prompts_df)
"""),


    nbf.v4.new_markdown_cell("""
## 3. College Assistant Chatbot

The chatbot uses LangChain PromptTemplate
and Ollama Llama 3.2 to generate responses.
"""),


    nbf.v4.new_code_cell("""
queries_df = pd.read_csv(DATASET_DIR / "user_queries.csv")

responses_df = pd.read_csv(
    DATASET_DIR / "chatbot_responses.csv"
)

print("Total queries:", len(queries_df))

display(responses_df)
"""),


    nbf.v4.new_markdown_cell("""
## 4. Original and Improved Prompt Comparison
"""),


    nbf.v4.new_code_cell("""
chain_results = pd.read_csv(
    DATASET_DIR / "chain_results.csv"
)

comparison = chain_results[
    chain_results["chain_name"].isin(
        ["Original Prompt", "Improved Prompt"]
    )
]

display(comparison)
"""),


    nbf.v4.new_markdown_cell("""
## 5. Summarization Chain
"""),


    nbf.v4.new_code_cell("""
summary_result = chain_results[
    chain_results["chain_name"] == "Summarization Chain"
]

display(summary_result)
"""),


    nbf.v4.new_markdown_cell("""
## 6. Question Answering Chain
"""),


    nbf.v4.new_code_cell("""
qa_result = chain_results[
    chain_results["chain_name"] == "Question Answering Chain"
]

display(qa_result)
"""),


    nbf.v4.new_markdown_cell("""
## 7. Week 9 vs Week 10 Comparison

| Week 9 Chatbot | Week 10 LangChain Chatbot |
|---|---|
| Basic Python implementation | LangChain framework |
| Manual prompt handling | Reusable prompt templates |
| Direct model interaction | Modular LLM chains |
| Less modular workflow | Reusable components |
| Manual task organization | Multiple chains for different tasks |
"""),


    nbf.v4.new_markdown_cell("""
## 8. Observations

1. Five prompt templates were created.
2. The chatbot was tested with 20 user queries.
3. Improved prompts generated more structured responses.
4. Summarization chain summarized lengthy text.
5. Question answering chain answered using the given context.
6. All generated outputs were stored in CSV files.

## Conclusion

The College Assistant Chatbot was successfully developed
using LangChain and Ollama. Reusable prompt templates
and LLM chains were implemented for different tasks.
""")

]


notebook.metadata = {

    "kernelspec": {

        "display_name": "Python 3",
        "language": "python",
        "name": "python3"

    }

}


notebook_path = (
    NOTEBOOK_DIR / "Week10_LangChain_Basics.ipynb"
)


nbf.write(notebook, notebook_path)

print("Week10_LangChain_Basics.ipynb created successfully!")


# ============================================================
# STEP 13: GENERATE README.md
# ============================================================

readme_content = """
# Week 10 - LangChain Basics

## Project Title

Building LLM Applications using LangChain Prompt Templates and Chains.

## Objective

To develop a College Assistant Chatbot using LangChain,
reusable prompt templates and LLM chains.

## Technologies Used

- Python
- LangChain
- Ollama
- Llama 3.2
- Pandas
- Jupyter Notebook

## Features

1. College Assistant Chatbot.
2. Five reusable prompt templates.
3. Testing with 20 user queries.
4. Original and improved prompt comparison.
5. Text summarization chain.
6. Question answering chain.
7. Automatic CSV generation.
8. Jupyter Notebook generation.

## Project Structure

- dataset/: Stores all CSV files.
- notebook/: Contains the Jupyter Notebook.
- langchain_chatbot.py: Main Python application.
- README.md: Project documentation.
- requirements.txt: Required packages.

## Conclusion

The College Assistant Chatbot was developed using
LangChain and Ollama. The project demonstrates
reusable prompt templates and modular LLM chains.
"""

(BASE_DIR / "README.md").write_text(
    readme_content.strip() + "\n",
    encoding="utf-8"
)

print("README.md created successfully!")


# ============================================================
# STEP 14: GENERATE requirements.txt
# ============================================================

requirements = """
langchain
langchain-core
langchain-ollama
ollama
pandas
jupyter
nbformat
"""

(BASE_DIR / "requirements.txt").write_text(
    requirements.strip() + "\n",
    encoding="utf-8"
)

print("requirements.txt created successfully!")


# ============================================================
# STEP 15: DISPLAY FINAL PROJECT STRUCTURE
# ============================================================

print("\n")
print("==============================================")
print("       PROJECT COMPLETED SUCCESSFULLY")
print("==============================================")


def display_tree(folder, prefix=""):

    items = sorted(
        folder.iterdir(),
        key=lambda item: (item.is_file(), item.name.lower())
    )

    for index, item in enumerate(items):

        is_last = index == len(items) - 1

        connector = "└── " if is_last else "├── "

        print(prefix + connector + item.name)

        if item.is_dir():

            extension = "    " if is_last else "│   "

            display_tree(
                item,
                prefix + extension
            )


print("\n" + BASE_DIR.name + "/")

display_tree(BASE_DIR)

print("\nAll project files generated successfully!")

print("\nTotal chatbot queries processed:", len(results))

print("Total prompt templates:", len(templates))

print("\nYou can now open the generated Jupyter Notebook.")
