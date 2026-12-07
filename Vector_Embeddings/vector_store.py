"""
Week 11 - Vector Embeddings with ChromaDB
Run: python vector_store.py

This script creates the project folders and files, generates embeddings with
Sentence Transformers, stores them in ChromaDB, performs 10 semantic searches,
compares them with TF-IDF keyword search, and saves the results.
"""
from pathlib import Path
import csv
import json

import chromadb
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "dataset" / "documents"
DATASET_DIR = ROOT / "dataset"
DB_DIR = ROOT / "chroma_db"
NOTEBOOK_DIR = ROOT / "notebook"
MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "education_knowledge_base"

DOCUMENTS = [
    ("document1", "Active Learning in the Classroom", "Teaching Methods",
     "Active learning is a teaching approach that asks students to participate in the learning process. Instead of only listening to lectures, students discuss ideas, solve problems, work in groups, and explain concepts. Activities such as quizzes, debates, peer instruction, and case studies can improve engagement. Teachers should connect activities to clear learning outcomes and provide feedback. Active learning can help students remember information and apply knowledge in new situations."),
    ("document2", "Benefits of Digital Learning", "Educational Technology",
     "Digital learning uses computers, tablets, learning platforms, and online resources to support education. Students can access lessons, videos, quizzes, and course materials from different locations. Digital tools can support self-paced learning and provide quick feedback. Successful digital learning requires reliable internet access, accessible content, teacher guidance, and clear rules for online participation. Technology should support learning goals rather than replace effective teaching."),
    ("document3", "Formative Assessment Strategies", "Assessment",
     "Formative assessment is the process of checking student understanding during a lesson or unit. Teachers can use exit tickets, short quizzes, classroom questions, concept maps, and peer feedback. The information helps teachers identify misunderstandings and adjust instruction before final examinations. Useful feedback is specific, timely, and focused on improvement. Students should understand what they have learned and what they need to practise next."),
    ("document4", "Inclusive Education Practices", "Inclusive Education",
     "Inclusive education aims to ensure that every learner can participate meaningfully in school. Teachers can provide materials in different formats, use clear instructions, offer flexible ways to demonstrate learning, and arrange supportive classroom environments. Reasonable accommodations may include extra time, captions, accessible documents, or assistive technology. Respectful communication and cooperation with families help schools respond to different learning needs."),
    ("document5", "Student Motivation and Goal Setting", "Student Development",
     "Student motivation can be supported by meaningful goals, a sense of progress, and a positive learning environment. Specific and realistic goals help learners decide what to do and measure improvement. Breaking a large assignment into smaller tasks can make it easier to begin. Teachers can encourage motivation through useful feedback, choice, recognition of effort, and connections between lessons and real-life interests."),
    ("document6", "Time Management for Students", "Study Skills",
     "Time management helps students balance classes, assignments, revision, and personal activities. A weekly timetable can make deadlines visible and reserve time for important tasks. Students should prioritise work, divide large projects into smaller steps, and include short breaks. Reviewing the plan regularly helps students respond when schedules change. Avoiding distractions during focused study periods can improve the quality of learning."),
    ("document7", "Collaborative Learning and Group Work", "Teaching Methods",
     "Collaborative learning occurs when students work together toward a shared learning goal. Effective group work needs a clear task, appropriate group size, agreed roles, and individual accountability. Students can explain their reasoning, compare perspectives, and practise communication. Teachers should monitor participation so that each learner contributes. Reflection after the activity helps students identify what the group did well and what could improve."),
    ("document8", "Academic Integrity and Plagiarism", "Academic Skills",
     "Academic integrity means completing learning and research honestly and acknowledging the work of others. Plagiarism occurs when someone presents another person's words, ideas, or work as their own without proper acknowledgement. Students can avoid plagiarism by taking careful notes, using quotation marks for exact words, paraphrasing genuinely, and citing sources in the required style. Teachers should explain citation expectations and responsible use of digital tools."),
    ("document9", "Effective Revision and Memory", "Study Skills",
     "Effective revision uses repeated practice over time rather than relying only on last-minute study. Spaced practice means reviewing information across several sessions. Retrieval practice asks learners to recall ideas without looking at notes, for example with flashcards or practice questions. Mixing related problem types can strengthen understanding. Sleep, breaks, and a distraction-reduced study space also support memory and concentration."),
    ("document10", "Using Learning Analytics Responsibly", "Educational Technology",
     "Learning analytics uses educational data, such as quiz results and course activity, to understand learning progress. Teachers may use patterns in the data to identify learners who need support and evaluate course materials. Data should be accurate, relevant, protected, and interpreted carefully. A low score does not explain every reason a student is struggling. Institutions should be transparent about data collection and limit access to authorised people.")
]

QUERIES = [
    "How can teachers make students participate during lessons?",
    "What are the advantages of online learning platforms?",
    "How can a teacher check understanding before the final exam?",
    "What can schools do to support learners with different needs?",
    "How can learners stay motivated and achieve their targets?",
    "How should I plan my study time and assignment deadlines?",
    "What makes student group projects successful?",
    "How can students avoid copying someone else's work?",
    "Which study techniques help information stay in memory?",
    "How can schools use student performance data safely?"
]

def create_project_files():
    for folder in (DOCS_DIR, DATASET_DIR, DB_DIR, NOTEBOOK_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    for doc_id, title, category, content in DOCUMENTS:
        (DOCS_DIR / f"{doc_id}.txt").write_text(
            f"Title: {title}\nCategory: {category}\n\n{content}\n",
            encoding="utf-8"
        )

    with (DATASET_DIR / "queries.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "query"])
        for i, query in enumerate(QUERIES, start=1):
            writer.writerow([f"query{i}", query])

def create_notebook():
    """Create a simple companion notebook after the pipeline has run."""
    try:
        import nbformat as nbf
        nb = nbf.v4.new_notebook()
        nb.cells = [
            nbf.v4.new_markdown_cell(
                "# Week 11 - Vector Embeddings with ChromaDB\n"
                "This notebook reviews the files created by `vector_store.py`.\n\n"
                "Run `python vector_store.py` in the terminal first."
            ),
            nbf.v4.new_code_cell(
                "from pathlib import Path\nimport pandas as pd\nimport numpy as np\n\n"
                "ROOT = Path.cwd()\n"
                "if not (ROOT / 'dataset').exists() and (ROOT.parent / 'dataset').exists():\n"
                "    ROOT = ROOT.parent\n"
                "results = pd.read_csv(ROOT / 'dataset' / 'retrieved_results.csv')\n"
                "embeddings = np.load(ROOT / 'dataset' / 'embeddings.npy')\n"
                "print('Embedding matrix shape:', embeddings.shape)\n"
                "results.head(10)"
            ),
            nbf.v4.new_markdown_cell(
                "## Compare retrieval methods\n"
                "`semantic` results come from ChromaDB vector similarity. "
                "`keyword` results come from TF-IDF keyword matching."
            ),
            nbf.v4.new_code_cell(
                "for method in ['semantic', 'keyword']:\n"
                "    print('\\n', method.upper())\n"
                "    display(results[results['method'] == method].head(10))"
            ),
            nbf.v4.new_code_cell(
                "summary = results.groupby('method').size().rename('number_of_results')\n"
                "summary"
            )
        ]
        nbf.write(nb, NOTEBOOK_DIR / "Week11_Vector_Embeddings.ipynb")
    except ImportError:
        print("Notebook was not generated because nbformat is missing. Install requirements.txt and run again.")

def main():
    print("Creating Week 11 project folders and 10 education documents...")
    create_project_files()

    print(f"Loading Sentence Transformer model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    ids = [item[0] for item in DOCUMENTS]
    titles = [item[1] for item in DOCUMENTS]
    categories = [item[2] for item in DOCUMENTS]
    contents = [item[3] for item in DOCUMENTS]
    sources = [f"dataset/documents/{doc_id}.txt" for doc_id in ids]

    print("Generating document embeddings...")
    embeddings = model.encode(contents, convert_to_numpy=True, normalize_embeddings=True)
    np.save(DATASET_DIR / "embeddings.npy", embeddings)

    print("Saving embeddings and metadata in ChromaDB...")
    client = chromadb.PersistentClient(path=str(DB_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "Week 11 education documents"}
    )
    metadatas = [
        {"title": title, "category": category, "source": source}
        for title, category, source in zip(titles, categories, sources)
    ]
    collection.add(
        ids=ids,
        documents=contents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    print("Running Top-5 semantic and keyword searches for each query...")
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(contents)
    output_rows = []

    for query_id, query in enumerate(QUERIES, start=1):
        query_embedding = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        semantic = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=5,
            include=["documents", "metadatas", "distances"]
        )
        for rank, (doc_id, doc_text, metadata, distance) in enumerate(zip(
            semantic["ids"][0],
            semantic["documents"][0],
            semantic["metadatas"][0],
            semantic["distances"][0]
        ), start=1):
            output_rows.append({
                "query_id": f"query{query_id}", "query": query, "method": "semantic",
                "rank": rank, "document_id": doc_id, "title": metadata["title"],
                "category": metadata["category"], "source": metadata["source"],
                "score_or_distance": float(distance), "document_text": doc_text
            })

        query_vector = vectorizer.transform([query])
        scores = cosine_similarity(query_vector, tfidf_matrix).ravel()
        top_indices = np.argsort(scores)[::-1][:5]
        for rank, idx in enumerate(top_indices, start=1):
            output_rows.append({
                "query_id": f"query{query_id}", "query": query, "method": "keyword",
                "rank": rank, "document_id": ids[idx], "title": titles[idx],
                "category": categories[idx], "source": sources[idx],
                "score_or_distance": float(scores[idx]), "document_text": contents[idx]
            })

    results_path = DATASET_DIR / "retrieved_results.csv"
    pd.DataFrame(output_rows).to_csv(results_path, index=False, encoding="utf-8")
    create_notebook()

    print("\nSUCCESS! Week 11 task files are ready.")
    print(f"Documents: {DOCS_DIR}")
    print(f"Embeddings: {DATASET_DIR / 'embeddings.npy'}")
    print(f"ChromaDB: {DB_DIR}")
    print(f"Search results: {results_path}")
    print(f"Notebook: {NOTEBOOK_DIR / 'Week11_Vector_Embeddings.ipynb'}")
    print("\nOpen retrieved_results.csv to compare semantic and keyword results.")

if __name__ == "__main__":
    main()
