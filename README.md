# 🧑‍💻 DSA Tutor Chatbot

An intelligent **Data Structures & Algorithms (DSA) tutoring chatbot** built using **Retrieval-Augmented Generation (RAG)**, **ChromaDB**, **Sentence Transformers**, **Mem0**, and an LLM served through **Groq**.

The chatbot is designed to answer DSA questions using a curated knowledge base rather than relying only on the LLM's internal knowledge. It also supports conversation history, long-term user memory, topic comparisons, follow-up questions, and user authentication.

## 🚀 Live Demo

**Hugging Face Space:**  
https://huggingface.co/spaces/anris05/chatbot

---

## ✨ Features

- 📚 **DSA-focused tutoring** — answers questions related to Data Structures and Algorithms.
- 🔎 **Retrieval-Augmented Generation (RAG)** — retrieves relevant information from a curated DSA knowledge base before generating an answer.
- 🧠 **Semantic search** — uses `all-MiniLM-L6-v2` embeddings with ChromaDB.
- 🤖 **LLM-powered responses** — uses `llama-3.3-70b-versatile` through the Groq API in the deployed configuration.
- 🧭 **Agent-based routing** — classifies questions into:
  - Single-topic questions
  - Comparisons
  - Follow-up questions
  - Out-of-scope questions
- ⚖️ **Topic comparison** — supports questions such as "BFS vs DFS" and retrieves context for both topics.
- 💬 **Conversation-aware follow-ups** — understands questions such as "explain that again" using recent conversation history.
- 🧩 **Long-term memory** — Mem0 stores relevant user preferences and recurring information.
- 🔐 **Authentication** — users can create accounts and log in.
- 🗂️ **Persistent chat history** — authenticated users can access previous sessions.
- 👤 **Anonymous mode** — users can chat without logging in, with no persistent server-side chat history.
- 📈 **Evaluation module** — includes a question set and evaluation/reporting utilities.
- 🛡️ **Hallucination reduction** — when retrieved context is insufficient, the chatbot is instructed to say so instead of inventing information.

---

## 🏗️ Architecture

```text
                         ┌──────────────────────┐
                         │      User / UI       │
                         │    Gradio Interface  │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │   Agent Router       │
                         │                      │
                         │ • Single Topic       │
                         │ • Comparison         │
                         │ • Follow-up          │
                         │ • Out of Scope       │
                         └──────────┬───────────┘
                                    │
                         ┌──────────┴───────────┐
                         ▼                      ▼
                ┌─────────────────┐    ┌─────────────────┐
                │   RAG Pipeline  │    │ Conversation /  │
                │                 │    │ User Memory     │
                │ Sentence       │    │                 │
                │ Transformers   │    │ SQLite          │
                │       ↓        │    │       +         │
                │   ChromaDB     │    │     Mem0        │
                └────────┬────────┘    └────────┬────────┘
                         │                      │
                         └──────────┬───────────┘
                                    ▼
                         ┌──────────────────────┐
                         │   Prompt Builder     │
                         │                      │
                         │ Retrieved Context    │
                         │ + Memory             │
                         │ + History            │
                         │ + User Question      │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │       Groq LLM       │
                         │ llama-3.3-70b-       │
                         │ versatile            │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │      Response        │
                         └──────────────────────┘
```

---

## 🔄 How the RAG Pipeline Works

The chatbot follows this general flow:

1. The user submits a DSA question.
2. The **agent router** determines the type of question.
3. For topic-based questions, the query is converted into an embedding using:
   `sentence-transformers/all-MiniLM-L6-v2`
4. ChromaDB performs semantic similarity search over the DSA knowledge base.
5. Relevant chunks are retrieved and filtered using a similarity threshold.
6. Relevant conversation history and Mem0 context are added when available.
7. A route-specific prompt is constructed.
8. The prompt is sent to the configured LLM provider.
9. The generated response is returned to the user.
10. For authenticated users, the conversation is stored in SQLite and relevant interaction information can be stored in Mem0.

### Knowledge-base chunking

Knowledge-base files are divided using semantic sections rather than arbitrary character windows:

- `DEFINITION`
- `TIME_COMPLEXITY`
- `SPACE_COMPLEXITY`
- `USE_WHEN`
- `EXAMPLE`

Each chunk also contains metadata such as topic, category, difficulty, source file, and prerequisites.

---

## 🧠 Agent Routing

The router is intentionally separated from retrieval.

### 1. Single Topic

Example:

> Explain Merge Sort.

The router identifies the topic and retrieves the relevant Merge Sort chunks.

### 2. Comparison

Example:

> What is the difference between BFS and DFS?

The router identifies both topics and retrieves context for each topic separately so the LLM can compare them.

### 3. Follow-up

Example:

> Can you explain that again?

The router uses recent conversation history to determine what "that" refers to and can perform additional retrieval if necessary.

### 4. Out of Scope

Example:

> Who won the World Cup?

The chatbot identifies that the question is outside the DSA scope and responds accordingly.

---

## 🧰 Tech Stack

| Component | Technology |
|---|---|
| Frontend / UI | Gradio |
| Backend | Flask |
| LLM | Llama 3.3 70B Versatile via Groq |
| RAG Vector Database | ChromaDB |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Long-term Memory | Mem0 |
| Application Database | SQLite + Flask-SQLAlchemy |
| Authentication | Flask-based authentication |
| Language | Python |
| Deployment | Hugging Face Spaces |

---

## 📁 Project Structure

```text
.
├── agents/
│   ├── comparison.py
│   ├── followup.py
│   ├── intent_classifier.py
│   ├── router.py
│   └── topic_categories.py
│
├── auth/
│   ├── db.py
│   ├── models.py
│   └── routes.py
│
├── database/
│   └── app.db
│
├── evaluation/
│   ├── evaluate.py
│   ├── questions.json
│   └── last_report.json
│
├── history/
│   ├── models.py
│   ├── service.py
│   └── session_manager.py
│
├── llm/
│   ├── generate.py
│   ├── groq_provider.py
│   ├── local_provider.py
│   ├── prompts.py
│   └── provider.py
│
├── memory/
│   ├── mem0_client.py
│   └── mem0_store/
│
├── rag/
│   ├── build_index.py
│   ├── generate.py
│   ├── retriever.py
│   ├── knowledge_base/
│   └── chroma_db/
│
├── ui/
│   ├── callbacks.py
│   ├── layout.py
│   └── styles.css
│
├── app.py
├── chat_routes.py
├── chat_service.py
├── config.py
└── requirements.txt
```

---

## ⚙️ Local Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <project-directory>
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
SECRET_KEY=your-secret-key

LLM_PROVIDER=groq
GROQ_API_KEY=your-groq-api-key
GROQ_MODEL_NAME=llama-3.3-70b-versatile

USE_MEM0=True

INITIAL_RETRIEVAL_K=15
TOP_K=5
SIMILARITY_THRESHOLD=0.45

MAX_RECENT_HISTORY_MESSAGES=6
```

Do **not** commit API keys or other secrets to GitHub.

### 5. Build / rebuild the ChromaDB index

If the knowledge base or metadata is changed:

```bash
python -m rag.build_index
```

This reads the files from:

```text
rag/knowledge_base/
```

and stores their embeddings in the persistent ChromaDB collection.

### 6. Run the application

```bash
python app.py
```

The Gradio interface is served on port `7860`.

The Flask API runs internally on port `5000`.

---

## 📚 Knowledge Base

The chatbot's knowledge base contains structured DSA topics covering areas such as:

- Searching
- Sorting
- Arrays
- Linked Lists
- Stacks and Queues
- Trees
- Graphs
- Dynamic Programming
- Greedy Algorithms
- Hashing
- Recursion
- Backtracking
- Bit Manipulation

Knowledge-base entries follow a consistent structure so that retrieval can target specific sections such as definitions, complexity, use cases, and examples.

The project also includes a generation utility for creating knowledge-base entries through an LLM. Generated content should be reviewed before being indexed.

---

## 🧪 Evaluation

The `evaluation/` directory contains:

```text
evaluation/
├── questions.json
├── evaluate.py
└── last_report.json
```

The evaluation pipeline can be used to test the chatbot against a predefined set of DSA questions and record evaluation results.

---

## 🔐 Privacy and Data Handling

- Anonymous users can use the chatbot without creating an account.
- Anonymous conversation history is maintained client-side during the active interaction and is not persisted as a server-side chat session.
- Authenticated users have persistent chat sessions stored using SQLite.
- Mem0 is used for relevant long-term conversational memory.
- API keys should be supplied through environment variables rather than stored in source code.

For a public deployment, additional production hardening should be considered for authentication, database persistence, secret management, rate limiting, and user-data lifecycle management.

---

## ⚠️ Limitations

- The chatbot is intentionally focused on **DSA topics**.
- It is not intended to be a general-purpose conversational assistant.
- Answer quality depends on the coverage and quality of the knowledge base.
- The deployed configuration depends on the availability and limits of the Groq API.
- Local Mistral inference is implemented as an alternative provider but may require substantially more compute than a CPU-only machine can comfortably provide.
- SQLite is convenient for development and small deployments but is not ideal for high-concurrency production workloads.
- Persistent local files/vector stores on hosted environments may require external storage depending on the deployment configuration.

---

## 🔮 Future Improvements

- Add more DSA topics and richer examples.
- Add code execution for algorithm implementations.
- Improve evaluation with retrieval metrics such as Recall@K and MRR.
- Add answer-quality evaluation using automated LLM judges.
- Add source/chunk citations in responses.
- Introduce streaming responses consistently across the UI.
- Add PostgreSQL or another production database for scalable deployments.
- Add stronger account/session security.
- Add multilingual DSA tutoring.
- Add visualizations for algorithms and data structures.
- Improve intent classification with a lightweight learned classifier or LLM-assisted routing.

---

## 👤 Author

Developed as a project exploring:

**RAG + LLMs + Semantic Search + Agent Routing + Conversational Memory**

---

## 📌 Project Goal

The goal of this project is to build a DSA tutor that does more than simply send a question to an LLM.

It combines:

```text
Knowledge Retrieval
        +
Intent / Agent Routing
        +
Conversation History
        +
Long-Term Memory
        +
LLM Generation
        =
Context-Aware DSA Tutor
```

This architecture helps keep responses grounded in a dedicated DSA knowledge base while allowing the chatbot to maintain conversational context and adapt to the user's interaction history.
