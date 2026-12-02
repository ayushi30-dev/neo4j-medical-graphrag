# 🏥 Clinical Drug Interaction GraphRAG (Neo4j + Ollama)

A local, zero-cost **Graph Retrieval-Augmented Generation (GraphRAG)** application built with **Neo4j AuraDB**, **Ollama**, and **Streamlit**. 

This project demonstrates how connecting a Large Language Model (LLM) to a Knowledge Graph solves multi-hop reasoning problems that standard Vector RAG misses. It ingests unstructured clinical notes, drug profiles, and patient records into a Neo4j Knowledge Graph and answers complex clinical safety questions—such as tracing indirect drug-enzyme-patient interactions across separate documents.

---

## 📂 Project Structure

```text
neo4j-medical-graphrag/
├── .venv/                     # Isolated Python virtual environment
├── data/                      # Unstructured clinical source documents
│   ├── drugs.txt              # Medication metabolism and enzyme inhibition profiles
│   ├── conditions.txt         # Medical conditions and clinical contraindications
│   └── patient_cases.txt      # Patient prescriptions and medical histories
├── .env                       # Environment variables (Neo4j AuraDB URI & credentials)
├── 1_build_graph.py           # Ingestion pipeline: extracts entities/edges & builds vector index in Neo4j
├── app.py                     # Interactive Streamlit web UI with query-specific subgraph visualization
└── README.md                  # Project documentation and setup guide
```

---

## 🛠️ Tools & Technologies Used

| Tool / Technology | Role & Usage in This Project |
| :--- | :--- |
| **Neo4j AuraDB Free** | **Cloud Native Graph Database:** Stores both the structured Knowledge Graph (Nodes like `Patient`, `Drug`, `Enzyme`, and Relationships like `PRESCRIBED`, `INHIBITS`) and the `chunk_vector_index` inside a single database, enabling instant multi-hop Cypher traversals. |
| **`neo4j-graphrag` (Python)** | **Core GraphRAG Framework:** Neo4j's official Python library. Provides `SimpleKGPipeline` to extract schema-guided graphs from unstructured text and `VectorCypherRetriever` to combine semantic vector search with Cypher graph traversal. |
| **Ollama** | **Local LLM & Embedding Runtime:** Runs open-source AI models locally on your machine with zero API costs. Exposes a local API server (`localhost:11434`) for both entity extraction and answer generation. |
| **`llama3.1:8b`** | **Local Large Language Model:** Used during ingestion to extract structured entities/relationships from text, and at runtime to synthesize grounded, hallucination-free clinical answers from retrieved graph paths. |
| **`nomic-embed-text`** | **Local Embedding Model:** Converts text chunks and user queries into 768-dimensional numerical vectors so Neo4j can perform cosine similarity searches to find entry-point chunks. |
| **Cypher** | **Graph Query Language:** Used in `VectorCypherRetriever` and Neo4j Aura Console to traverse 1-to-3 hops across connected nodes (`Patient -> Drug -> Enzyme <- Drug`) and isolate query-specific subgraphs. |
| **Streamlit & PyVis** | **Frontend UI & Graph Visualization:** `Streamlit` powers the interactive web dashboard (`app.py`), while `PyVis` renders an interactive, draggable node-and-edge diagram of the exact subgraph retrieved for each user query. |
| **`python-dotenv`** | **Configuration Management:** Securely loads Neo4j connection credentials from the local `.env` file without hardcoding sensitive passwords in source code. |

---

## ⚙️ Prerequisites & Environment Setup

### 1. Set Up Neo4j AuraDB Free
1. Sign up for a free account at [Neo4j AuraDB Free](https://neo4j.com/free-graph-database/) and create a new **AuraDB Free** instance.
2. Download and save the generated credentials `.txt` file immediately (the password is shown only once).
3. Wait until the instance status turns green (**Running**).

### 2. Install Ollama & Pull Local Models
1. Download and install Ollama from [ollama.com/download](https://ollama.com/download).
2. Open your terminal and pull the required LLM and embedding models:
   ```bash
   ollama pull llama3.1:8b
   ollama pull nomic-embed-text
   ```
3. Verify both models appear when running `ollama list`, and keep Ollama running in the background.

---

## 🚀 Step-by-Step Installation & Running Guide

### Step 1: Clone or Navigate to the Project Directory
```bash
cd neo4j-medical-graphrag
```

### Step 2: Create & Activate a Python Virtual Environment
*(Python 3.11 or 3.12 recommended)*
```bash
# Create virtual environment
python -m venv .venv

# Activate on Windows:
.venv\Scripts\activate

# Activate on Mac / Linux:
source .venv/bin/activate
```

### Step 3: Install Required Python Dependencies
```bash
pip install "neo4j-graphrag[ollama]" neo4j python-dotenv streamlit pyvis
```

### Step 4: Configure `.env` Credentials
Create a `.env` file in the root directory and add your Neo4j AuraDB instance credentials *(use `neo4j+ssc://` on Windows if local SSL verification blocks `neo4j+s://`)*:
```env
NEO4J_URI=neo4j+ssc://your-instance-id.databases.neo4j.io
NEO4J_USERNAME=your-aura-username
NEO4J_PASSWORD=your-aura-password
```

### Step 5: Build the Knowledge Graph & Vector Index (Run Once)
Execute the ingestion pipeline to read the documents in `data/`, extract entities and relationships via Ollama, and populate Neo4j AuraDB:
```bash
python 1_build_graph.py
```
Wait until you see: `✅ Knowledge Graph & Vector Index successfully created in Neo4j AuraDB!`

### Step 6: Launch the Interactive Web Application
Start the Streamlit dashboard:
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser, enter a multi-hop clinical question (e.g., *"Is it safe to prescribe Fluconazole to Rohan Verma (P-104)? Explain the full chain of risks."*), and inspect both the generated answer and the traversed subgraph.

---

## 🔍 Inspecting the Graph Directly in Neo4j Aura

Open your instance's **Query** tab in the [Neo4j Aura Console](https://console.neo4j.io/) and run the following Cypher queries to explore your graph visually:

* **View the full extracted Knowledge Graph:**
  ```cypher
  MATCH (n)-[r]->(m) RETURN n, r, m LIMIT 50
  ```
* **Trace multi-hop clinical paths (1 to 3 hops) from any Patient:**
  ```cypher
  MATCH (p:Patient)-[r*1..3]-(risk) RETURN p, r, risk
  ```
* **Isolate only the subgraph connecting a specific Patient and Drug:**
  ```cypher
  MATCH (p:Patient) WHERE p.name CONTAINS "Rohan" OR p.id CONTAINS "P-104"
  MATCH (d:Drug) WHERE d.name CONTAINS "Fluconazole"
  MATCH path = (p)-[*1..4]-(d)
  WHERE ALL(rel IN relationships(path) WHERE type(rel) <> 'FROM_CHUNK')
  RETURN path
  ```