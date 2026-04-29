# 🤖 Vector DB & LLM Integration Project

A powerful framework for integrating **Large Language Models (LLMs)** with **Vector Databases**. This project facilitates semantic search, retrieval-augmented generation (RAG), and complex data querying using modern transformer architectures.

---

## 🚀 Features

- 🧠 **LLM Support**: Integration with various transformer-based models.
- 🗄️ **Vector Database**: Efficient storage and retrieval of high-dimensional embeddings.
- 🔍 **Semantic Search**: Find information based on meaning rather than just keywords.
- 🛠️ **CLI Interface**: Robust command-line tool for managing the database and running queries.
- 📊 **SQL Integration**: Support for traditional relational data alongside vector embeddings.

---

## 📂 Project Structure

- `src/transformer.py`: Core logic for handling LLM embeddings and inference.
- `setup_db.py`: Script for initializing the vector and relational databases.
- `cli.py`: Command-line interface for interacting with the system.
- `database/`: SQL scripts and database management tools.
- `models/`: Directory for storing pre-trained model weights.

---

## ⚙️ Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Initialize Database
```bash
python setup_db.py
```

### 3. Run the CLI
```bash
python cli.py --query "How do I integrate a vector database?"
```

---

## 🛠️ Tech Stack
- **Language**: Python
- **AI/ML**: PyTorch, Transformers, Sentence-Transformers
- **Database**: SQLite / Vector Store (Chroma/FAISS)