# LangChain Course 🚀

A hands-on learning repository documenting my journey into **LangChain and LLM application development** using Python.

This repository contains practical code examples, experiments, and implementations covering the core concepts of building AI-powered applications with LangChain and related tools.

## 📚 Topics Covered

- LangChain fundamentals
- Working with LLMs
- Google Gemini API integration
- Prompt engineering
- Document loading and processing
- Text embeddings and vector representations
- Vector databases
- Retrieval-Augmented Generation (RAG)
- LangChain components and workflows

*Topics will be added as I progress through the course.*

## 🛠️ Technologies & Tools

- **Python**
- **LangChain**
- **Google Gemini (GenAI)**
- **UV** – Python package and project manager
- **Git & GitHub**

## 📁 Project Structure

```text
Langchain-Course/
│
├── docs/                  # Learning documentation
├── src/
│   └── langchain/         # Practical code examples
│       ├── raw_emb.py     # Raw embedding experiments
│       └── ...
│
├── main.py                # Main Python entry point
├── pyproject.toml         # Project dependencies and configuration
├── uv.lock                # Locked dependency versions
├── .python-version        # Python version configuration
├── .gitignore
└── README.md
```

## ⚙️ Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/AhmadNawazTech/LangChain-Course.git
cd LangChain-Course
```

### 2. Install Dependencies

Make sure you have Python and UV installed.

```bash
uv sync
```

### 3. Configure Environment Variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
```

Get your API key from [Google AI Studio](https://aistudio.google.com/apikey).

**Important:** Never commit your `.env` file or expose your API key publicly.

### 4. Run Examples

Run individual Python files using UV:

```bash
uv run python src/langchain/raw_emb.py
```

## 🎯 Learning Goals

- Understand how LangChain works internally.
- Learn to integrate LLMs into Python applications.
- Work with embeddings and semantic search.
- Build practical RAG applications.
- Develop a strong foundation in AI application development.

## 📈 Progress

This repository is continuously updated as I learn and implement new concepts.

## 👨‍💻 Author

**Ahmad Nawaz**

- GitHub: [AhmadNawazTech](https://github.com/AhmadNawazTech)
- Portfolio: [ahmad-nawaz-portfolio.vercel.app](https://ahmad-nawaz-portfolio.vercel.app)

---

⭐ If you find this repository useful, feel free to explore and follow my learning journey!

⭐ If you find this repository useful, feel free to explore and follow my learning journey!