# LangChain Knowledge Base

## 1. What is LangChain?

LangChain is an open-source framework designed to help developers build applications powered by Large Language Models (LLMs).

It provides tools and integrations for connecting language models with external data sources, APIs, databases, and other components.

## 2. Who Created LangChain?

LangChain was created by Harrison Chase. The project was initially released in October 2022.

## 3. What is LangChain Used For?

LangChain is used for building:
- AI-powered chatbots
- Retrieval-Augmented Generation (RAG) applications
- AI agents
- Question-answering systems
- Document analysis applications
- LLM-powered workflows

## 4. What are Large Language Models (LLMs)?

Large Language Models are AI models trained on large amounts of text data to understand and generate human language.

Examples include:
- Google Gemini
- OpenAI GPT
- Anthropic Claude
- Meta Llama

## 5. What is RAG?

Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval with language generation.

It allows an LLM to retrieve relevant information from an external knowledge base before generating an answer.

### How RAG Works

1. Documents are loaded into the application.
2. Documents are split into smaller chunks.
3. An embedding model converts chunks into numerical vectors.
4. Vectors are stored in a vector database.
5. A user submits a question.
6. Relevant chunks are retrieved using similarity search.
7. The retrieved context is passed to an LLM.
8. The LLM generates an answer based on the retrieved information.

## 6. What are Embeddings?

Embeddings are numerical representations of text, such as words, sentences, or documents.

They represent semantic meaning in vector form, allowing applications to compare text based on meaning rather than exact keyword matches.

## 7. What is a Vector Database?

A vector database stores and searches numerical vectors called embeddings.

It helps applications retrieve information that is semantically similar to a user's query.

Examples include:
- ChromaDB
- FAISS
- Pinecone
- Weaviate

## 8. What is ChromaDB?

ChromaDB is an open-source vector database designed for AI applications.

It stores embeddings and associated documents and supports similarity search.

It can be used in RAG applications to retrieve relevant document chunks.

## 9. What is a Retriever?

A retriever is a component that searches a collection of documents and returns the most relevant results for a given query.

In LangChain, a vector store can be converted into a retriever using `as_retriever()`.

## 10. What is a Prompt Template?

A prompt template is a reusable structure for creating prompts dynamically.

In LangChain, `ChatPromptTemplate` allows developers to define prompts containing variables that can be filled with user input and retrieved context.