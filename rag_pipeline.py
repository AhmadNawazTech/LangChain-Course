from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from pydantic import BaseModel, Field
from typing import List
from dotenv import load_dotenv

import tempfile

load_dotenv()

embedding_Model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

KNOWLEDGE_BASE = """
LangChain is a framework for developing applications powered by language models.

It was created by Harrison Chase.

LangChain is used to build AI applications such as chatbots, RAG systems,
AI agents, and applications that interact with external tools.

RAG stands for Retrieval-Augmented Generation. It retrieves relevant
information from a knowledge base and provides it to an LLM to generate
answers.

Embeddings convert text into numerical vectors.

ChromaDB is a vector database used to store and search embeddings.
"""


def create_kb():
    """Create a vector store from knowledge base."""

    # Split the knowledge base into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    doc = Document(
        page_content=KNOWLEDGE_BASE, metadata={"source": "langchain_knowledge_base.md"}
    )
    chunks = splitter.split_documents([doc])

    # Create a vector store from the chunks
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_Model,
        persist_directory=tempfile.mkdtemp(),
    )
    return vector_store


def demo_basic_rag():
    vector_store = create_kb()
    retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": 2}
    )
    llm = init_chat_model(
        model="gemini-3.5-flash-lite", 
        model_provider="google_genai",
        temperature=0.2)

    # RAG prompt template
    prompt = ChatPromptTemplate.from_template(
        """
            Answer the question based only on the following context:
            {context}
            Question: {question}
            Answer: 
            Make sure to answer in conincise manner. If you don't know. Just say, I don't know.
        """
    )

    # Format retrieved docs
    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    # RAG chain
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # Test the RAG chain
    questions = {
        "What is LangChain?",
        "Who created LangChain?",
        "What is LangGraph used for?",
    }

    print("Basic RAG Demo:\n")
    for q in questions:
        answer = rag_chain.invoke(q)
        print(f"Question: {q}")
        print(f"Answer: {answer}\n")


if __name__ == "__main__":
    demo_basic_rag()
