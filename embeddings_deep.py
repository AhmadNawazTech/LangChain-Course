from langchain_google_genai import GoogleGenerativeAIEmbeddings
import numpy as np
from dotenv import load_dotenv

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

# def basic_embeddings():
#     #single text
#     text = "What is machine learning?"
#     single_embedding = embeddings.embed_query(text)
#     print(f"Vector Dimensions: {len(single_embedding)}")
#     print(f"First 5 values: {single_embedding[:5]}")
#     print(f"Vector norm: {np.linalg.norm(single_embedding):.4f}")

def batch_embeddings():
    text = [
        "What is Machine Learning?",
        "Explain the concept of overfitting in ML.",
        "How does a neural network work?",
    ]
    batch_embeddings = embeddings.embed_documents(text)
    for i, emb in enumerate(batch_embeddings):
        print(f"Text: {i + 1} - Vector Dimentions: {len(emb)}")
        print(f"Text: {i + 1} - First 5 values: {emb[:5]}")
        print(f"Text: {i + 1} - Vector norm: {np.linalg.norm(emb):.4f}")

if __name__ == "__main__":
    # basic_embeddings()
    batch_embeddings()