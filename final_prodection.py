from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from typing import List

from dotenv import load_dotenv

load_dotenv()

def hybrid_retrieve(query, retrievers, weights, k=3, rrf_k=60):
    """Combine multiple retrievers using weighted Reciprocal Rank Fusion."""
    doc_scores = {} #page_content

    for retriever, weight in zip(retrievers, weights):
        results = retriever.invoke(query)
        for rank, doc in enumerate(results):
            key = doc.page_content
            rrf_score = weight * (1.0 / (rank + rrf_k))
            if key in doc_scores:
                doc_scores[key] = (doc_scores[key][0] + rrf_score, doc)
            else:
                doc_scores[key] = (rrf_score, doc)

    sorted_docs = sorted(doc_scores.values(), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in sorted_docs[:k]]



# Documetents with both semantic content and specific identifier
documents = [
    Document(
        page_content='Product SKU-7742X is our flagship router, It supports gigabit speed and advance QoS feature.',
        metadata={'type': 'prodoct'}
    ),
    Document(
        page_content='For network connectivity issues, First check the ethernet cable and router status lights.',
        metadata={'type': 'troubleshooting'}
    ),
    Document(
        page_content='Error code E_CONN_REFUSED indicates the server rejected the connection. Check firewall settings.',
        metadata={'type': 'error'}
    ),
    Document(
        page_content='The authentication process require valid credentials. Use OAuth2 for source API access.',
        metadata={'type': 'auth'}
    ),
    Document(
        page_content='Router configuration guide: Access the admin panel at 192.168.1.1 to modify settings.',
        metadata={'type': 'config'}
    ),
    Document(
        page_content='WCAG 2.1 compliance requires all images to have alt text and suuficiant color contrast.',
        metadata={'type': 'compliance'}
    ),
]


class HybridRetriever:
    """Production hybrid retriever with BM25 + vector search"""

    def __init__(self, documents: List[Document], bm25_weight: float = 0.5, k: int = 4):
        self.k = k
        self.bm25_weight = bm25_weight
        self.vector_weight = 1 - bm25_weight

        #Initializing embedding
        self.embedding  = GoogleGenerativeAIEmbeddings(model = "gemini-embedding-001")

        #create vector store and retriever
        self.vector_store = Chroma.from_documents(
            documents, self.embedding, collection_name="hybrid_search"
        )
        self.vector_retriever = self.vector_store.as_retriever(search_kwargs={"k": k})

        #create BM25 RETRIEVER
        self.bm25_retriever = BM25Retriever.from_documents(documents, k=k)

    def search (self, query: str) -> List[Document]:
        """Run hybrid search useing weighted RRF"""
        return hybrid_retrieve(
            query,
            retrievers=[self.bm25_retriever, self.vector_retriever],
            weights=[self.bm25_weight, self.vector_weight],
            k=self.k,
        )

    def add_documents(self, documents: List[Document]):
        """Add new document to both retriever"""
        #Add to vetor store
        self.vector_store.add_documents(documents)

        #Recreate BM25 (it does not support increamental adds)
        all_docs = self.vector_store.get()
        self.bm25_retriever = BM25Retriever.from_documents(
            [Document(page_content=doc) for doc in all_docs["documents"]] , k=self.k
        )


# Usage
retriever = HybridRetriever(documents, bm25_weight=0.5, k=3)

print("BM25 retriever ready")
print("Hybrid retriever ready")

queries = [
    "SKU-7742X specifications",
    "E_CONN_REFUSED error"
]

for query in queries:
    print("=" * 100)

    print(f"\nVECTOR - Query: \"{query}\"")
    vector_results = retriever.vector_retriever.invoke(query)
    for i, doc in enumerate(vector_results, 1):
        print(f"  {i}. {doc.page_content[:100]}")

    print(f"\nBM25 - Query: \"{query}\"")
    bm25_results = retriever.bm25_retriever.invoke(query)
    for i, doc in enumerate(bm25_results, 1):
        print(f"  {i}. {doc.page_content[:100]}")

    print(f"\nHYBRID - Query: \"{query}\"")
    hybrid_results = retriever.search(query)
    for i, doc in enumerate(hybrid_results, 1):
        print(f"  {i}. {doc.page_content[:100]}")

print("=" * 100)