from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRtriver
from langchain_core.documents import Document

from dotenv import load_dotenv

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model = "gemini-embedding-001")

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
        page_content='Error code E_CON_REFUSED indicates the server rejected the connection. Check firewall settings.',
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

print(f'Loaded {len(documents)} documents')

vectorstore = Chroma.from_documents(
    documents,
    embeddings,
    collection_name='hybrid_test'
)

#Create vector retriever
vector_retriever = vectorstore.as_retriever(
    search_kwargs={'k': 3}  #Retrun top 3
)

print('vector retriever ready')

#BM25 works on a raw data
bm25_retriever = BM25Retriever.from_documents(
    documents,
    k=3  #Retrun top 3
)
print('BM25 retriever is ready')

#Combine with ensemble Retriever
ensemble_retriever = EnsembleRtriver(
    retrivers=[bm25_retriever, vector_retriever],
    weights=[0.5, 0.5] #Equal weight to both
)
print("Hybrid retriever is ready.")

def test_query(query, name, retriever):
    '''Test a query a show results'''
    results = retriever.invoke(query)
    print(f'\\n{name} - Query: \"{query}\"')
    for i, doc in enumerate(results[:3]):
        preview = doc.page_content[:80] + '...'
        print(f'{i + 1}. {preview}')
    return results


# Test queries designed to challenge vector search
test_queries = [
    'SKU-7742X specifications', # Exacr product coe
    'E-CONN-REFUSED error',     # Error code
    'How do I authenticate?',   # semantic question
    'WCAG compliance',          # acronym
    'router configuration',     # general semantic
]

for query in test_queries:
    print('=' * 60)

    vector_results = test_query(query, 'VECTOR', vector_retriever)

    bm25_results = test_query(query, 'BM25', bm25_retriever)
    
    hybrid_results = test_query(query, 'HYBRID', ensemble_retriever)