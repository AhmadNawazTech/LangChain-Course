"""
    Text splitter and chunking stratigies
    Oprimizing documents chunks for RAG 
"""

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter,
    MarkdownHeaderTextSplitter,
    Language
)
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

#Sample text
SAMPLE_TEXT= """
    
# Machine Learning

Machine Learning (ML) is a branch of Artificial Intelligence (AI) that enables computers to learn from data and make predictions without being explicitly programmed.

## Types of Machine Learning

1. Supervised Learning: Trains models using labeled data. Examples include spam detection and house price prediction. Algorithms include Linear Regression and Decision Trees.

2. Unsupervised Learning: Uses unlabeled data to discover hidden patterns. Examples include customer segmentation and clustering. Algorithm: K-Means.

3. Semi-Supervised Learning: Uses a small amount of labeled data and a large amount of unlabeled data. Example: Image classification.

4. Reinforcement Learning: An agent learns through rewards and penalties by interacting with an environment. Examples include robotics and game-playing AI.

## AI vs ML

AI is the broader field of creating intelligent machines. ML is a subset of AI that enables machines to learn from data.

"""

def recursive_splitter():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_text(SAMPLE_TEXT)

    print(f"Original Length: {len(SAMPLE_TEXT)} chars")
    print(f"Number of chunks: {len(chunks)} chars")
    print(f"Chunk size: {[len(c) for c in chunks]}")
    print(f"\nFirst chunks preview:\n {chunks[0][:200]} ...")

def overlap_importance():
    text = "The quick brown fox jumps over the lazy dog. " * 10  #Repeated text

    #without overlap
    no_overlap = RecursiveCharacterTextSplitter(chunk_size=50,
                                                chunk_overlap=0)

    #with overlap
    with_overlap = RecursiveCharacterTextSplitter(chunk_size=50,
                                                    chunk_overlap=20)

    chunks_no_overlap = no_overlap.split_text(text)
    chunks_with_overlap = with_overlap.split_text(text)

    print("Without overlap")
    print(f" Chunk1 end:...{chunks_no_overlap[0][-20:]}")
    print(f" Chunk2 start:...{chunks_no_overlap[1][:20]}")

    print("With overlap")
    print(f" Chunk1 end:...{chunks_with_overlap[0][-20:]}")
    print(f" Chunk2 start:...{chunks_with_overlap[1][:20]}...")

if __name__ == "__main__":
    print("=== Recursive Charactor Text Splitter ===")
    # recursive_splitter()
    overlap_importance()