import os
import tempfile
from pathlib import Path
from langchain_community.document_loaders import (TextLoader, PyPDFLoader)

from dotenv import load_dotenv

load_dotenv()

def load_text_file():
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as temp_file:
        temp_file.write(b"Hello! This is sample text file.\nThis file is used to demonstrate the text loader.")
        temp_file_path = temp_file.name

    try:
        #Load the text file using loader.
        loader = TextLoader(temp_file_path)
        documents = loader.load()


        print(f"Loaded: {len(documents)} document(s)")
        print(f"Content Preview: {documents[0].page_content[:100]}...")
        print(f"Metadata: {documents[0].metadata}")

        # #Print the loaded document
        # for doc in documents:
        #     print("Document Content:")
        #     print(doc)
        #     print(doc.page_content)

    finally:
        #Cleanup the temperary file
        os.remove(temp_file_path)


def pdf_loader(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    print(f"Loaded: {len(documents)} document(s) from PDF")
    for i, doc in enumerate(documents):
        print(f"Documents {i+1} Content Preview: {doc.page_content[:100]}")
        print(f"Metadata: {doc.metadata}")


if __name__ == "__main__":
    # load_text_file()
    pdf_loader("./docs/langchain_demo.pdf")