from dotenv import load_dotenv
load_dotenv()

from langchain_core import __version__ as core_version
from importlib.metadata import version
lg_version = version("langgraph")
from langchain_google_genai import ChatGoogleGenerativeAI


print(f"langchain-core version: {core_version}")
print(f"langgraph version: {lg_version}")


def main():
    # Test 1: Gemini
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0
    )

    response = llm.invoke("Say 'setup complete' in one word")
    print("Gemini Test 1:", response)

    # Test 2: Gemini
    response = llm.invoke("Say 'LangChain is working' in one word")
    print("Gemini Test 2:", response)


if __name__ == "__main__":
    main()