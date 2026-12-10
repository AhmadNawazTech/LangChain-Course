import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langsmith import traceable
from langsmith.run_trees import RunTree
from dotenv import load_dotenv


load_dotenv()

#Enable tracing
os.environ["LANGSMITH_TRACING"] = "true"

@traceable(name="basic_chaining")
def demo_basic_tracing():
    """Basic langsmith tracing"""

    llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            temperature=0
        )

    prompt = ChatPromptTemplate.from_template(
        "Explain {topic} in one sentence."
    )

    chain = prompt | llm | StrOutputParser()

    print("Basic Tracing Demo:\n")
    print("Running chain with Langsmith tracing enabled...")

    result = chain.invoke({"topic": "machine learning"})

    print(f"Result: {result}")
    print("Chech Langsmith deashboar for trace details.")



@traceable(name="names_runs_demo", tags=["production", "summarization"])
def demo_named_runs():
    """Name your run for easiar identification"""

    llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            temperature=0
        )

    prompt = ChatPromptTemplate.from_template(
        "Summarize {text}."
    )

    chain = prompt | llm | StrOutputParser()

    print("\nNamed runs Demo:\n")

    result = chain.invoke({"text": "LangSmith provide observability for LLM application."})

    print(f"Result: {result}")
    print("Run tagged with 'production', 'summarization'.")

@traceable(name="trace_with_metadata_demo", tags=[""])
def demo_trac_with_metadata(user_id: str, request_type: str):
    """Add metadata to traces filtering"""

    llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            temperature=0
        )

    #Metadta is automatically captured
    result = llm.invoke(f"Hello from user {user_id}")

    return result.content

if __name__ == "__main__":
    demo_basic_tracing()
    demo_named_runs()
    demo_trac_with_metadata(user_id="user_123", request_type="greeting")