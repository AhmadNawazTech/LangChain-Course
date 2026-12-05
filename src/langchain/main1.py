from dotenv import load_dotenv
load_dotenv()

from langchain_core import __version__ as core_version
from langgraph import __version__ as lg_version
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic


print(f"langchain-core version: {core_version}")
print(f"langgraph version: {lg_version}")


def main():
    #Testing openai
    llm = ChatGoogleGenerativeAI(model_name="", temprature=0)
    response = llm.invoke("Say 'setup complete' in one word")
    print(response)

    #Testing anthropic
    llm = ChatGoogleGenerativeAI(model_name="", temprature=0)
    response = llm.invoke("Say 'setup complete' in one word")
    print(response)

if __name__ == "__main__":
    main()