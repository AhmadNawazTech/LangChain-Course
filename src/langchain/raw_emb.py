import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

# response = client.models.generate_content(
#     model="gemini-3.5-flash-lite",
#     contents="What is the capital of France?",
#     config=types.GenerateContentConfig(
#         system_instruction="You are a helpful assistant."
#     ),
# )

response = client.models.embed_content(
    contents="Your text string goes here", model="gemini-embedding-001"
)
print(len(response.embeddings[0].values))
