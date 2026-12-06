
import os
from dotenv import load_dotenv
from google import genai

print("Loading API key...", flush=True)

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)

print("Sending request to Gemini...", flush=True)

response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents="Say hello in one sentence."
)

print("Gemini response:", flush=True)
print(response.text, flush=True)

