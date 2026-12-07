


import os
import time
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Google API key not found!")

client = genai.Client(api_key=api_key)

MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash"
]


def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:
        return "The uploaded document does not contain this information."

    context = "\n\n".join(
        chunk.page_content for chunk in retrieved_chunks
    )

    prompt = f"""
You are a document-based question-answering assistant.

STRICT RULES:
1. Answer ONLY using the provided document context.
2. Do not use general knowledge.
3. Do not guess or invent information.
4. If the answer is not available in the context, respond exactly:
"The uploaded document does not contain this information."

Document Context:
{context}

User Question:
{question}

Answer:
"""

    for model in MODELS:

        for attempt in range(2):

            try:
                print(f"Trying model: {model}")

                response = client.models.generate_content(
                    model=model,
                    contents=prompt
                )

                if response.text:
                    print(f"Successful model: {model}")
                    return response.text

            except Exception as error:

                print(f"{model} failed: {error}")

                if attempt == 0:
                    time.sleep(2)

    return "Sorry, Gemini is temporarily unavailable. Please try again later."
