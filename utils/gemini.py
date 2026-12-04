import os
import time

from dotenv import load_dotenv
from google import genai


load_dotenv()


api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "Gemini API Key not found. Check your .env file."
    )


client = genai.Client(api_key=api_key)


# Models are tried in this order. If one is overloaded (503), rate-limited (429)
# or no longer exists (404), the next one is used automatically.
# To change the list, add this line to your .env file (comma separated):
#   GEMINI_MODELS=gemini-2.5-flash,gemini-2.5-flash-lite
DEFAULT_MODELS = [
    "gemini-flash-latest",
    "gemini-flash-lite-latest",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash-lite",
]

MODELS = [
    m.strip()
    for m in os.getenv("GEMINI_MODELS", "").split(",")
    if m.strip()
] or DEFAULT_MODELS


def ask_gemini(question, context):

    prompt = f"""
You are an AI Document Assistant.

Answer the user's question ONLY using the information provided in the context.

You may combine information from different parts of the context to give a
complete answer. For summary or overview questions, summarise the main points
that appear in the context.

If the context contains only part of the answer, answer only that part.

If the answer is not available in the context, respond:
"I couldn't find information related to your question in the provided document."

Do not guess.
Do not make up information.
Keep your response clear, accurate, and easy to understand.

Context:
{context}

Question:
{question}
"""

    last_error = ""

    for model in MODELS:

        for attempt in range(2):

            try:

                response = client.models.generate_content(
                    model=model,
                    contents=prompt
                )

                if response.text:
                    return response.text

                last_error = "empty response"
                break

            except Exception as e:

                last_error = str(e)
                print(f"[Gemini] {model} failed (attempt {attempt + 1}): {last_error[:120]}")

                # Invalid / forbidden API key: no other model will work either.
                if ("API key" in last_error or "API_KEY" in last_error
                        or "PERMISSION_DENIED" in last_error or "403" in last_error):
                    return ("Gemini rejected the API key. Check GEMINI_API_KEY "
                            "in your .env file.")

                # Model name not available any more: go straight to the next one.
                if "404" in last_error or "NOT_FOUND" in last_error:
                    break

                temporary = any(
                    code in last_error
                    for code in ("429", "500", "503", "UNAVAILABLE",
                                 "RESOURCE_EXHAUSTED", "overloaded")
                )

                if temporary and attempt == 0:
                    time.sleep(2)
                    continue

                break

    if "429" in last_error or "RESOURCE_EXHAUSTED" in last_error:
        return ("The Gemini API rate limit or quota was reached on all models. "
                "Please wait a minute and ask again.")

    if "503" in last_error or "UNAVAILABLE" in last_error:
        return ("Google's Gemini service is very busy right now (all models "
                "tried). Nothing is wrong with your documents - please ask "
                "again in a minute.")

    return f"Could not get a response from Gemini: {last_error}"
