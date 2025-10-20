import chromadb
from groq import Groq
from dotenv import load_dotenv
import os

# --- Load environment variables ---
load_dotenv()

# --- CONFIG ---
CHROMA_PATH = r"chroma_db"
MODEL_NAME = "llama-3.3-70b-versatile"  # or "llama-3.1-8b-instant" if limited
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# --- Connect to ChromaDB ---
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name="LAW-IPC")

def ask(query: str) -> str:
    """
    Takes a user query (IPC section or law-related question),
    retrieves relevant context from ChromaDB,
    sends it to Groq LLM, and returns the legal response.
    """

    # Step 1: Query vector database
    results = collection.query(query_texts=[query], n_results=3)

    if not results["documents"] or not results["documents"][0]:
        return "⚠️ No relevant legal data found in database for that query."

    context_text = "\n\n".join(results["documents"][0])

    # Step 2: Build the prompt
    system_prompt = f"""
You are a professional Indian criminal lawyer.
The user has asked about an IPC Section or law.
Answer only using the information from the context below.
Provide:
1. Definition of the IPC section
2. Detailed explanation
3. A real or similar court case reference
4. Judicial parameters considered
5. Final outcome or sentence

Use concise, formal legal language.

Context:
{context_text}
"""

    # Step 3: Get model response
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"❌ API request error: {e}"


# Optional: Command-line interface for manual testing
if __name__ == "__main__":
    while True:
        user_query = input("\nWhat do you want to know about the IPC sections?\n\n")
        if user_query.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        print("\n📜 Legal Response:\n")
        print(ask(user_query))
