import os
from pinecone import Pinecone

# Ensure your environment variable is loaded (e.g., via python-dotenv)
# or hardcode the string directly as Pinecone(api_key="your_key") for a quick test
api_key = os.environ.get("PINECONE_API_KEY")

try:
    pc = Pinecone(api_key=api_key)
    # This triggers a lightweight metadata request to validate credentials
    indexes = pc.list_indexes()
    print("✅ Successfully reconnected to Pinecone!")
    print(f"Active indexes found: {len(indexes)}")
except Exception as e:
    print("❌ Connection failed. Please check your API key permissions.")
    print(f"Error details: {e}")
