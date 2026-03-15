import os

from dotenv import load_dotenv

# Load .env file if it exists (for local development)
load_dotenv()

# Access environment variables with defaults
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:8b")
LLM_API_KEY = os.getenv("LLM_API_KEY")  # None if not set
PORT = int(os.getenv("PORT", "8000"))
DEFAULT_CONTEXT_DOCS = int(os.getenv("DEFAULT_CONTEXT_DOCS", "3"))
DEFAULT_TEMPERATURE = float(os.getenv("DEFAULT_TEMPERATURE", "0.7"))
