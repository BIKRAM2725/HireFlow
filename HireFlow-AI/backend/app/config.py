
import os

from dotenv import load_dotenv


# 1. LOAD ENVIRONMENT VARIABLES

load_dotenv()


# 2. GROQ CONFIGURATION

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)


# 3. VALIDATE API KEY

if not GROQ_API_KEY:

    raise ValueError(
        "GROQ_API_KEY is missing. Check your .env file."
    )
