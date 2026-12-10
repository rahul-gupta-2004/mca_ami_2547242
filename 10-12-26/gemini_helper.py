import os
from pathlib import Path
from google import genai
from google.genai import types

# Check both repo root (.env) and current folder (10-12-26/.env)
for env_file in (
    Path(__file__).resolve().parent.parent / ".env",
    Path(__file__).resolve().parent / ".env",
):
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found. Add it to .env or your environment.")

MODEL_ID = "gemini-3.8-flash"

client = genai.Client(api_key=GEMINI_API_KEY)


def call_gemini(system_instruction: str, user_prompt: str, temperature: float = 0.2) -> str:
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
        ),
    )
    return (response.text or "").strip()
