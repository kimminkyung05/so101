import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options=types.HttpOptions(api_version="v1beta")
)

image_path = Path("test_image.png")

with open(image_path, "rb") as f:
    image_bytes = f.read()

prompt = """
Detect the red product in this image.

Return a JSON array with:
- label: object name
- y: top coordinate
- x: left coordinate
- y2: bottom coordinate
- x2: right coordinate

Normalize coordinates to 0-1000.
Return [] if no red product is visible.
"""

response = client.models.generate_content(
    model="gemini-robotics-er-2-preview",
    contents=[
        types.Part.from_bytes(
            data=image_bytes,
            mime_type="image/jpeg"
        ),
        prompt
    ],
    config=types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(
            thinking_level="low"
        )
    )
)

print("=== Object Detection Result ===")
print(response.text)
