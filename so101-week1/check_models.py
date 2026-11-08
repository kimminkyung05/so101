import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options=types.HttpOptions(api_version="v1beta")
)

print("=== Robotics 모델 목록 ===")

found = False

for model in client.models.list():
    if "robotics" in model.name.lower():
        found = True
        print("모델:", model.name)
        print("지원 메서드:", model.supported_actions)

if not found:
    print("현재 API 키에서 Robotics 모델을 찾지 못했습니다.")
