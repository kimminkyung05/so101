import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options=types.HttpOptions(api_version="v1beta")
)

response = client.models.generate_content(
    model="gemini-robotics-er-2-preview",
    contents=(
        "너는 SO-101 로봇팔의 작업 계획 AI야. "
        "사용자가 '빨간색 상품을 집어서 배출구로 옮겨줘'라고 요청했어. "
        "이를 수행하기 위한 작업 단계를 한국어로 설명해줘."
    )
)

print("=== Gemini Robotics ER 2 응답 ===")
print(response.text)
