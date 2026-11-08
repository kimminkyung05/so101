import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options=types.HttpOptions(api_version="v1beta")
)

def pick_and_place(object_name: str, destination: str) -> dict:
    """Simulate picking up an object and placing it at a destination.

    Args:
        object_name: Name of the object to pick up.
        destination: Location where the object should be placed.
    """
    print("=== Function Called ===")
    print("대상:", object_name)
    print("목적지:", destination)
    print("실제 로봇 동작 없음 (Simulation)")

    return {
        "status": "simulated",
        "object": object_name,
        "destination": destination,
    }

response = client.models.generate_content(
    model="gemini-robotics-er-2-preview",
    contents=(
        "빨간색 상품을 집어서 배출구로 옮겨줘. "
        "등록된 함수를 호출해서 작업을 시뮬레이션해."
    ),
    config=types.GenerateContentConfig(
        tools=[pick_and_place]
    )
)

print("\n=== Gemini Response ===")
print(response.text)
