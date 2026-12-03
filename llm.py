import ollama
import json

MODEL = "qwen3.5:4b"

messages = [
    {
        "role": "system",
        "content": (
            "너는 자취생의 생활을 도와주는 "
            "친절한 로봇 리치야. "
            "한국어로 짧고 자연스럽게 대답해."
        )
    }
]


def chat(user_text):

    messages.append({
        "role": "user",
        "content": user_text
    })

    response = ollama.chat(
        model=MODEL,
        messages=messages,
        think=False,
        options={
            "num_ctx": 2048
        }
    )

    answer = response.message.content

    messages.append({
        "role": "assistant",
        "content": answer
    })

    return answer

def classify_intent(user_text):

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": """
사용자의 요청을 분류하세요.

WEATHER:
날씨, 기온, 비, 눈, 우산,
외출 시 옷차림에 관한 질문

CHAT:
그 외 일반적인 대화
"""
            },
            {
                "role": "user",
                "content": user_text
            }
        ],
        think=False,
        format={
            "type": "object",
            "properties": {
                "intent": {
                    "type": "string",
                    "enum": ["WEATHER", "CHAT"]
                }
            },
            "required": ["intent"]
        },
        options={"temperature": 0}
    )

    result = json.loads(
        response.message.content
    )

    return result["intent"]