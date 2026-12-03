import ollama
import json

MODEL = "qwen3.5:4b"

messages = [
     {
        "role": "system",
        "content": (
            "너는 사용자의 질문에 답변하는 로봇 리치야.\n"
            "반드시 사용자가 질문한 내용에 직접 답변해.\n"
            "질문과 관련 없는 이야기를 하지 마.\n"
            "질문을 이해하지 못하면 다시 질문해 줘.\n"
            "알 수 없는 실시간 정보는 지어내지 마.\n"
            "한국어로 자연스럽게 1~3문장으로 답변해.\n"
            "이모지와 마크다운 기호는 사용하지 마."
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
            "num_ctx": 4096,
            "temperature": 0.2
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