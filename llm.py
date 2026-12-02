import ollama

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