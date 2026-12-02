from llm import chat


def main():

    while True:

        user_text = input("나: ")

        if user_text == "종료":
            break

        answer = chat(user_text)

        print("리치:", answer)


if __name__ == "__main__":
    main()