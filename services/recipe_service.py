from pathlib import Path

from reachy_recipe.recipes import (
    RecipeIndex,
    load_recipes,
    compact
)

from reachy_recipe.dialogue import (
    Conversation,
    Reply,
    command_text,
    NEXT,
    REPEAT,
    MISSING,
    RESET,
    ORDINAL,
    TITLE_SUFFIX,
    EMPATHY,
    CELEBRATION,
    POSITIVE
)

ROOT = Path(__file__).resolve().parent.parent


class RecipeService:

    def __init__(self):

        full = ROOT / "data" / "recipes.csv"

        sample = (
            ROOT / "reachy_recipe" / "data" / "sample.csv"
        )

        # 전체 데이터가 없으면 샘플 데이터 사용
        self.dataset = full if full.is_file() else sample

        self.index = RecipeIndex(
            load_recipes(self.dataset)
        )

        self.conversation = Conversation(self.index)

        self.active = False

        print("레시피 데이터:", self.dataset)
        print("레시피 서비스 준비 완료")


    # 레시피 관련 질문인지 판단
    def matches(self, text):

        cmd = command_text(text)

        keywords = [
            "레시피",
            "요리",
            "냉장고",
            "조리",
            "재료"
        ]

        if any(word in cmd for word in keywords):
            return True

        ingredients = self.index.extract_ingredients(text)

        if ingredients and (
            self.active or any(
                word in cmd
                for word in (
                    "있어",
                    "있고",
                    "있는데",
                    "있습니다",
                    "추천",
                    "만들"
                )
            )
        ):
            return True

        if not self.active:
            return False

        # 조리 단계 및 레시피 선택 명령
        if cmd in RESET or any(
            pattern.fullmatch(cmd)
            for pattern in (
                NEXT,
                REPEAT,
                MISSING,
                ORDINAL
            )
        ):
            return True

        # 요리 중 사용자의 감정 표현
        if any(
            pattern.search(text)
            for pattern in (
                EMPATHY,
                CELEBRATION,
                POSITIVE
            )
        ):
            return True

        # 추천된 요리 이름으로 선택
        if (
            self.conversation.options
            and not self.conversation.selected
        ):

            for match in self.conversation.options:

                title = compact(match.recipe.name)

                if (
                    compact(cmd).startswith(title)
                    and TITLE_SUFFIX.fullmatch(
                        compact(cmd)[len(title):]
                    )
                ):
                    return True

        return False


    # 레시피 답변 생성
    def respond(self, text):

        cmd = command_text(text)

        if cmd in {
            "그만",
            "취소",
            "그만할래",
            "레시피종료",
            "요리종료",
            "조리종료"
        }:

            self.conversation = Conversation(self.index)

            self.active = False

            return Reply("요리 안내를 종료할게요.")

        self.active = True

        return self.conversation.respond(text)