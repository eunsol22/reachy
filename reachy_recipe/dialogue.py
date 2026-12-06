"""Keep one recipe and one cooking-step cursor per conversation."""

import re
from dataclasses import dataclass
from enum import Enum

from .recipes import Match, RecipeIndex, compact, normalized


class Emotion(str, Enum):
    NEUTRAL = "차분함"
    HAPPY = "기쁨"
    CURIOUS = "궁금함"
    EMPATHETIC = "공감"
    CELEBRATE = "축하"


@dataclass(frozen=True)
class Reply:
    text: str
    emotion: Emotion = Emotion.NEUTRAL


WELCOME = "냉장고에 있는 재료를 말해 주세요. 예를 들면, 계란이랑 양파 있어."
NEXT = re.compile(r"(?:그)?다음(?:단계)?(?:으로|로)?(?:(?:알려|읽어|해)(?:줘(?:요)?|주세요)|이요|요)?")
REPEAT = re.compile(r"(?:다시|한번더|반복|현재단계)(?:(?:알려|읽어|해)(?:줘(?:요)?|주세요)|요)?")
MISSING = re.compile(r"(?:재료(?:가)?뭐(?:예요|야)|(?:필요한|부족한)?재료(?:알려(?:줘(?:요)?|주세요)|뭐가필요해(?:요)?|요)?)")
RESET = {"처음부터", "새로시작", "다른레시피", "그만", "취소", "초기화", "그만할래"}
EXIT = {"종료", "종료해", "종료해줘", "끝낼래", "프로그램종료", "exit", "quit"}
ORDINAL = re.compile(
    r"(?:([0-9]+)번?|([일이삼])번|(첫|두|세|둘|셋)번째)"
    r"(?:걸로|거|레시피|으로|로)?(?:할게(?:요)?|골라줘(?:요)?|해주세요|해줘(?:요)?|주세요|이요|요)?"
)
TITLE_SUFFIX = re.compile(r"(?:으로|로)?(?:할게(?:요)?|만들래(?:요)?|해주세요|해줘(?:요)?|주세요|이요|요)?$")
EMPATHY = re.compile(r"속상|슬퍼|슬프|힘들|어려워|어렵|망했|실패|탔어|답답|짜증|우울|맛없|기분\s*안\s*좋|안\s*돼|안\s*되|헷갈")
CELEBRATION = re.compile(r"성공했|완성했|해냈|다\s*만들었")
POSITIVE = re.compile(r"고마|감사|신나|맛있|좋아요|기뻐|최고|행복|즐거워|재밌|잘했|잘\s*됐")
CURIOSITY = re.compile(r"궁금|모르겠|어떻|왜\b|뭐지|어디|맞아\?|\?\s*$")
RECIPE_REQUEST = re.compile(r"추천|냉장고|레시피|재료|있(?:어|고|는데|습니다)|요리")


def command_text(utterance: str) -> str:
    return re.sub(r"[\s.,!?~…\"'‘’“”]+", "", normalized(utterance))


class Conversation:
    def __init__(self, recipes: RecipeIndex):
        self.recipes = recipes
        self.options: list[Match] = []
        self.selected: Match | None = None
        self.step = 0
        self.completed = False

    def respond(self, utterance: str) -> Reply:
        command = command_text(utterance)
        if command in RESET:
            self.options = []
            self.selected = None
            self.step = 0
            self.completed = False
            return Reply(WELCOME)
        if NEXT.fullmatch(command):
            return self._next_step()
        if REPEAT.fullmatch(command):
            if self.selected:
                return Reply(self._step_text())
            return Reply("먼저 레시피를 골라 주세요.", Emotion.CURIOUS)
        if MISSING.fullmatch(command) and self.selected:
            return Reply(f"원본 레시피의 준비 재료예요. {self.selected.recipe.details}")
        if self.options and not self.selected:
            selection = self._select(command)
            if selection:
                return selection
        if EMPATHY.search(utterance):
            detail = "‘다시’라고 하면 지금 단계를 다시 읽어 드릴게요." if self.selected else "천천히 같이 해봐요."
            return Reply(f"그럴 수 있어요. {detail}", Emotion.EMPATHETIC)
        if CELEBRATION.search(utterance):
            if self.selected:
                self.completed = True
            return Reply("완성했군요. 수고했어요!", Emotion.CELEBRATE)
        recipe_request = RECIPE_REQUEST.search(utterance)
        ingredients = self.recipes.extract_ingredients(utterance)
        if ingredients and recipe_request:
            return self._recommend(ingredients)
        if POSITIVE.search(utterance):
            return Reply("좋아요. 같이 요리해서 즐거워요!", Emotion.HAPPY)
        if self.selected and not self.completed and not recipe_request:
            return Reply("‘다음’으로 진행하거나 ‘다시’로 지금 단계를 들을 수 있어요.", Emotion.CURIOUS)
        if ingredients:
            return self._recommend(ingredients)
        if CURIOSITY.search(utterance):
            return Reply("레시피를 고르거나, 지금 있는 재료를 알려 주세요.", Emotion.CURIOUS)
        if command.startswith(("안녕", "반가워")):
            return Reply(f"반가워요! {WELCOME}", Emotion.HAPPY)
        if self.options and not self.selected:
            return Reply(f"1번부터 {len(self.options)}번 중 번호나 요리 이름을 말해 주세요.", Emotion.CURIOUS)
        if self.selected and not self.completed:
            return Reply("‘다음’, ‘다시’, ‘재료 알려 줘’ 중에서 말해 주세요.", Emotion.CURIOUS)
        return Reply("냉장고에 있는 재료 이름을 한두 가지 말해 주세요.", Emotion.CURIOUS)

    def _recommend(self, ingredients: frozenset[str]) -> Reply:
        matches = self.recipes.recommend(ingredients)
        if not matches:
            return Reply("그 재료가 들어간 레시피를 찾지 못했어요. 다른 재료도 알려 주세요.", Emotion.CURIOUS)
        self.options = matches
        self.selected = None
        self.step = 0
        self.completed = False
        options = []
        for number, match in enumerate(matches, 1):
            line = f"{number}번 {match.recipe.name}. 겹치는 재료는 {', '.join(match.matched)}입니다."
            if match.missing:
                preview = ", ".join(match.missing[:3])
                rest = f" 외 {len(match.missing) - 3}가지" if len(match.missing) > 3 else ""
                line += f" 추가 재료는 {preview}{rest}입니다."
            options.append(line)
        return Reply(
            "추천 레시피예요. " + " ".join(options) + " 번호나 요리 이름을 골라 주세요.",
            Emotion.HAPPY,
        )

    def _select(self, command: str) -> Reply | None:
        ordinal = ORDINAL.fullmatch(command)
        if ordinal:
            digit, sino, native = ordinal.groups()
            number = int(digit) if digit else {"일": 1, "이": 2, "삼": 3, "첫": 1, "두": 2,
                                               "둘": 2, "세": 3, "셋": 3}[sino or native]
            if not 1 <= number <= len(self.options):
                return Reply(f"1번부터 {len(self.options)}번 중에서 골라 주세요.", Emotion.CURIOUS)
            self.selected = self.options[number - 1]
        else:
            compact_command = compact(command)
            for match in self.options:
                title = compact(match.recipe.name)
                if title and compact_command.startswith(title) and TITLE_SUFFIX.fullmatch(compact_command[len(title):]):
                    self.selected = match
                    break
        if not self.selected:
            return None
        self.step = 0
        return Reply(f"{self.selected.recipe.name} 조리를 시작할게요. {self._step_text()}", Emotion.HAPPY)

    def _step_text(self) -> str:
        assert self.selected is not None
        recipe = self.selected.recipe
        suffix = " 마지막 단계예요." if self.step + 1 == len(recipe.steps) else " 준비되면 ‘다음’이라고 말해 주세요."
        return f"{self.step + 1}단계. {recipe.steps[self.step]}{suffix}"

    def _next_step(self) -> Reply:
        if not self.selected:
            return Reply("먼저 레시피를 골라 주세요." if self.options else WELCOME, Emotion.CURIOUS)
        if self.completed:
            return Reply("조리 안내가 끝났어요. ‘다시’라고 하면 마지막으로 읽은 단계를 들을 수 있어요.")
        if self.step + 1 == len(self.selected.recipe.steps):
            self.completed = True
            return Reply(f"{self.selected.recipe.name} 조리 안내가 끝났어요. 수고했어요!", Emotion.CELEBRATE)
        self.step += 1
        return Reply(self._step_text())
