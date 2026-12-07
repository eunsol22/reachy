import csv
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reachy_recipe.dialogue import Conversation, Emotion
from reachy_recipe.download import download_csv
from reachy_recipe.recipes import Recipe, RecipeIndex, ingredient_names, load_recipes


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.eggs = Recipe("1", "계란 볶음", frozenset({"계란", "양파", "대파"}),
                           "달걀 2개, 양파 1개, 대파 1개", ("양파를 썬다.", "계란을 푼다.", "같이 볶는다."))
        other_recipes = [
            Recipe("2", "채소전", frozenset({"계란", "양파", "밀가루", "감자", "대파"}),
                   "채소전 재료", ("첫 단계",)),
            Recipe("3", "양파구이", frozenset({"양파", "소금"}), "양파와 소금", ("양파를 굽는다.",)),
            Recipe("4", "사과 주스", frozenset({"사과"}), "사과", ("사과를 간다.",)),
        ]
        self.index = RecipeIndex([self.eggs, *other_recipes])
        self.conversation = Conversation(self.index)

    def test_cosine_ranking_from_spoken_ingredients(self):
        ingredients = self.index.extract_ingredients("냉장고에 달걀이랑 양파, 대파가 있어요.")
        self.assertEqual(ingredients, {"계란", "양파", "대파"})
        matches = self.index.recommend(ingredients)
        self.assertEqual([match.recipe.id for match in matches], ["1", "2", "3"])
        self.assertAlmostEqual(matches[0].score, 1)
        self.assertEqual(matches[1].missing, ("감자", "밀가루"))

    def test_ingredient_boundaries_and_negation(self):
        self.assertEqual(self.index.extract_ingredients("양파"), {"양파"})
        self.assertEqual(self.index.extract_ingredients("계란은 있고 양파는 없어요"), {"계란"})
        self.assertEqual(self.index.extract_ingredients("양파는 없고 달걀하고 대파 있어요"), {"계란", "대파"})
        self.assertEqual(self.index.extract_ingredients("계란말이"), set())

    def test_selection_next_repeat_and_completion(self):
        self.assertIn("재료", self.conversation.respond("다음").text)
        response = self.conversation.respond("계란, 양파, 대파 있어")
        self.assertEqual(response.emotion, Emotion.HAPPY)
        self.assertIn("3번 양파구이", response.text)
        self.assertIn("중에서 골라", self.conversation.respond("4번").text)
        self.assertIn("1단계. 양파를 썬다.", self.conversation.respond("첫 번째 걸로 해줘").text)
        self.assertIn("달걀 2개", self.conversation.respond("재료 알려 줘").text)
        self.assertEqual(self.conversation.respond("어려워").emotion, Emotion.EMPATHETIC)
        self.assertIn("1단계", self.conversation.respond("다시 읽어 주세요").text)
        second = self.conversation.respond("‘다음’").text
        self.assertIn("2단계. 계란을 푼다.", second)
        self.assertNotIn("3단계", second)
        self.assertIn("3단계", self.conversation.respond("다음 단계로").text)
        self.assertEqual(self.conversation.respond("다음").emotion, Emotion.CELEBRATE)
        self.assertNotIn("단계.", self.conversation.respond("다음").text)

    def test_title_selection_and_reset(self):
        self.conversation.respond("계란이랑 양파 있어")
        self.assertIn("1단계", self.conversation.respond("계란 볶음으로 할게요").text)
        self.conversation.respond("처음부터")
        self.assertEqual(self.conversation.respond("다음").emotion, Emotion.CURIOUS)
        self.assertEqual(self.conversation.respond("고마워").emotion, Emotion.HAPPY)
        self.assertEqual(self.conversation.respond("완성했어요").emotion, Emotion.CELEBRATE)


class DataTests(unittest.TestCase):
    def test_parse_ingredient_sections_and_multiline_steps(self):
        names = ingredient_names(
            "북엇국\n북어채 25g(15개), 양파 40g(1/4개)\n●고명: 대파 5g, 소금 약간",
            "사과 북엇국",
        )
        self.assertEqual(names, {"북어채", "양파", "대파", "소금"})
        sample = Path(__file__).resolve().parents[1] / "reachy_recipe" / "data" / "sample.csv"
        recipes = load_recipes(sample)
        self.assertEqual(len(recipes), 5)
        self.assertTrue(all(recipe.ingredients and recipe.steps for recipe in recipes))
        self.assertNotIn("오이무침", next(recipe for recipe in recipes if recipe.id == "32").ingredients)
        self.assertTrue(recipes[0].steps[0].endswith("건진다."))

    def test_download_checks_all_pages_and_preserves_previous_file_on_failure(self):
        def row(number):
            return {"RCP_SEQ": str(number), "RCP_NM": "계란찜", "RCP_PARTS_DTLS": "계란",
                    "MANUAL01": "1. 계란을 푼다.\n익힌다."}

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"FOODSAFETY_API_KEY": "test"}):
            path = Path(folder) / "recipes.csv"
            with patch("reachy_recipe.download.fetch_page", side_effect=[(3, [row(1), row(2)]), (3, [row(3)])]) as fetch:
                self.assertEqual(download_csv(path), 3)
                self.assertEqual(fetch.call_args.args, ("test", 3, 3))
            with path.open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 3)
            self.assertEqual(load_recipes(path)[0].steps, ("계란을 푼다. 익힌다.",))
            previous = path.read_bytes()
            with patch("reachy_recipe.download.fetch_page", return_value=(3, [row(1), row(1), row(1)])):
                with self.assertRaisesRegex(ValueError, "중복"):
                    download_csv(path)
            self.assertEqual(path.read_bytes(), previous)
