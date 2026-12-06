"""Regression tests for routing, open-set rejection and the demo entry points."""

import io
from contextlib import redirect_stdout
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo import RecentFrames, preview, run_turn
from demo_service import Detection, _bottle_type, _classify_container, answer, recognize, route
import recycling_assistant
import vision_assistant


FRAME = np.tile(np.arange(64, 224, dtype=np.uint8).repeat(4), (480, 1))
FRAME = cv2.cvtColor(FRAME, cv2.COLOR_GRAY2BGR)
FRAMES = [FRAME, FRAME.copy(), FRAME.copy()]
BOOK = Detection("book", 0.91, (0.27, 0.20, 0.67, 0.72))
UMBRELLA = Detection("umbrella", 0.91, (0.27, 0.20, 0.67, 0.72))
SCISSORS = Detection("scissors", 0.88, (0.35, 0.22, 0.68, 0.73))
MUG = Detection("cup", 0.90, (0.23, 0.26, 0.61, 0.81))
BOTTLE = Detection("bottle", 0.89, (0.35, 0.16, 0.64, 0.83))
PET_BOTTLE = Detection("water bottle", 0.76, (0.35, 0.16, 0.64, 0.83))


class DemoTests(unittest.TestCase):
    def test_intents(self):
        for text in ("이거 뭐야?", "어떤 물건이야?", "들고 있는 게 뭐예요?"):
            self.assertEqual(route(text), "vision", text)
        for text in ("이거 어떻게 버려?", "가위 어떻게 버려?", "이거는 분리 배출 어떻게 해야 해요?"):
            self.assertEqual(route(text), "recycle", text)
        self.assertEqual(route("오늘 날씨 알려줘"), "other")

    def test_name_only(self):
        for detection, speech in (
            (UMBRELLA, "우산이에요."), (SCISSORS, "가위예요."),
            (BOOK, "책이에요."), (MUG, "컵이에요."), (BOTTLE, "병이에요."),
        ):
            with self.subTest(speech=speech):
                detector = Mock(return_value=[[detection]] * 3)
                result = answer("이거 뭐야?", FRAMES, detector=detector)
                self.assertEqual(result["data"]["status"], "ok")
                self.assertEqual(result["speech"], speech)
                self.assertNotIn("material", result["data"])

    def test_all_visual_routes_use_same_detection(self):
        detector = Mock(return_value=[[UMBRELLA]] * 3)
        result = answer("이거 어떻게 버려?", FRAMES, detector=detector)
        self.assertEqual(result["data"]["name"], "우산")
        self.assertTrue(result["data"]["sources"])
        self.assertNotIn("수지구", result["speech"])
        self.assertIn("종량제", result["speech"])
        self.assertIn("고철류", result["speech"])

    def test_out_of_scope_small_off_center_and_low_confidence_objects(self):
        boxes = [
            Detection("tennis racket", 0.98, UMBRELLA.box),
            Detection("umbrella", 0.99, (0.49, 0.44, 0.58, 0.59)),
            Detection("scissors", 0.37, (0.35, 0.22, 0.68, 0.73)),
            Detection("umbrella", 0.99, (0.70, 0.27, 0.99, 0.70)),
        ]
        for detection in boxes:
            for question in ("이거 뭐야?", "이거 어떻게 버려?"):
                with self.subTest(detection=detection, question=question):
                    result = answer(question, FRAMES, detector=Mock(return_value=[[detection]] * 3))
                    self.assertEqual(result["data"]["status"], "unknown")
                    self.assertIsNone(result["data"]["name"])
                    self.assertIn("잘 모르겠어요", result["speech"])

    def test_fallback_recognizes_scissors_when_primary_is_wrong(self):
        scissors = Detection("scissors", 0.78, (0.29, 0.23, 0.82, 0.98))
        racket = Detection("tennis racket", 0.68, scissors.box)
        target, status = recognize(FRAMES, Mock(return_value=[[racket]] * 3),
                                   Mock(return_value=[[scissors]] * 2))
        self.assertEqual((target.label, status), ("scissors", "ok"))

    def test_bottle_detail_requires_stable_detection_and_same_location(self):
        remote_bottle = Detection("water bottle", 0.91, (0.63, 0.23, 0.89, 0.69))
        primary = Mock(return_value=[[BOTTLE]] * 3)
        target, status = recognize(FRAMES, primary, Mock(return_value=[[PET_BOTTLE]] * 2))
        self.assertEqual((target.label, status), ("water bottle", "ok"))
        for detail in ([[PET_BOTTLE], []], [[remote_bottle]] * 2):
            target, status = recognize(FRAMES, primary, Mock(return_value=detail))
            self.assertEqual((target.label, status), ("bottle", "ok"))

    def test_bottle_recycling_keeps_material_conditional(self):
        primary = Mock(return_value=[[BOTTLE]] * 3)
        result = answer("내 손에 들고 있는 거 어떻게 버려?", FRAMES, detector=primary)
        self.assertEqual((result["data"]["name"], result["data"]["conditional"]), ("병", True))
        self.assertIn("투명한 음료용 페트병이면", result["speech"])
        self.assertIn("유리병이면", result["speech"])

    def test_water_bottle_name_requires_agreeing_classification_crops(self):
        water = Mock(names={0: "water_bottle"}, probs=Mock(top1=0, top1conf=0.71))
        glass = Mock(names={0: "beer_bottle"}, probs=Mock(top1=0, top1conf=0.92))
        classifier = Mock()
        classifier.predict.return_value = [water, glass]
        self.assertEqual(_bottle_type(FRAME, PET_BOTTLE, classifier).label, "bottle")
        classifier.predict.return_value = [water, water]
        self.assertEqual(_bottle_type(FRAME, PET_BOTTLE, classifier).label, "water bottle")

    def test_trained_container_fallback_keeps_specific_confirmed_names(self):
        classifier = Mock()
        classifier.classify.return_value = ("can", 0.88)
        refined = _classify_container(FRAMES, [BOTTLE], BOTTLE, classifier)
        self.assertEqual(refined.label, "can")
        self.assertEqual(refined.box, BOTTLE.box)
        classifier.classify.reset_mock()
        self.assertEqual(_classify_container(FRAMES, [PET_BOTTLE], PET_BOTTLE, classifier), PET_BOTTLE)
        classifier.classify.assert_not_called()

    def test_container_fallback_does_not_override_a_visible_knife(self):
        classifier = Mock()
        knife = Detection("knife", 0.86, (0.48, 0.27, 0.52, 0.73))
        self.assertIsNone(_classify_container(FRAMES, [knife], None, classifier))
        classifier.classify.assert_not_called()

    def test_disagreement_and_latest_frame_empty(self):
        for predictions in ([[UMBRELLA], [UMBRELLA], []], [[UMBRELLA], [SCISSORS], [UMBRELLA]],
                            [[UMBRELLA, MUG]] * 3, [[], [], [UMBRELLA]]):
            result = answer("이거 뭐야?", FRAMES, detector=Mock(return_value=predictions))
            self.assertEqual(result["data"]["status"], "unknown")
        result = answer("이거 뭐야?", FRAMES, detector=Mock(return_value=[[UMBRELLA], [], [UMBRELLA]]))
        self.assertEqual(result["data"]["name"], "우산")

    def test_dark_and_missing_camera_and_model(self):
        for frames, status in (([], "no_camera"), ([FRAME, None], "no_camera"),
                               ([FRAME, np.zeros_like(FRAME)], "dark"),
                               (np.full_like(FRAME, 128), "unknown")):
            model = Mock(side_effect=AssertionError("unexpected model invocation"))
            result = answer("이거 뭐야?", frames, detector=model)
            self.assertEqual(result["data"]["status"], status)
            model.assert_not_called()
        result = answer("이거 뭐야?", FRAMES, detector=Mock(side_effect=FileNotFoundError("weights")))
        self.assertEqual(result["data"]["status"], "model_error")

    def test_named_questions_do_not_use_camera_and_cover_conditions(self):
        cases = (
            ("가위 어떻게 버려?", "가위", ("종량제", "날이 무디고", "고철")),
            ("리치야, 문구용 가위는 어떻게 버리면 돼요?", "가위", ("두꺼운 종이",)),
            ("책은 어떤 쓰레기통에 넣어?", "책", ("종이류",)),
            ("어떻게 버려, 도자기 머그컵?", "도자기 머그컵", ("불연성", "마대")),
            ("머그컵은 재활용 되나요?", "머그컵", ("도자기", "재질")),
            ("텀블러 분리 배출하는 방법", "텀블러", ("고철류", "플라스틱류", "종량제")),
            ("투명페트병 어떻게 버려?", "투명 페트병", ("뚜껑을 닫고", "투명 페트병 수거함")),
            ("맥주캔 어떻게 버리나요?", "음료 캔", ("금속캔",)),
            ("폐건전지 어떻게 버려?", "건전지", ("폐건전지", "수거함")),
            ("드라이기 어떻게 분리 배출해?", "헤어드라이어", ("소형 폐가전", "수거함")),
            ("나무젓가락도 재활용 돼요?", "나무젓가락", ("종량제 봉투",)),
            ("대전시에서 프라이팬 어떻게 버려요?", "프라이팬", ("고철류",)),
            ("깨진 유리 어떻게 버려?", "깨진 유리", ("감싸", "불연성")),
            ("스프레이캔 어떻게 버려?", "스프레이캔", ("압력", "확인")),
        )
        for text, name, fragments in cases:
            with self.subTest(text=text):
                detector = Mock(side_effect=AssertionError("named question used vision"))
                result = answer(text, FRAMES, detector=detector)
                self.assertEqual(result["data"]["status"], "text_ok", result)
                self.assertEqual(result["data"]["name"], name)
                self.assertTrue(result["data"]["sources"])
                for fragment in fragments:
                    self.assertIn(fragment, result["speech"])
                detector.assert_not_called()

    def test_unsupported_or_multiple_named_items_do_not_use_camera(self):
        for text in ("가위바위보 어떻게 버려?", "가위랑 우산을 어떻게 버려?", "가위랑 연필은 어떻게 버려?"):
            with self.subTest(text=text):
                detector = Mock(side_effect=AssertionError("explicit subject used vision"))
                result = answer(text, FRAMES, detector=detector)
                self.assertEqual(result["data"]["status"], "unsupported")
                self.assertIn("재질", result["speech"])
                detector.assert_not_called()

    def test_snapshot_uses_time_separated_fresh_frames(self):
        cache = RecentFrames()
        cache.push(FRAME, 1.0)
        cache.push(FRAME, 1.05)
        self.assertEqual(len(cache.snapshot(1.06)), 0)
        cache.push(FRAME, 1.13)
        self.assertEqual(len(cache.snapshot(1.15)), 2)
        self.assertEqual(len(cache.snapshot(1.70)), 0)
        cache.clear()
        self.assertEqual(len(cache.snapshot(1.7)), 0)

    def test_console_and_team_handlers(self):
        speaker = Mock()
        with redirect_stdout(io.StringIO()):
            result = run_turn("가위 어떻게 버려?", None, speaker, None)
        speaker.speak.assert_called_once_with(result["speech"])
        self.assertEqual(preview(FRAME, result, False).shape, FRAME.shape)
        self.assertEqual(recycling_assistant.handle("가위 어떻게 버려?", None)["speech"], result["speech"])
        with patch("demo_service.get_detector", return_value=Mock(return_value=[[SCISSORS]] * 3)):
            self.assertEqual(vision_assistant.handle("이거 뭐야?", FRAMES)["speech"], "가위예요.")



class RegisteredItemTests(unittest.TestCase):
    """등록한 시연 물건 (tools/register_items.py) 경로."""

    def _item(self, name, material, accepted=True):
        import item_classifier
        return item_classifier.ItemResult(name, 0.95 if accepted else 0.4, 0.9, 0.97, accepted, material, "칫솔", 5,
                                          "" if accepted else "확률 낮음")

    def _run(self, text, item, names=("가위", "머그컵", "화장품 병", "머리빗", "칫솔", "페트병", "텀블러")):
        import demo_service
        with patch.object(demo_service, "registered_items", return_value=item), \
                patch.object(demo_service, "registered_names", return_value=list(names)), \
                patch.object(demo_service, "recognize", return_value=(MUG, "ok")):
            return answer(text, FRAMES)

    def test_registered_name_only(self):
        r = self._run("이거 뭐야?", self._item("화장품 병", "유리"))
        self.assertEqual(r["speech"], "화장품 병이에요.")
        self.assertEqual(r["data"]["source"], "registered")

    def test_registered_material_decides_disposal(self):
        cases = {
            ("머그컵", "금속"): "고철류", ("머그컵", "도자기"): "불연성", ("텀블러", "금속"): "고철류",
            ("화장품 병", "유리"): "유리병류", ("머리빗", "플라스틱"): "플라스틱류", ("머리빗", "섞임"): "종량제",
            ("칫솔", "플라스틱"): "종량제", ("가위", "섞임"): "종량제", ("페트병", "플라스틱"): "뚜껑을 닫고",
        }
        for (name, material), word in cases.items():
            with self.subTest(name=name, material=material):
                r = self._run("이거 어떻게 버려?", self._item(name, material))
                self.assertIn(word, r["speech"])
                self.assertTrue(r["data"]["sources"])
                self.assertNotRegex(r["speech"], r"[()\[\]•\-]\s")

    def test_items_json_guide_and_subject(self):
        import item_classifier
        with patch.object(item_classifier, "guide_of", side_effect=lambda n: "투명 페트병" if n == "페트병" else ""):
            r = self._run("이거 어떻게 버려?", self._item("페트병", "플라스틱"))
        self.assertTrue(r["speech"].startswith("페트병은 내용물을 비우고 라벨을 뗀 뒤"))
        r = self._run("이거 어떻게 버려?", self._item("휴대폰", "섞임"))
        self.assertTrue(r["speech"].startswith("휴대폰은 소형 폐가전"))
        r = self._run("이거 어떻게 버려?", self._item("손목시계", "섞임"))
        self.assertIn("건전지", r["speech"])

    def test_metal_mug_is_not_noncombustible(self):
        r = self._run("이거 어떻게 버려?", self._item("머그컵", "금속"))
        self.assertNotIn("불연성", r["speech"])

    def test_named_question_uses_registered_material(self):
        import item_classifier
        with patch.object(item_classifier, "material_of", return_value="금속"):
            r = self._run("머그컵 어떻게 버려?", None)
        self.assertEqual(r["data"]["status"], "text_ok")
        self.assertIn("고철류", r["speech"])

    def test_rejected_registered_falls_back_to_detector(self):
        r = self._run("이거 뭐야?", self._item("가위", "섞임", accepted=False))
        self.assertEqual(r["speech"], "컵이에요.")
        self.assertFalse(r["data"]["registered"]["accepted"])

    def test_no_registration_keeps_old_behavior(self):
        r = self._run("이거 뭐야?", None, names=())
        self.assertEqual(r["speech"], "컵이에요.")
        self.assertNotIn("registered", r["data"])


class RegisteredClassifierTests(unittest.TestCase):
    """작은 합성 데이터로 실제 학습·예측까지."""

    def test_train_and_predict(self):
        import json
        import tempfile
        import item_classifier as ic
        from object_detection import save_image
        old = ic.DATA_DIR, ic.MODEL_PATH
        tmp = Path(tempfile.mkdtemp())
        ic.DATA_DIR, ic.MODEL_PATH = tmp / "items", tmp / "items.pt"
        ic.reload()
        rng = np.random.default_rng(0)

        def shape(kind):
            im = np.full((480, 640, 3), 128, np.uint8)
            cx, cy = 320 + int(rng.integers(-50, 50)), 240 + int(rng.integers(-40, 40))
            if kind == "빨간 공":
                cv2.circle(im, (cx, cy), 90, (0, 0, 220), -1)
            elif kind == "파란 상자":
                cv2.rectangle(im, (cx - 90, cy - 60), (cx + 90, cy + 60), (220, 60, 0), -1)
            elif kind == "초록 막대":
                cv2.rectangle(im, (cx - 20, cy - 150), (cx + 20, cy + 150), (0, 200, 0), -1)
            else:
                im = cv2.add(im, rng.integers(0, 20, im.shape, dtype=np.uint8))
            return im
        try:
            for kind in ["빨간 공", "파란 상자", "초록 막대", ic.NONE]:
                (ic.DATA_DIR / kind).mkdir(parents=True)
                for i in range(20):
                    save_image(ic.DATA_DIR / kind / f"s{1 + i // 10}_{i:03d}.jpg", ic.item_crop(shape(kind), None))
            (ic.DATA_DIR / "items.json").write_text(json.dumps({"빨간 공": {"material": "고무"}}, ensure_ascii=False),
                                                    encoding="utf-8")
            m = ic.train(log=lambda *a: None)
            self.assertGreaterEqual(m["val_acc"], 0.9)
            for kind in ["빨간 공", "파란 상자", "초록 막대"]:
                p = ic.predict([shape(kind)] * 3, [None] * 3)
                self.assertEqual((p.name, p.accepted), (kind, True))
            self.assertFalse(ic.predict([shape(ic.NONE)] * 3, [None] * 3).accepted)
            self.assertEqual(ic.material_of("빨간 공"), "고무")
            (ic.DATA_DIR / "items.json").write_text(json.dumps({"빨간 공": {"material": "플라스틱"}}, ensure_ascii=False),
                                                    encoding="utf-8")
            self.assertEqual(ic.material_of("빨간 공"), "플라스틱")      # 다시 학습하지 않아도 반영
        finally:
            ic.DATA_DIR, ic.MODEL_PATH = old
            ic.reload()


if __name__ == "__main__":
    unittest.main(verbosity=2)
