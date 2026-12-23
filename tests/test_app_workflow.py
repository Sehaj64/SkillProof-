"""Streamlit rerun regression tests; all Gemini responses are mocked."""
import json
import unittest
from unittest.mock import patch
from pathlib import Path

from streamlit.testing.v1 import AppTest
from skillproof import ai_assist

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def click(app, label):
    return next(button for button in app.button if button.label == label).click().run()


class WorkflowTests(unittest.TestCase):
    def test_local_demo_and_input_change(self):
        with patch.object(ai_assist, "call_gemini_native") as mock:
            app = AppTest.from_file(APP_PATH, default_timeout=30).run()
            click(app, "Run sample end-to-end")
            self.assertFalse(list(app.exception))
            self.assertIsNotNone(app.session_state["scored"])
            app.text_area(key="jd_text").set_value("Changed job requirements").run()
            self.assertFalse(list(app.exception))
            self.assertIsNone(app.session_state["assessment"])
            self.assertIsNone(app.session_state["scored"])
            self.assertEqual(app.session_state["gemini_request_count"], 0)
            mock.assert_not_called()

    def test_gemini_two_calls_and_cached_reruns(self):
        def provider(api_key, system, prompt, *args, **kwargs):
            payload = json.loads(prompt)
            if "Technical Mentor" in system:
                return json.dumps({"plans": [{"skill": payload["skills"][0]["name"], "priority": "High", "gap_analysis": "Practice tests", "proof_artifact": "Tested project", "course_path": []}]})
            if "Technical Lead" in system:
                return "Provisional review. Verify evidence independently."
            if "skills" in payload:
                return json.dumps({"questions": [
                    {"id": item["id"], "question": f"How did you test your {item['skill']} implementation?"}
                    for item in payload["skills"]
                ]})
            if "items" in payload:
                return json.dumps({"audits": [
                    {"id": item["id"], "assessment_score": 32, "depth_score": 14, "confidence_score": 7, "reason_codes": ["example"]}
                    for item in payload["items"]
                ]})
            raise AssertionError("Unexpected Gemini call")

        with patch.object(ai_assist, "call_gemini_native", side_effect=provider) as mock:
            app = AppTest.from_file(APP_PATH, default_timeout=30).run()
            app.text_input(key="gemini_session_key").set_value("mock-key")
            app.checkbox(key="ai_enabled").check().run()
            click(app, "Run sample end-to-end")
            click(app, "Start live assessment")
            self.assertFalse(list(app.exception))
            self.assertEqual(mock.call_count, 1)
            self.assertEqual(app.session_state["generated_question_count"], 5)
            click(app, "Restart chat")
            self.assertEqual(mock.call_count, 1)
            for index in range(5):
                app.chat_input[0].set_value(f"I tested implementation {index} with a concrete dataset and verified the edge cases.").run()
                self.assertFalse(list(app.exception))
            click(app, "Score conversation")
            self.assertFalse(list(app.exception))
            self.assertEqual(mock.call_count, 2)
            self.assertEqual(app.session_state["gemini_audited_count"], 5)
            self.assertEqual(app.session_state["gemini_request_count"], 2)
            click(app, "Score conversation")
            app.run()
            self.assertEqual(mock.call_count, 2)
            click(app, "Generate AI-personalized roadmap")
            self.assertFalse(list(app.exception))
            self.assertTrue(app.session_state["ai_learning_plan"])
            click(app, "Generate AI reviewer notes")
            self.assertFalse(list(app.exception))
            self.assertTrue(app.session_state["ai_review"])
            self.assertEqual(mock.call_count, 4)
            app.run()
            self.assertEqual(mock.call_count, 4)

    def test_quota_failure_local_interview(self):
        with patch.object(ai_assist, "call_gemini_native", side_effect=ai_assist.GeminiError("quota", "Quota reached.")) as mock:
            app = AppTest.from_file(APP_PATH, default_timeout=30).run()
            app.text_input(key="gemini_session_key").set_value("mock-key")
            app.checkbox(key="ai_enabled").check().run()
            click(app, "Load sample inputs")
            click(app, "Start live assessment")
            self.assertFalse(list(app.exception))
            self.assertEqual(mock.call_count, 1)
            self.assertTrue(app.session_state["gemini_blocked"])
            self.assertEqual(app.session_state["generated_question_count"], 0)
            self.assertTrue(app.session_state["conversation_started"])
            click(app, "Restart chat")
            self.assertEqual(mock.call_count, 1)


if __name__ == "__main__":
    unittest.main()
