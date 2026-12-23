import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from skillproof import ai_assist
from skillproof.assessment import build_assessment, answer_key
from skillproof.sample_data import SAMPLE_JD, SAMPLE_RESUME


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
    def read(self):
        return self.payload


class GeminiReliabilityTests(unittest.TestCase):
    def test_rest_payload_and_text_parts(self):
        response = FakeResponse({"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"thought": True, "text": "private reasoning"},
            {"text": '{"ok":'}, {"text": "true}"}
        ]}}]})
        with patch.object(ai_assist.urllib.request, "urlopen", return_value=response) as call:
            self.assertTrue(ai_assist.test_gemini_connection("fake-key", ai_assist.GEMINI_MODEL))
        request = call.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(call.call_count, 1)
        self.assertNotIn("fake-key", request.full_url)
        self.assertIn("gemini-3.5-flash-lite:generateContent", request.full_url)
        self.assertEqual(request.get_header("X-goog-api-key"), "fake-key")
        self.assertEqual(payload["generationConfig"]["responseMimeType"], "application/json")
        self.assertNotIn("candidateCount", payload["generationConfig"])
        self.assertNotIn("temperature", payload["generationConfig"])

    def test_quota_error_does_not_retry_or_leak(self):
        failure = HTTPError("https://example.test", 429, "sensitive-key", {}, io.BytesIO(b"private provider response"))
        with patch.object(ai_assist.urllib.request, "urlopen", side_effect=failure) as call:
            with self.assertRaises(ai_assist.GeminiError) as cm:
                ai_assist.call_gemini_native("secret", "system", "prompt")
        self.assertEqual(cm.exception.code, "quota")
        self.assertNotIn("sensitive-key", str(cm.exception))
        self.assertEqual(call.call_count, 1)

    def test_invalid_model_never_contacts_api(self):
        with patch.object(ai_assist.urllib.request, "urlopen") as call:
            with self.assertRaises(ai_assist.GeminiError):
                ai_assist.call_gemini_native("fake", "system", "prompt", model="evil.example/abc")
        call.assert_not_called()

    def test_truncated_response_is_rejected(self):
        response = FakeResponse({"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": '{"ok":'}]}}]})
        with patch.object(ai_assist.urllib.request, "urlopen", return_value=response):
            with self.assertRaises(ai_assist.GeminiError) as cm:
                ai_assist.call_gemini_native("fake", "system", "prompt")
        self.assertEqual(cm.exception.code, "truncated")

    def test_batch_questions_partial_and_dedup(self):
        skills = build_assessment(SAMPLE_JD, SAMPLE_RESUME).skills[:3]
        entries = [(answer_key(s.name, s.questions[0].prompt), s, s.questions[0]) for s in skills]
        response = {"questions": [
            {"id": 0, "question": "Explain how you validated this implementation."},
            {"id": 0, "question": "Duplicate item."},
            {"id": 1, "question": "Explain how you validated this implementation."},
            {"id": 99, "question": "Invalid id."},
            {"id": 2, "question": "Which failure mode did you investigate?"}
        ]}
        with patch.object(ai_assist, "call_gemini_native", return_value=json.dumps(response)) as call:
            result = ai_assist.generate_batch_questions(entries, "fake", ai_assist.GEMINI_MODEL, "Mid")
        self.assertEqual(call.call_count, 1)
        self.assertEqual(set(result), {entries[0][0], entries[2][0]})

    def test_old_model_is_migrated(self):
        self.assertEqual(ai_assist.normalize_model("models/gemini-2.5-flash"), ai_assist.GEMINI_MODEL)

    def test_bad_structured_json_rejected(self):
        for malformed in ("", "[1,2]", "{bad}", '{"incomplete":'):
            with self.subTest(malformed=malformed), self.assertRaises(ai_assist.GeminiError):
                ai_assist.parse_json_object(malformed)


if __name__ == "__main__":
    unittest.main()
