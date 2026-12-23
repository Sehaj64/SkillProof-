import unittest
from unittest.mock import patch

from skillproof.assessment import build_assessment, score_answer, score_assessment
from skillproof.report import assessment_coverage
from skillproof.sample_data import SAMPLE_JD, SAMPLE_RESUME, SAMPLE_ANSWERS
from skillproof import ai_assist


class LowCreditTests(unittest.TestCase):
    def setUp(self):
        self.assessment = build_assessment(SAMPLE_JD, SAMPLE_RESUME)

    def test_sample_rubric(self):
        result = score_assessment(self.assessment, SAMPLE_ANSWERS)
        self.assertTrue(result.skill_results)
        for s in result.skill_results:
            self.assertLessEqual(s.depth_score, 20)
            self.assertEqual(s.total_score, s.resume_evidence_score + s.assessment_score + s.depth_score + s.confidence_score)
            self.assertLessEqual(s.total_score, 100)

    def test_empty_coverage(self):
        self.assertEqual(assessment_coverage(score_assessment(self.assessment, {})), 0)

    def test_invalid_audit_falls_back(self):
        answer = "I tested the implementation."
        self.assertEqual(score_answer(answer, (), {"assessment_score": 999, "depth_score": 25, "confidence_score": 100}), score_answer(answer, ()))

    def test_valid_audit_obeys_caps(self):
        self.assertEqual(score_answer("answer", (), {"assessment_score": 45, "depth_score": 20, "confidence_score": 10})[:3], (45, 20, 10))

    def test_batch_uses_exact_question_once(self):
        skill = self.assessment.skills[0]
        question = skill.questions[0]
        response = '{"audits":[{"id":0,"assessment_score":30,"depth_score":15,"confidence_score":8}]}'
        with patch.object(ai_assist, "call_gemini_native", return_value=response) as mock:
            result = ai_assist.generate_batch_answer_audit([("k", skill, question, "exact question", "answer")], "fake", "model", "Junior")
        self.assertEqual(result["k"]["depth_score"], 15)
        self.assertEqual(mock.call_count, 1)
        self.assertIn("exact question", mock.call_args.args[2])


if __name__ == "__main__":
    unittest.main()
