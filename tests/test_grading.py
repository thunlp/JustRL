"""CPU-only regression tests for the evaluation script."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


GRADE_PATH = Path(__file__).resolve().parents[1] / "evals" / "grade.py"


class GradingTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Mock()
        self.verifier = Mock()
        modules = {
            "pandas": SimpleNamespace(),
            "utils": SimpleNamespace(grade_answer_verl=lambda response, gt: False),
            "transformers": SimpleNamespace(AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda name: self.tokenizer)),
            "vllm": SimpleNamespace(LLM=lambda **kwargs: self.verifier, SamplingParams=Mock()),
        }
        spec = importlib.util.spec_from_file_location("grade", GRADE_PATH)
        self.grade = importlib.util.module_from_spec(spec)
        with patch.dict("sys.modules", modules):
            spec.loader.exec_module(self.grade)

    def test_jsonl_preserves_prompt_for_model_verifier(self):
        question = "What is twice three?"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "math_t0.7_p0.9_n2-MNT32.jsonl"
            rows = [
                {"example_id": 0, "prompt": question, "answer": "6", "response": str(i)}
                for i in range(2)
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.tokenizer.apply_chat_template.side_effect = lambda messages, **kwargs: messages[0]["content"]
            self.verifier.generate.return_value = [
                SimpleNamespace(outputs=[SimpleNamespace(text="A")]),
                SimpleNamespace(outputs=[SimpleNamespace(text="B")]),
            ]
            result = self.grade.grade_file(path)

        prompts = self.verifier.generate.call_args.args[0]
        self.assertEqual(len(prompts), 2)
        for prompt in prompts:
            self.assertIn(question, prompt)
            self.assertNotIn("reply with either CORRECT, INCORRECT, or INVALID", prompt)
        self.assertEqual(result["mean_score"], 0.5)

    def test_jsonl_accepts_legacy_question_field(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.jsonl"
            path.write_text(json.dumps({
                "example_id": 0, "question": "What is 2+2?", "answer": "4", "response": "4",
            }) + "\n")
            result = self.grade.process_jsonl_file(path)
        self.assertEqual(result[0]["question"], "What is 2+2?")


if __name__ == "__main__":
    unittest.main()
