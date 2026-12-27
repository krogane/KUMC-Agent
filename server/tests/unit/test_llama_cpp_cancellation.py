from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.infra.llm.llama_cpp import LlamaCppLLM


class LlamaCppCancellationTests(unittest.TestCase):
    def test_stopping_criteria_observes_cancellation(self) -> None:
        token = CancellationToken()
        observed = {"stopped": False}

        class _StoppingCriteriaList(list):
            def __call__(self, input_ids, scores):  # noqa: ANN001
                return any(callback(input_ids, scores) for callback in self)

        class _Llama:
            def __init__(self, *, model_path: str) -> None:
                _ = model_path

            def create_chat_completion(self, **kwargs):  # noqa: ANN003
                token.cancel()
                criteria = kwargs["stopping_criteria"]
                observed["stopped"] = criteria([], [])
                return {"choices": [{"message": {"content": "late"}}]}

        module = types.ModuleType("llama_cpp")
        module.Llama = _Llama
        module.StoppingCriteriaList = _StoppingCriteriaList
        llm = LlamaCppLLM(model_path="model.gguf")

        with patch.dict(sys.modules, {"llama_cpp": module}, clear=False):
            with self.assertRaises(OperationCancelled):
                llm.generate(
                    system_prompt="system",
                    user_prompt="question",
                    temperature=0.0,
                    max_output_tokens=64,
                    cancel_token=token,
                )

        self.assertTrue(observed["stopped"])


if __name__ == "__main__":
    unittest.main()
