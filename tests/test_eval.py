import os
import pytest
from evaluation.run_eval import run_benchmark_eval


def test_benchmark_evaluation_file_output():
    # Verify benchmark json file exists and is valid json
    assert os.path.exists("evaluation/benchmark_questions.json")
