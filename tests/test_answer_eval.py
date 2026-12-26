import json

import pytest

from sherdoc.answer_eval import (ResultFile, collect_answers, count_changed, get_settings, judge_all,
                                 load_questions, summarise)
from sherdoc.judge import build_judge_prompt, parse_verdict
from sherdoc.llm import LLMReply
from sherdoc.pipeline import RAGPipeline
from sherdoc.prompting import PROMPT_VARIANTS, REFUSAL


class FakeLLM:
    """Returns a fixed reply and counts its calls, so no model is needed."""
    context_window = 4096
    max_output_tokens = 100
    temperature = None

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def generate(self, system, prompt):
        self.calls.append((system, self.temperature))
        return LLMReply(self.reply)


@pytest.fixture
def pipe(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("The pump is blocked when the error code is E42.")
    pipeline = RAGPipeline(embedder="hashing", llm="stub")
    pipeline.ingest(str(doc))
    pipeline._llm = FakeLLM("The pump is blocked [1].")
    return pipeline


def answer(question="q", text="Yes [1].", answerable=True, refused=False, problems=()):
    return {"question": question, "answer": text, "answerable": answerable,
            "refused": refused, "problems": list(problems)}


@pytest.mark.parametrize("reply, expected", [
    ("The claim matches.\nVERDICT: SUPPORTED", True),
    ("One claim is missing.\nVERDICT: UNSUPPORTED", False),
    ("**Verdict: Unsupported.**", False),
    ("VERDICT: SUPPORTED\nWait, no.\nVERDICT: UNSUPPORTED", False),
    ("The answer looks supported to me.", None),
    ("", None),
])
def test_parse_verdict(reply, expected):
    assert parse_verdict(reply) is expected


def test_judge_sees_the_passages_and_the_answer(pipe):
    prompt = build_judge_prompt("What is E42?", "A blocked pump.", pipe.chunks)
    assert "error code is E42" in prompt and prompt.endswith("Answer to check: A blocked pump.")


def test_summary_counts_by_hand(tmp_path):
    answers = [
        answer("a", "Right [1]."),
        answer("b", "Wrong.", problems=["cites no passage"]),
        answer("c", REFUSAL, refused=True),                    # false refusal
        answer("d", REFUSAL, answerable=False, refused=True),  # correct refusal
        answer("e", "Made up [1].", answerable=False),         # should have refused, never judged
        answer("f", "Vague [1]."),
    ]
    verdicts = ResultFile(tmp_path / "v.jsonl")
    for question, text, supported in [("a", "Right [1].", True), ("b", "Wrong.", False), ("f", "Vague [1].", None)]:
        verdicts.add({"question": question, "answer": text, "supported": supported})
    assert summarise(answers, verdicts) == {
        "given": 3, "answerable": 4, "refused": 1, "unanswerable": 2,
        "faithful": 1, "unclear": 1, "warnings": 1}


def test_count_changed_separates_wording_from_flips():
    answers = [answer("same", "A"), answer("same", "A"),
               answer("reworded", "A"), answer("reworded", "B"),
               answer("flipped", "A"), answer("flipped", REFUSAL, refused=True)]
    assert count_changed(answers) == (2, 1)


def test_each_experiment_changes_one_thing():
    prompts, temperatures = get_settings("prompts"), get_settings("temperature")
    assert {s["prompt"] for s in prompts} == set(PROMPT_VARIANTS) and {s["temperature"] for s in prompts} == {0.0}
    assert {s["prompt"] for s in temperatures} == {"current"} and len(temperatures) == 6


def test_collect_uses_each_setting_and_skips_saved_answers(pipe, tmp_path):
    questions = [{"question": "What does E42 mean?", "answerable": True}]
    settings = get_settings("prompts")
    path = tmp_path / "answers.jsonl"
    collect_answers(pipe, questions, settings, ResultFile(path))
    assert pipe.llm.calls == [(prompt, 0.0) for prompt in PROMPT_VARIANTS.values()]
    collect_answers(pipe, questions, settings, ResultFile(path))  # reads the file again
    assert len(pipe.llm.calls) == 3


def test_judge_skips_refusals_and_repeated_answers(pipe, tmp_path):
    judge = FakeLLM("VERDICT: SUPPORTED")
    answers = [answer("q", "Same [1]."), answer("q", "Same [1]."), answer("q", REFUSAL, refused=True)]
    verdicts = ResultFile(tmp_path / "v.jsonl")
    judge_all(pipe, judge, answers, verdicts)
    assert len(judge.calls) == 1 and verdicts.rows[0]["supported"] is True


def test_questions_are_labelled(tmp_path):
    (tmp_path / "yes.json").write_text(json.dumps([{"question": "A?", "answer_snippet": "a"}]))
    (tmp_path / "no.json").write_text(json.dumps([{"question": "B?", "kind": "near"}]))
    questions = load_questions(tmp_path / "yes.json", tmp_path / "no.json")
    assert [q["answerable"] for q in questions] == [True, False]
