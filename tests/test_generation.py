from types import SimpleNamespace

import pytest

from sherdoc.answer_checks import cited_numbers, find_problems, is_refusal
from sherdoc.chunking import Chunk
from sherdoc.llm import LLMReply
from sherdoc.pipeline import RAGPipeline
from sherdoc.prompting import REFUSAL, SYSTEM_PROMPT, build_prompt, estimate_tokens, fit_passages


def make_passages(count, length=300):
    return [Chunk(i, f"passage {i} ".ljust(length, "x"), "doc.txt", i + 1) for i in range(count)]


class FakeLLM:
    """Returns a fixed reply and remembers the prompt, so no model is needed."""
    max_output_tokens = 100

    def __init__(self, reply, context_window=4096):
        self.reply = reply
        self.context_window = context_window
        self.prompt = None

    def generate(self, system, prompt):
        self.prompt = prompt
        return self.reply


def pipeline_with(llm, passages):
    pipe = RAGPipeline(embedder="hashing", llm="stub")
    pipe._llm = llm
    pipe.retriever = SimpleNamespace(search=lambda question, k, mode, search_filter: passages[:k])
    return pipe


def test_prompt_numbers_passages_from_one():
    prompt = build_prompt("Why?", make_passages(2))
    assert "[1] (page 1) passage 0" in prompt and "[2] (page 2) passage 1" in prompt
    assert prompt.endswith("Question: Why?")


def test_cited_numbers_reads_single_and_grouped_citations():
    assert cited_numbers("A [2]. B [1][3]. C [3, 4]. Not one: [x] or 5.") == [1, 2, 3, 4]


def test_refusal_must_be_the_whole_answer():
    assert is_refusal(REFUSAL)
    assert is_refusal("I don\u2019t know based on the provided document")
    assert not is_refusal(REFUSAL + " However, it is probably 7 [1].")


def test_good_answer_and_refusal_have_no_problems():
    assert find_problems("Water is wet [1].", passage_count=4, cut_off=False) == []
    assert find_problems(REFUSAL, passage_count=4, cut_off=False) == []


@pytest.mark.parametrize("text, cut_off, expected", [
    ("Water is wet.", False, "cites no passage"),
    ("Water is wet [1][9].", False, "do not exist: [9]"),
    ("Water is wet [0].", False, "do not exist: [0]"),
    ("Water is wet [1].\n\n" + REFUSAL, False, "also says it does not know"),
    ("Water is [1]", True, "cut off"),
    ("", False, "no text"),
])
def test_problems_are_reported(text, cut_off, expected):
    problems = find_problems(text, passage_count=4, cut_off=cut_off)
    assert len(problems) == 1 and expected in problems[0]


def test_empty_answer_that_ran_out_of_tokens_reports_both():
    # Gemini can spend the whole token limit on thinking and return no text.
    problems = find_problems("", passage_count=4, cut_off=True)
    assert "cut off" in problems[0] and "no text" in problems[1]


def test_fit_drops_lowest_ranked_passages_first():
    passages = make_passages(4)
    needed_for_two = estimate_tokens(SYSTEM_PROMPT + build_prompt("Why?", passages[:2]))
    kept = fit_passages("Why?", passages, context_window=needed_for_two + 100, max_output_tokens=100)
    assert kept == passages[:2]


def test_fit_keeps_everything_when_there_is_room():
    passages = make_passages(4)
    assert fit_passages("Why?", passages, context_window=4096, max_output_tokens=100) == passages


def test_fit_fails_clearly_when_nothing_fits():
    with pytest.raises(ValueError, match="do not fit"):
        fit_passages("Why?", make_passages(1), context_window=150, max_output_tokens=100)


def test_ask_warns_about_a_citation_that_does_not_exist():
    ans = pipeline_with(FakeLLM(LLMReply("It is 7 [9].")), make_passages(4)).ask("What is it?")
    assert not ans.refused and "[9]" in ans.problems[0]


def test_ask_recognises_a_refusal():
    ans = pipeline_with(FakeLLM(LLMReply(REFUSAL)), make_passages(4)).ask("What is it?")
    assert ans.refused and ans.problems == []


def test_ask_says_when_passages_were_left_out():
    passages = make_passages(4)
    window = estimate_tokens(SYSTEM_PROMPT + build_prompt("Why?", passages[:3])) + FakeLLM.max_output_tokens
    llm = FakeLLM(LLMReply("Yes [1]."), context_window=window)
    ans = pipeline_with(llm, passages).ask("Why?")
    assert len(ans.sources) == 3 and "[4]" not in llm.prompt
    assert "3 of 4" in ans.problems[0]


def test_ask_refuses_without_calling_the_llm_when_nothing_is_found():
    llm = FakeLLM(LLMReply("should not be used"))
    ans = pipeline_with(llm, []).ask("Why?")
    assert ans.refused and llm.prompt is None
