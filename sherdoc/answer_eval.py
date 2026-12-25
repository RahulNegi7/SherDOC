"""Evaluate the answers, not just the search: faithfulness, refusals, prompts and temperature.

Run one experiment at a time (needs `ollama serve` and both models pulled):
    python -m sherdoc.answer_eval judge --doc file.pdf
    python -m sherdoc.answer_eval prompts --doc file.pdf
    python -m sherdoc.answer_eval temperature --doc file.pdf --every 2

Answers and verdicts are saved in eval/results/. Running the same command again continues
where it stopped. Delete the file there to start again.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from .judge import judge_answer
from .llm import get_llm
from .pipeline import RAGPipeline
from .prompting import PROMPT_VARIANTS

TEMPERATURES = [0.0, 1.0]  # the most repeatable setting against a clearly random one
REPEATS = 3  # the same question again, to see how much the answer changes


def load_json(path: str) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_questions(answerable: str, unanswerable: str) -> list[dict]:
    """One list, where each question says whether the document answers it."""
    return ([{"question": q["question"], "answerable": True} for q in load_json(answerable)]
            + [{"question": q["question"], "answerable": False} for q in load_json(unanswerable)])


def get_settings(experiment: str) -> list[dict]:
    """The settings to compare. Only one thing changes within an experiment."""
    if experiment == "prompts":
        # Temperature 0, so that differences come from the prompt and not from random sampling.
        return [{"prompt": name, "temperature": 0.0, "repeat": 1} for name in PROMPT_VARIANTS]
    return [{"prompt": "current", "temperature": t, "repeat": r}
            for t in TEMPERATURES for r in range(1, REPEATS + 1)]


class ResultFile:
    """One JSON object per line, written as soon as it is ready, so a crash loses nothing."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        self.rows = [json.loads(line) for line in lines]

    def add(self, row: dict) -> None:
        self.rows.append(row)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def find(self, **wanted) -> dict | None:
        return next((r for r in self.rows if all(r[key] == value for key, value in wanted.items())), None)


def collect_answers(pipe: RAGPipeline, questions: list[dict], settings: list[dict], results: ResultFile) -> None:
    for number, item in enumerate(questions, 1):
        for setting in settings:
            if results.find(question=item["question"], **setting):
                continue
            pipe.llm.temperature = setting["temperature"]
            ans = pipe.ask(item["question"], system_prompt=PROMPT_VARIANTS[setting["prompt"]])
            results.add({**item, **setting, "answer": ans.text, "refused": ans.refused,
                         "problems": ans.problems, "pages": [c.page for c in ans.sources]})
        print(f"  answered {number}/{len(questions)}", flush=True)


def judge_all(pipe: RAGPipeline, judge_llm, answers: list[dict], verdicts: ResultFile) -> None:
    """Judge the answers to answerable questions. The same text is judged only once."""
    todo = [a for a in answers if a["answerable"] and not a["refused"]]
    for number, a in enumerate(todo, 1):
        if verdicts.find(question=a["question"], answer=a["answer"]):
            continue
        passages = pipe.retriever.search(a["question"], k=4)  # the same passages the answer was based on
        supported, reasoning = judge_answer(judge_llm, a["question"], a["answer"], passages)
        verdicts.add({"question": a["question"], "answer": a["answer"],
                      "supported": supported, "reasoning": reasoning})
        print(f"  judged {number}/{len(todo)}", flush=True)


def summarise(answers: list[dict], verdicts: ResultFile) -> dict:
    """Counts for one setting. Faithfulness covers only the questions the document answers:
    refusals claim nothing, and any answer to an unanswerable question is already a failure."""
    answerable = [a for a in answers if a["answerable"]]
    unanswerable = [a for a in answers if not a["answerable"]]
    given = [a for a in answerable if not a["refused"]]
    verdict_list = [verdicts.find(question=a["question"], answer=a["answer"])["supported"] for a in given]
    return {
        "given": len(given), "answerable": len(answerable),
        "refused": sum(a["refused"] for a in unanswerable), "unanswerable": len(unanswerable),
        "faithful": verdict_list.count(True), "unclear": verdict_list.count(None),
        "warnings": sum(bool(a["problems"]) for a in answers),
    }


def count_changed(answers: list[dict]) -> tuple[int, int]:
    """How many questions got different wording, and how many flipped between answering and refusing."""
    by_question = defaultdict(list)
    for a in answers:
        by_question[a["question"]].append(a)
    wording = sum(len({a["answer"] for a in group}) > 1 for group in by_question.values())
    flipped = sum(len({a["refused"] for a in group}) > 1 for group in by_question.values())
    return wording, flipped


def print_table(experiment: str, answers: list[dict], verdicts: ResultFile) -> None:
    column = "prompt" if experiment == "prompts" else "temperature"
    groups = defaultdict(list)
    for a in answers:
        groups[a[column]].append(a)
    print(f"\n| {column.capitalize()} | Answered (document has it) | Refused (document lacks it) "
          "| Faithful, of those answered | Unclear verdicts | Answers with a warning |")
    print("|---|---|---|---|---|---|")
    for name, group in groups.items():
        s = summarise(group, verdicts)
        print(f"| {name} | {s['given']}/{s['answerable']} | {s['refused']}/{s['unanswerable']} "
              f"| {s['faithful']}/{s['given']} | {s['unclear']} | {s['warnings']} |")
    if experiment == "temperature":
        print(f"\nOver {REPEATS} runs of each question:")
        for name, group in groups.items():
            wording, flipped = count_changed(group)
            print(f"  temperature {name}: wording changed for {wording} questions, "
                  f"{flipped} switched between answering and refusing")


def check_judge(pipe: RAGPipeline, judge_llm, examples: list[dict]) -> None:
    """Score the judge on answers whose correct verdict is already known."""
    caught = accepted = 0
    wrong_total = sum(not e["supported"] for e in examples)
    for e in examples:
        passages = pipe.retriever.search(e["question"], k=4)
        verdict, reasoning = judge_answer(judge_llm, e["question"], e["answer"], passages)
        if verdict == e["supported"]:
            caught += not e["supported"]
            accepted += e["supported"]
        else:
            print(f"\nJUDGE WAS WRONG (said {verdict}, should be {e['supported']}): {e['answer']}\n{reasoning}")
    print(f"\nWrong answers caught: {caught}/{wrong_total}")
    print(f"Right answers accepted: {accepted}/{len(examples) - wrong_total}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["judge", "prompts", "temperature"])
    ap.add_argument("--doc", required=True)
    ap.add_argument("--answerable", default="eval/nist_ai_rmf_questions.json")
    ap.add_argument("--unanswerable", default="eval/nist_ai_rmf_unanswerable.json")
    ap.add_argument("--judge-examples", default="eval/judge_check.json")
    ap.add_argument("--every", type=int, default=1, help="use every Nth question, for a quicker run")
    ap.add_argument("--model", default="llama3.2", help="Ollama model that answers")
    ap.add_argument("--judge-model", default="qwen2.5:7b", help="Ollama model that judges; use a different one")
    ap.add_argument("--out", default="eval/results", help="folder for answers and verdicts")
    args = ap.parse_args()

    pipe = RAGPipeline(llm="ollama", llm_model=args.model)
    print(f"{pipe.ingest(args.doc)} chunks")
    judge_llm = get_llm("ollama", args.judge_model, temperature=0.0, max_output_tokens=400)
    if args.experiment == "judge":
        check_judge(pipe, judge_llm, load_json(args.judge_examples))
        return
    answers = ResultFile(Path(args.out) / f"{args.experiment}_answers.jsonl")
    verdicts = ResultFile(Path(args.out) / "verdicts.jsonl")
    questions = load_questions(args.answerable, args.unanswerable)[::args.every]
    collect_answers(pipe, questions, get_settings(args.experiment), answers)
    judge_all(pipe, judge_llm, answers.rows, verdicts)
    print_table(args.experiment, answers.rows, verdicts)


if __name__ == "__main__":
    main()
