from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.agentic.graph import run_agentic_rag
from src.rag.rag_pipeline import RAGPipeline

QUESTIONS_PATH = Path("data/evaluation/agentic_benchmark_questions.json")
RESULTS_PATH = Path("results/agentic_vs_classic/raw_results.json")

VARIANTS = ["classic", "agentic_doc_only", "agentic_full"]


def load_questions(limit: int | None = None) -> list[dict]:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    return questions[:limit] if limit else questions


def load_existing_results() -> dict:
    if RESULTS_PATH.exists():
        content = RESULTS_PATH.read_text(encoding="utf-8").strip()
        if content:
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                print(f" {RESULTS_PATH} est corrompu/illisible, on repart de zéro.")
                return {}
    return {}


def save_results(results: dict) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def run_classic(pipeline: RAGPipeline, question: str) -> dict:
    out = pipeline.ask(question)
    return {
        "answer": out["answer"],
        "sources": out["sources"],
        "context_text": out.get("context_text", ""),
        "duration_s": out["duration_s"],
        "llm_calls": out["llm_calls"],
        "prompt_tokens": out["prompt_tokens"],
        "completion_tokens": out["completion_tokens"],
        "total_tokens": out["total_tokens"],
    }


def run_agentic(question: str, allowed_agents: list[str] | None) -> dict:
    out = run_agentic_rag(question, allowed_agents=allowed_agents)
    return {
        "answer": out["answer"],
        "sources": out["sources"],
        "context_text": out.get("context_text", ""),
        "duration_s": out["duration_s"],
        "llm_calls": out["llm_calls"],
        "prompt_tokens": out["prompt_tokens"],
        "completion_tokens": out["completion_tokens"],
        "total_tokens": out["total_tokens"],
        "revision_count": out.get("revision_count", 0),
        "trace_steps": len(out.get("trace", [])),
        "error": out.get("error"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Limiter à N questions (test rapide)")
    parser.add_argument(
        "--skip",
        nargs="*",
        default=[],
        choices=VARIANTS,
        help="Variantes à ignorer (ex: --skip agentic_full)",
    )
    args = parser.parse_args()

    questions = load_questions(limit=args.limit)
    results = load_existing_results()

    print(f"Chargement du pipeline RAG classique...")
    pipeline = RAGPipeline()

    total_steps = len(questions) * len([v for v in VARIANTS if v not in args.skip])
    done_steps = 0

    for q in questions:
        qid = q["id"]
        results.setdefault(qid, {"question": q["question"], "category": q["category"],
                                  "complexity": q["complexity"], "runs": {}})

        for variant in VARIANTS:
            if variant in args.skip:
                continue
            if variant in results[qid]["runs"]:
                done_steps += 1
                continue  

            print(f"\n[{qid} / {variant}] \"{q['question'][:70]}...\"")
            print(f"  (étape {done_steps + 1}/{total_steps})")

            try:
                if variant == "classic":
                    run_result = run_classic(pipeline, q["question"])
                elif variant == "agentic_doc_only":
                    run_result = run_agentic(q["question"], allowed_agents=["doc_agent"])
                else:  # agentic_full
                    run_result = run_agentic(q["question"], allowed_agents=None)
            except Exception as exc:
                run_result = {"error": str(exc)}
                print(f"   Erreur : {exc}")

            results[qid]["runs"][variant] = run_result
            save_results(results)  
            done_steps += 1

            print(f"  terminé en {run_result.get('duration_s', 0):.1f}s "
                  f"({run_result.get('llm_calls', '?')} appels LLM, "
                  f"{run_result.get('total_tokens', '?')} tokens)")

    print(f"\nTerminé. Résultats sauvegardés dans {RESULTS_PATH}")


if __name__ == "__main__":
    main()