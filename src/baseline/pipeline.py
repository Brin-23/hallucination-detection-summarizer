"""Resumable per-example baseline pipeline with JSONL checkpoints."""
import json
from pathlib import Path
from .qa import generate_source_qas, rank_qas

def run_example(row, llm, factcc, output_dir: Path, max_iterations=6, max_qas=12):
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{row['id']}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    article, reference = row["article"], row["highlights"]
    summary = llm.generate("Summarize the following news article faithfully and concisely. Preserve key facts.\n\n" + article)
    qas = generate_source_qas(llm, article, max_qas)
    ranked = rank_qas(qas, summary)
    history = []
    for iteration in range(max_iterations + 1):
        checks = []
        for qa in ranked:
            answer = llm.generate(f"Answer the question using only the summary. If absent, answer NOT STATED.\nSUMMARY:\n{summary}\n\nQUESTION: {qa['question']}")
            # Preserve paper's QA comparison: source answer is premise, summary answer is claim.
            # FactCC.score returns P(CORRECT).
            score = factcc.score(qa["answer"], answer)
            checks.append({**qa, "summary_answer": answer, "factcc_score": score,
                           "flagged": score < 0.5})
        history.append({"iteration": iteration, "summary": summary, "checks": checks})
        flagged = [c for c in checks if c["flagged"]]
        if not flagged or iteration >= max_iterations:
            break
        target = flagged[0]
        summary = llm.generate(
            "Revise the summary to correct the following factual issue, using the source answer. Keep it concise and preserve supported information.\n"
            f"SUMMARY:\n{summary}\nQUESTION: {target['question']}\nCORRECT SOURCE ANSWER: {target['answer']}\n"
            "The key information is wrong or missing; revise the summary accordingly and add the supported information."
        )
        # Persist after each completed cycle so a disconnect never loses finished examples.
        path.write_text(json.dumps({"id": row["id"], "article": article, "reference": reference,
                                    "initial_summary": history[0]["summary"], "qas": ranked,
                                    "iterations": history}, ensure_ascii=False, indent=2), encoding="utf-8")
    result = {"id": row["id"], "article": article, "reference": reference,
              "initial_summary": history[0]["summary"], "qas": ranked, "iterations": history}
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
