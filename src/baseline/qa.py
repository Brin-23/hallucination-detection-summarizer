"""Answer-first question generation, heuristic filtering and ROUGE-1 ranking."""
import json
import re
from rouge_score import rouge_scorer

_ROUGE = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)

def parse_json_list(text: str):
    match = re.search(r"\[.*\]", text, flags=re.S)
    if match:
        try:
            value = json.loads(match.group())
        except json.JSONDecodeError:
            value = None
    else:
        value = None
    if value is None:
        # Recover complete entries even when the model closes an array containing
        # a malformed/truncated final element (a common constrained-output failure).
        start = text.find("[")
        if start < 0:
            raise ValueError(f"Model did not return a JSON list: {text[:300]}")
        decoder = json.JSONDecoder()
        value, cursor = [], start + 1
        while cursor < len(text):
            while cursor < len(text) and (text[cursor].isspace() or text[cursor] == ","):
                cursor += 1
            if cursor >= len(text) or text[cursor] == "]":
                break
            try:
                item, end = decoder.raw_decode(text, cursor)
            except json.JSONDecodeError:
                break
            value.append(item)
            cursor = end
        if not value:
            raise ValueError(f"Model returned no complete JSON list entries: {text[:300]}")
    if not isinstance(value, list):
        raise ValueError("Expected a JSON list")
    return value

def generate_source_qas(llm, article: str, max_count: int = 12):
    answers = parse_json_list(llm.generate(
        "Extract up to 12 short, independently verifiable factual answers from the article. "
        "Prioritize named entities, dates, numbers, events and actions. Return only a JSON array of strings.\n\n"
        f"ARTICLE:\n{article}"
    ))
    clean = []
    seen = set()
    for answer in answers:
        if not isinstance(answer, str):
            continue
        answer = " ".join(answer.split())
        key = answer.casefold()
        if len(answer.split()) >= 3 and key not in seen:
            clean.append(answer)
            seen.add(key)
    questions = parse_json_list(llm.generate(
        "For each answer, write one factual question whose answer is exactly that fact. "
        "Return only a JSON array of objects with keys question and answer, preserving order.\n\n"
        f"ANSWERS:\n{json.dumps(clean[:max_count], ensure_ascii=False)}"
    ))
    output = []
    for item in questions:
        if not isinstance(item, dict):
            continue
        q, a = item.get("question"), item.get("answer")
        if isinstance(q, str) and isinstance(a, str) and len(q.split()) >= 4 and len(a.split()) >= 3:
            output.append({"question": q.strip(), "answer": a.strip()})
    return output[:max_count]

def rank_qas(qas, summary):
    ranked = []
    for qa in qas:
        score = _ROUGE.score(summary, qa["question"] + " " + qa["answer"])["rouge1"].fmeasure
        ranked.append({**qa, "rouge1_f1": score})
    return sorted(ranked, key=lambda x: x["rouge1_f1"], reverse=True)
