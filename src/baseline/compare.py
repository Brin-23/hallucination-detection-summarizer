"""Matched-ID summary baselines and evaluation with resumable per-row JSON."""
import json
from pathlib import Path
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from .evaluate import rouge_metrics, bertscore_metrics

COMPARISON_MODELS = {
    "bart": "facebook/bart-large-cnn",
    "pegasus": "google/pegasus-cnn_dailymail",
}

def _save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def run_qwen_onepass(rows, llm, output_dir: Path):
    """Generate the plain Qwen summarizer baseline on exactly the selected IDs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for row in rows:
        path = output_dir / f"{row['id']}.json"
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
        else:
            summary = llm.generate(
                "Summarize the following news article faithfully and concisely. Preserve its key facts.\n\n"
                + row["article"]
            )
            result = {"id": row["id"], "article": row["article"],
                      "summary": summary, "reference": row["highlights"]}
            _save(path, result)
        results.append(result)
        print("Qwen one-pass", row["id"], "saved")
    return results

def run_seq2seq_baseline(rows, model_id: str, output_dir: Path, max_new_tokens=160):
    """Run BART/PEGASUS one at a time to fit a free Colab T4 memory budget."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / f"{row['id']}.json" for row in rows]
    # Resume completed generations without allocating model/GPU memory again.
    if all(path.exists() for path in paths):
        results = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        print(f"Loaded {len(results)} cached rows for {model_id}")
        return results
    # Pegasus fast-tokenizer conversion currently trips over some Colab protobuf
    # runtime/gencode combinations. The native SentencePiece tokenizer avoids it.
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, use_fast=not model_id.startswith("google/pegasus")
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_id, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    ).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    device = next(model.parameters()).device
    results = []
    try:
        for row in rows:
            path = output_dir / f"{row['id']}.json"
            if path.exists():
                result = json.loads(path.read_text(encoding="utf-8"))
            else:
                batch = tokenizer(row["article"], return_tensors="pt",
                                  truncation=True, max_length=1024)
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.inference_mode():
                    ids = model.generate(**batch, do_sample=False, num_beams=4,
                                         max_new_tokens=max_new_tokens)
                summary = tokenizer.decode(ids[0], skip_special_tokens=True)
                result = {"id": row["id"], "article": row["article"],
                          "summary": summary, "reference": row["highlights"]}
                _save(path, result)
            results.append(result)
            print(model_id, row["id"], "saved")
    finally:
        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results

@torch.inference_mode()
def bartscore_mean(model, tokenizer, sources, targets, batch_size=2, max_length=1024):
    """Mean per-target-token conditional log probability (BARTScore convention)."""
    device = next(model.parameters()).device
    scores = []
    for start in range(0, len(sources), batch_size):
        src = tokenizer(sources[start:start+batch_size], return_tensors="pt", padding=True,
                        truncation=True, max_length=max_length).to(device)
        tgt = tokenizer(targets[start:start+batch_size], return_tensors="pt", padding=True,
                        truncation=True, max_length=max_length).to(device)
        labels = tgt.input_ids.masked_fill(tgt.attention_mask == 0, -100)
        logits = model(**src, labels=labels).logits
        log_probs = logits.log_softmax(-1)
        safe_labels = labels.masked_fill(labels == -100, 0)
        token_logp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        mask = labels.ne(-100)
        scores.extend(((token_logp * mask).sum(1) / mask.sum(1).clamp_min(1)).float().cpu().tolist())
    return sum(scores) / max(1, len(scores))

def evaluate_system(name, records, factcc, bart_model=None, bart_tokenizer=None):
    sources = [r["article"] for r in records]
    predictions = [r["summary"] for r in records]
    references = [r["reference"] for r in records]
    scores = {}
    scores.update(rouge_metrics(predictions, references))
    scores.update(bertscore_metrics(predictions, references))
    consistency = [factcc.score(src, pred) for src, pred in zip(sources, predictions)]
    scores["factcc_correct_probability"] = sum(consistency) / max(1, len(consistency))
    if bart_model is not None:
        scores["bartscore_source_to_summary"] = bartscore_mean(bart_model, bart_tokenizer, sources, predictions)
    return {"system": name, "n": len(records), "scores": scores,
            "per_example": [{"id": r["id"], "factcc_correct_probability": s}
                            for r, s in zip(records, consistency)]}
