"""Reference metrics. FactCC/BARTScore hooks are intentionally explicit."""
from rouge_score import rouge_scorer

def rouge_metrics(predictions, references):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = [scorer.score(ref, pred) for pred, ref in zip(predictions, references)]
    return {key: 100 * sum(s[key].fmeasure for s in scores) / max(1, len(scores))
            for key in ("rouge1", "rouge2", "rougeL")}

def bertscore_metrics(predictions, references, lang="en"):
    from bert_score import score
    _, _, f1 = score(predictions, references, lang=lang, verbose=False, batch_size=8)
    return {"bertscore_f1": float(f1.mean())}
