"""Hugging Face Transformers adapter for the third-party FactCC port.

The model card describes this as a modern implementation of Salesforce FactCC.
Exact equivalence of its weights to the inaccessible Salesforce archive has not
been independently established. The adapter returns P(CORRECT), never a proxy.
"""
from dataclasses import asdict, dataclass
import torch
from huggingface_hub import model_info
from transformers import AutoModelForSequenceClassification, AutoTokenizer

FACTCC_MODEL_ID = "manueldeprada/FactCC"
FACTCC_REVISION = "main"  # resolve and record the immutable commit at runtime

@dataclass
class FactCCProvenance:
    model_id: str
    revision: str
    license: str | None
    correct_label_id: int
    incorrect_label_id: int

    def as_dict(self):
        return asdict(self)

class FactCC:
    def __init__(self, model_id=FACTCC_MODEL_ID, revision=FACTCC_REVISION, device=None):
        info = model_info(model_id, revision=revision)
        self.revision = info.sha
        self.license = (info.card_data or {}).get("license")
        if self.license not in {"bsd-3-clause-clear", "bsd-3-clause"}:
            raise RuntimeError(f"Unexpected or missing FactCC license metadata: {self.license!r}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=self.revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=self.revision)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device).eval()
        labels = {int(k): str(v).upper() for k, v in self.model.config.id2label.items()}
        label_to_id = {v: k for k, v in labels.items()}
        if "CORRECT" not in label_to_id or "INCORRECT" not in label_to_id:
            raise RuntimeError(f"Expected CORRECT/INCORRECT labels, got {labels}")
        self.correct_id = label_to_id["CORRECT"]
        self.incorrect_id = label_to_id["INCORRECT"]
        if self.correct_id == self.incorrect_id:
            raise RuntimeError("FactCC CORRECT and INCORRECT labels resolve to the same id")
        self.provenance = FactCCProvenance(model_id, self.revision, self.license,
                                           self.correct_id, self.incorrect_id)

    @torch.inference_mode()
    def score(self, source: str, claim: str) -> float:
        """Return model probability for CORRECT on (source, claim)."""
        batch = self.tokenizer(source, claim, max_length=512, padding="max_length",
                               truncation="only_first", return_tensors="pt")
        batch = {k: v.to(self.device) for k, v in batch.items()}
        probabilities = self.model(**batch).logits.softmax(dim=-1)[0]
        return float(probabilities[self.correct_id].item())

    def self_test(self):
        source = ("The US reported over 637,000 confirmed Covid-19 cases and over 30,826 deaths. "
                  "The White House said some states could reopen this month.")
        factual_claim = "The US reported over 637,000 confirmed Covid-19 cases and over 30,826 deaths."
        contradictory_claim = "The US reported over 637,000 confirmed Covid-19 cases and zero deaths."
        factual = self.score(source, factual_claim)
        contradictory = self.score(source, contradictory_claim)
        if factual <= contradictory:
            raise RuntimeError(
                "FactCC sanity check failed: CORRECT probability for the factual pair did not exceed "
                "the contradictory pair. Check model revision, label mapping, and input formatting."
            )
        return {"factual_correct_probability": factual,
                "contradictory_correct_probability": contradictory,
                "provenance": self.provenance.as_dict()}
