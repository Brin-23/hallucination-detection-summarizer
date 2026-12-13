"""Strict adapter for Salesforce FactCC. Does not substitute another classifier."""
import os
import subprocess
import tarfile
from pathlib import Path
import urllib.request

FACTCC_REPO = "https://github.com/salesforce/factCC.git"
CHECKPOINT_URL = "https://storage.googleapis.com/sfr-factcc-data-research/factcc-checkpoint.tar.gz"

def fetch_factcc(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    code = root / "factCC"
    archive = root / "factcc-checkpoint.tar.gz"
    if not code.exists():
        subprocess.run(["git", "clone", "--depth", "1", FACTCC_REPO, str(code)], check=True)
    if not archive.exists():
        urllib.request.urlretrieve(CHECKPOINT_URL, archive)
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(root / "checkpoint", filter="data")
    return code, root / "checkpoint"

class FactCC:
    def __init__(self, code_dir: Path, checkpoint_dir: Path):
        self.code_dir, self.checkpoint_dir = code_dir, checkpoint_dir
        sys_path = str(code_dir)
        import sys
        if sys_path not in sys.path:
            sys.path.insert(0, sys_path)
        # The upstream package is old; probe its own loader and preserve a loud failure.
        try:
            from modeling.factcc_model import FactCCModel
            self.model = FactCCModel.from_pretrained(str(checkpoint_dir))
        except Exception as exc:
            raise RuntimeError(
                "Original Salesforce FactCC checkpoint could not be loaded by upstream code. "
                "No evaluator fallback was applied. Inspect checkpoint layout/API and pin compatible dependencies."
            ) from exc

    def score(self, source: str, claim: str) -> float:
        result = self.model.predict(source, claim)
        if isinstance(result, dict):
            for key in ("consistent", "entailment", "score", "probability"):
                if key in result:
                    value = result[key]
                    return float(value)
        if isinstance(result, (float, int)):
            return float(result)
        raise TypeError(f"Unrecognized upstream FactCC output: {type(result)}")
