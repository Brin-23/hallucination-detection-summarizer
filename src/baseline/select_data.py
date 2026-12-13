"""Create stable development/test selections and persist original dataset IDs."""
import json, random
from pathlib import Path

def select_rows(dataset, output: Path, seed=23075, dev_size=50, test_size=1000):
    rng = random.Random(seed)
    dev_idx = rng.sample(range(len(dataset["validation"])), dev_size)
    test_idx = rng.sample(range(len(dataset["test"])), test_size)
    dev = [dataset["validation"][i] for i in dev_idx]
    test = [dataset["test"][i] for i in test_idx]
    output.mkdir(parents=True, exist_ok=True)
    for name, rows, idx in (("dev", dev, dev_idx), ("test", test, test_idx)):
        payload = [{"split_index": i, "id": r["id"], "article": r["article"], "highlights": r["highlights"]}
                   for r, i in zip(rows, idx)]
        (output / f"{name}_selection.json").write_text(json.dumps(
            {"seed": seed, "dataset": "abisee/cnn_dailymail", "config": "3.0.0", "rows": payload},
            ensure_ascii=False, indent=2), encoding="utf-8")
    return dev, test
