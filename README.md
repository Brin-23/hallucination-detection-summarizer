# CNN/DailyMail Hallucination Detection Reproduction

An open-weight, no-paid-API implementation of the paper's answer-first QA, ROUGE-1 ranking, FactCC evaluation, and iterative correction pipeline. Runs in Google Colab with Qwen2.5-7B-Instruct in 4-bit mode.

## Quick start (Google Colab)

1. Open `notebooks/cnn_dailymail_reproduction.ipynb` in Colab and select a GPU runtime. GPU availability and session limits depend on Colab's current free offering.
2. Run setup/install and the preflight cell. It checks CUDA, model loading, dataset version, and the original FactCC checkpoint before experiments.
3. Run the 5-example smoke test first. Results are written to `outputs/cnn_dm/`; intermediate JSONL checkpoints can be resumed.
4. Set `RUN_MODE = "dev50"` to save 50 fixed development IDs and tune only on that split.
5. Set `RUN_MODE = "test1000"` for the fixed 1,000-example test set after choosing settings. This test split is independent of development IDs.
6. Download the output folder before ending the Colab session, or mount Drive and set `OUTPUT_DIR` to a Drive path.

No API key or paid inference service is used. The notebook downloads public weights and dataset files. The paper's GPT-3.5 use is replaced with Qwen2.5-7B-Instruct as requested.

## Reproduction choices and limitations

- Dataset: `abisee/cnn_dailymail`, config/version `3.0.0`.
- Qwen: Transformers, 4-bit NF4 bitsandbytes, greedy decoding (`do_sample=False`, `temperature` omitted).
- QA generation is answer-first; simple length/duplicate/overlap heuristics are explicit in `src/baseline/qa.py`. ROUGE-1 F1 ranks QAs.
- FactCC: official Salesforce checkpoint archive, loaded through the original repository implementation. It evaluates source-document/summary-sentence pairs; for QA checks, source answer and summary answer are compared as source/claim text. The original paper's phrasing of FactCC input is ambiguous.
- The original paper uses GPT-3.5-turbo, while this implementation uses Qwen. Outputs are not expected to match its table numerically.
- The paper does not publish full prompts, filtering thresholds, δ, sample IDs, or a complete run recipe. These are exposed and recorded as explicit implementation choices in config and per-run metadata.
- The paper recommends about six iterations; this implementation caps at six and stops early when all flagged QA claims are resolved or the configured consistency condition is met.
- FactCC checkpoint compatibility is verified at runtime. The pipeline will fail loudly rather than substitute a different evaluator.
- BARTScore is reported as negative log likelihood using the public BARTScore model. BART and PEGASUS summarizer comparisons are supported by the notebook's optional baseline cell; they are not required for the five-example pipeline smoke test.
- Human evaluation is not automated; the paper does not specify annotator protocol/data.
- Dataset/model licenses are recorded in the notebook preflight. Check model card and checkpoint terms before redistribution.

## Repository layout

- `src/baseline/`: isolated reproduction baseline.
- `notebooks/cnn_dailymail_reproduction.ipynb`: Colab runbook.
- `configs/cnn_dm.json`: fixed seeds, sample sizes, model and pipeline settings.
- `outputs/`: generated run files (ignored by git).

The baseline is kept in its own package so a later proposed method can be added alongside it without changing this pipeline.
