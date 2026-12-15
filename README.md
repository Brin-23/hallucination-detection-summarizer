# CNN/DailyMail Hallucination Detection Reproduction

An open-weight, no-paid-API implementation of the paper's answer-first QA, ROUGE-1 ranking, FactCC evaluation, and iterative correction pipeline. Runs in Google Colab with Qwen2.5-7B-Instruct in 4-bit mode.

## Quick start (Google Colab)

1. Open `notebooks/cnn_dailymail_reproduction.ipynb` in Colab and select a GPU runtime. GPU availability and session limits depend on Colab's current free offering.
2. Run setup/install and the preflight cell. It checks CUDA, model loading, dataset version, and the Hugging Face FactCC checkpoint before experiments.
3. Run the 5-example smoke test first. Results are written to `outputs/cnn_dm/`; intermediate JSONL checkpoints can be resumed.
4. Set `RUN_MODE = "dev50"` to save 50 fixed development IDs and tune only on that split.
5. Set `RUN_MODE = "test1000"` for the fixed 1,000-example test set after choosing settings. This test split is independent of development IDs.
6. Download the output folder before ending the Colab session, or mount Drive and set `OUTPUT_DIR` to a Drive path.

No API key or paid inference service is used. The notebook downloads public weights and dataset files. The paper's GPT-3.5 use is replaced with Qwen2.5-7B-Instruct as requested.

## Reproduction choices and limitations

- Dataset: `abisee/cnn_dailymail`, config/version `3.0.0`.
- Qwen: Transformers, 4-bit NF4 bitsandbytes, greedy decoding (`do_sample=False`, `temperature` omitted).
- QA generation is answer-first; simple length/duplicate/overlap heuristics are explicit in `src/baseline/qa.py`. ROUGE-1 F1 ranks QAs.
- FactCC: `manueldeprada/FactCC`, loaded with Hugging Face Transformers. Its model card describes it as a modern implementation of original FactCC; exact equivalence of its weights to the Salesforce archive has not been independently verified. The card reports `bsd-3-clause-clear`; the resolved Hub commit SHA and license are recorded with run metadata. Labels are read from `config.id2label`, and the score is the model's `CORRECT` probability. The paper's QA comparison is retained by passing the source-derived answer as text and the summary-derived answer as claim.
- The original paper uses GPT-3.5-turbo, while this implementation uses Qwen. Outputs are not expected to match its table numerically.
- The paper does not publish full prompts, filtering thresholds, δ, sample IDs, or a complete run recipe. These are exposed and recorded as explicit implementation choices in config and per-run metadata.
- The paper recommends about six iterations; this implementation caps at six and stops early when all flagged QA claims are resolved or the configured consistency condition is met.
- FactCC loading and factual/contradictory pair sanity checks run before the pipeline. The pipeline fails loudly if loading, label mapping, license metadata, or sanity checks fail.
- BARTScore is reported as negative log likelihood using the public BARTScore model. BART and PEGASUS summarizer comparisons are supported by the notebook's optional baseline cell; they are not required for the five-example pipeline smoke test.
- Human evaluation is not automated; the paper does not specify annotator protocol/data.
- Dataset/model licenses are recorded in the notebook preflight. Check model card and checkpoint terms before redistribution.

## Repository layout

- `src/baseline/`: isolated reproduction baseline.
- `notebooks/cnn_dailymail_reproduction.ipynb`: Colab runbook.
- `configs/cnn_dm.json`: fixed seeds, sample sizes, model and pipeline settings.
- `outputs/`: generated run files (ignored by git).

## Matched comparisons

The Colab notebook generates one-pass Qwen, Qwen with the reproduced framework, BART (`facebook/bart-large-cnn`), and PEGASUS (`google/pegasus-cnn_dailymail`) on the same saved row IDs. It saves resumable per-example summaries and an aggregate `matched_metrics.json` under the run output directory. Metrics include ROUGE-1/2/L, BERTScore F1, mean FactCC `CORRECT` probability for source/summary, and a documented BARTScore variant computed as mean target-token log probability conditioned on the source using `facebook/bart-large-cnn`. This BARTScore implementation is not asserted to be numerically identical to every published BARTScore setup.

PEGASUS uses its native slow SentencePiece tokenizer to avoid protobuf generated-code/runtime mismatches found in some Colab images. Completed per-row baseline files are reused without reloading model weights, so the comparison cell can resume after an interruption.

For the planned study, run the five-example smoke set first, then `dev50` for configuration selection, and finally the independent `test1000` after settings are frozen. Compare paired per-example outputs on the same IDs; do not tune against the test set.

The baseline is kept in its own package so a later proposed method can be added alongside it without changing this pipeline.
