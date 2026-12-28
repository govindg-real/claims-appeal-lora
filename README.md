# Healthcare Claims Denial Extraction — LoRA Fine-Tuning (`Qwen2.5-3B-Instruct`)

Fine-tuned an open-source `Qwen2.5-3B-Instruct` model using 4-bit QLoRA (`r=16`) in PyTorch and Hugging Face to extract structured CARC denial codes, reasons, next actions, and PII flags from de-identified hospital insurance denial call transcripts—designed for air-gapped, on-prem inference.

## Benchmark Results (Held-Out Unseen Eval Set, n = 25)

| Model | Strict JSON Validity | CARC Code Exact Match | Avg Inference Latency (T4 GPU) |
| :--- | :---: | :---: | :---: |
| **Base `Qwen2.5-3B-Instruct`** | 4.0% | 0.0% | 6,527 ms |
| **Fine-Tuned LoRA (`r=16`)** | **100.0%** | **84.0%** | **5,437 ms** |

*Note on Base Model Failure Mode:* The base model frequently wrapped outputs in markdown fences (```` ```json ````) or conversational filler, failing strict `json.loads()` parsing. LoRA fine-tuning eliminated schema drift, cut average latency by ~1.1s (16.7% faster) due to concise output generation, and achieved 84.0% exact-match CARC accuracy on unseen phrasings.

## The Data
- **Training Set (`train.jsonl`):** 120 de-identified synthetic insurance denial call transcripts spanning 8 common CARC denial codes (`CO-16`, `CO-29`, `CO-97`, `CO-197`, `CO-45`, `CO-50`, `OA-23`, `CO-22`), with randomized PII redaction tokens (`[REDACTED_NAME]`, `[REDACTED_ID]`, `[REDACTED_DOB]`).
- **Evaluation Set (`eval.jsonl`):** 25 completely unseen transcripts written with distinct clinical procedures, payer phrasings, and denial scenarios to prevent data leakage and test true generalization.

## How I Measured It
- Ran an automated evaluation harness (`claims_lora_finetune.ipynb`) comparing the 4-bit quantized base model against the PEFT LoRA adapter (`r=16`, `lora_alpha=32`, targeting `q_proj`, `k_proj`, `v_proj`, `o_proj`, trained for 3 epochs on a Linux T4 GPU).
- Evaluated **Strict JSON Validity** (raw output parseable via `json.loads()` with zero post-processing), **CARC Code Exact Match**, and **Average Latency (ms)**.

## What I'd Do Differently Next
1. **Real ASR Data & Noise Robustness:** Train on real speech-to-text transcripts (e.g., Whisper) to handle telephony audio artifacts, speaker interruptions, and payer-specific jargon.
2. **Error Analysis on the Remaining 16%:** Inspect the 4 missed unseen CARC predictions to add targeted edge-case examples and expand training diversity.
3. **Production On-Prem Serving:** Merge the LoRA weights and serve locally via `vLLM` with prefix caching and guided JSON decoding (Outlines/XGrammar) to push latency under 300ms for real-time voice-agent pipelines.
