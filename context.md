# SNA Whisper ASR — Context for Next Iteration

This document summarizes the capstone Whisper fine-tuning work, parameters used, issues fixed, and **recommended settings for the next training run** using **`metadata_normalized.csv`** (lowercase, punctuation stripped, apostrophe/grave preserved for Shona).

---

## Goal

- Fine-tune **Whisper** for **Shona** ASR with **English code-switching** (speakers mix Shona and English in one utterance).
- Base model: **`unsloth/whisper-large-v3-turbo`** (LoRA, not full fine-tune).
- Target metric (report): **eval WER &lt; 30%** on a held-out set. The first full run landed at **~54% raw eval WER**; normalization of labels + eval strategy should move reported numbers closer to a fair “content” WER.

---

## Data layout

- Single directory on Modal volume **`sna-data-vol`**, mounted at **`/data`**:
  - **`/data/wav_normalised/metadata.csv`** — original transcriptions (casing + punctuation).
  - **`/data/wav_normalised/metadata_normalized.csv`** — **normalized** transcriptions (implemented locally; use this for the next run).
- CSV columns used: **`file_name`**, **`transcription`** (others ignored for training).
- Audio: **`*.wav`** next to the CSV (e.g. `sna_12345.wav`).

Normalization script (local): **`normalize_metadata_transcripts.py`**  
- Lowercase; strip punctuation; **keep** `'` , `’` (U+2019), and `` ` `` (grave, e.g. **n`anga**); keep letters + combining marks; collapse spaces.

---

## Main scripts

| Script | Purpose |
|--------|---------|
| `run_unsloth_whisper_finetune.py` | Modal GPU training: LoRA, Seq2SeqTrainer, WER, checkpoints, processed dataset cache |
| `run_unsloth_whisper_inference.py` | Modal inference: load LoRA, transcribe WAV; `--my-samples` + `--sample-files` for ad-hoc files without CSV refs |
| `normalize_metadata_transcripts.py` | Build `metadata_normalized.csv` from `metadata.csv` |

**Model outputs (Modal `sna-model-vol`, `/model`):**  
`/model/sna-whisper-asr/unsloth/<run_name>/lora/` — adapters + processor saves.

---

## First successful training run (reference)

- **Steps:** 2500 (example budget to save credits).
- **Approx eval WER (wandb summary):** **54.31%** (word-level, standard `evaluate` WER on eval split).
- **Observations:** Training/eval losses decreased; qualitative code-switch samples were understandable but not perfect.

---

## Issues encountered and fixes (for the next agent)

1. **`wandb` missing in image** — added to Modal image; optional fallback if import fails.
2. **Gradient checkpointing / Unsloth** — double-backward errors; **disabled Unsloth-specific checkpointing** and eventually **disabled gradient checkpointing** for Whisper in this setup; `use_cache=False` where relevant.
3. **Eval OOM** — eval was concatenating **full logits** across the eval set. Fix: **`predict_with_generate=True`** in training args so eval stores token IDs, not vocab-sized logits; **`eval_accumulation_steps=1`**.
4. **Modal CLI booleans** — use `--my-samples` not `--my-samples True`.
5. **Inference `.m4a`** — user preferred converting to **WAV locally** (`ffmpeg`) and uploading; simplest path.
6. **Huge eval wall time** — eval every **250 steps** on **~915 eval examples** × **~9 min/eval** ≈ **~90 min** eval-only overhead per run. **This must be reduced** for the next run (see below).

---

## Parameters discussed (first run–style)

| Parameter | Example / note |
|-----------|----------------|
| `learning_rate` | **1e-5** (safer than 1e-4 for LoRA continuation) |
| `lora_r` / `lora_alpha` | **32 / 32** (good balance; avoid jumping to 64 unless needed) |
| `batch_size` | **1** |
| `gradient_accumulation_steps` | **8** (effective batch 8) |
| `max_steps` | **2500–5000** — tune to credits; use checkpoints to resume |
| `warmup_steps` | **300** |
| `eval_steps` | Was **250** → **too frequent** for cost/time |
| `save_steps` | **250** with **`save_total_limit`** (e.g. 3) |
| `load_best_model_at_end` | **True**, metric **`wer`**, `greater_is_better=False` |
| GPU | **L40S** was used for speed; **A40** cheaper, slower per step |
| `metadata` | Next run: point to **`metadata_normalized.csv`** |

---

## Recommendations for the **next run** (normalized CSV)

### 1. Point training at normalized labels

- In `run_unsloth_whisper_finetune.py`, set default or CLI for  
  **`metadata_filename="metadata_normalized.csv"`**  
  so train/eval labels match the normalized text policy (fairer WER vs. punctuation/casing noise).

### 2. Reduce eval overhead (speed)

Last bottleneck was **full eval on ~6% of data every N steps**. Options:

- **Increase `eval_steps`** (e.g. **500** or **1000**) so fewer full passes per run.
- **Align `save_steps`** with eval if you still want “best checkpoint by WER” (e.g. both **500**), or save more often than eval if you only need crash recovery.

### 3. Eval subset size vs. WER stability

- **More eval samples** → **more stable** WER estimate (closer to “true” performance on the distribution), **not** “more errors” in the sense of inflating the metric; it **reduces noise** in the reported number.
- **Fewer eval samples** → **faster** each eval, but **noisier** WER (can jump step-to-step).

**Suggestion for report + speed:** use a **fixed stratified or random subset of 200–300 examples** *only for eval* (keep train on full data), **or** keep full eval but run it **less often**.  

Implementing a dedicated **`eval_samples=300`** (or similar) in the training script is ideal: one consistent held-out set for apples-to-apples comparisons across runs and a **tighter budget** toward the **&lt;30% WER** story without rerunning giant evals every 250 steps.

### 4. Hyperparameters to try on normalized data

- **Continuation LR:** **7e-6** to **1e-5**; optionally **second stage** with lower LR if WER plateaus.
- **Steps:** start **3000–5000** with early stopping by **eval WER** (watch wandb / checkpoints).
- **Optional:** small **`lora_dropout`** (e.g. **0.05**) for regularization if overfit appears.

### 5. Reporting WER fairly

- Log **raw WER** (current pipeline) and, if added to code, **normalized WER** on references/predictions the same way as `normalize_metadata_transcripts.py` so capstone text matches metrics.

---

## Inference quick reference

```bash
uv run modal volume put sna-data-vol "sample.wav" "/wav_normalised/"
uv run modal run run_unsloth_whisper_inference.py \
  --run-name <run_name> \
  --my-samples \
  --sample-files "wav_normalised/sample_1.wav,wav_normalised/sample_2.wav"
```

---

## Modal pricing note (L40S)

From [Modal pricing](https://modal.com/pricing): **L40S ≈ $0.000542/sec (~$1.95/hr)** GPU; eval overhead dominated wall time on the first long run—**reduce eval frequency and/or eval subset size** before scaling steps.

---

## Open items for the next code agent

1. Wire **`metadata_normalized.csv`** as default or CLI flag in `run_unsloth_whisper_finetune.py`.
2. Add **optional fixed eval subset** (e.g. 200–300 rows) with **seed** for reproducibility.
3. Tune **`eval_steps` / `save_steps`** to balance **&lt;30% WER goal**, **runtime**, and **credit budget**.
4. Optionally add **normalized WER** in `compute_metrics` alongside raw WER for the report.
