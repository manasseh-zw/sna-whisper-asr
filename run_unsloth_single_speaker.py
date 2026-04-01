"""
run_unsloth_single_speaker.py
============================
Modal entrypoint for single-speaker CSM-1B LoRA fine-tuning using Unsloth.

Data is expected in the Modal `sna-data-vol` at:
    /data/speakers/{SPEAKER_ID}_{SPEAKER_GENDER}/
        metadata.csv
        audio/

Outputs are written to the Modal `sna-model-vol` at:
    /model/sna-csm-tts/unsloth/speakers/{SPEAKER_ID}_{SPEAKER_GENDER}/{RUN_NAME}/

Usage:
    modal run run_unsloth_single_speaker.py
    modal run run_unsloth_single_speaker.py --run-name v2 --force-reprocess
"""

import json
import os
import random
from pathlib import Path

import modal


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SPEAKER_ID: int = 1
SPEAKER_GENDER: str = "Female"
RUN_NAME: str = "unsloth_v1"

APP_NAME = f"sna-csm-unsloth-speaker-{SPEAKER_ID}"
DATA_VOLUME_NAME = "sna-data-vol"
MODEL_VOLUME_NAME = "sna-model-vol"
GPU_TYPE = "L40S"

SPEAKER_DIR_NAME = f"{SPEAKER_ID}_{SPEAKER_GENDER}"
SPEAKER_DATA_ROOT = Path(f"/data/speakers/{SPEAKER_DIR_NAME}")
SOURCE_METADATA = SPEAKER_DATA_ROOT / "metadata.csv"
AUDIO_ROOT = SPEAKER_DATA_ROOT / "audio"
MODEL_ROOT = Path(f"/model/sna-csm-tts/unsloth/speakers/{SPEAKER_DIR_NAME}")

SAMPLE_SENTENCES = [
    "Mangwanani, wakadii zvako nhasi?",
    "Ndiri kufara kukunzwa uchitaura neizwi rimwe chete rakadzikama.",
    "Tiri kuona kufambira mberi kwevoice quality panguva yese yekudzidzisa.",
]


# ---------------------------------------------------------------------------
# Modal infra
# ---------------------------------------------------------------------------

app = modal.App(APP_NAME)
data_volume = modal.Volume.from_name(DATA_VOLUME_NAME)
model_volume = modal.Volume.from_name(MODEL_VOLUME_NAME)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .uv_pip_install(
        "unsloth",
        "transformers==4.52.3",
        "datasets>=3.4.1,<4.0.0",
        "accelerate",
        "peft",
        "bitsandbytes",
        "xformers",
        "triton",
        "librosa",
        "soundfile",
        "wandb",
        "python-dotenv",
    )
)


# ---------------------------------------------------------------------------
# Training function
# ---------------------------------------------------------------------------


@app.function(
    image=image,
    gpu=GPU_TYPE,
    volumes={"/data": data_volume, "/model": model_volume},
    secrets=[modal.Secret.from_dotenv()],
    timeout=60 * 60 * 6,
)
def run_train_unsloth_single_speaker(
    run_name: str = RUN_NAME,
    force_reprocess: bool = False,
    learning_rate: float = 8e-6,
    num_train_epochs: int = 8,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    max_text_tokens: int = 256,
    max_audio_length: int = 240001,
    max_train_samples: int = 0,
    load_in_4bit: bool = False,
    warmup_steps: int = 100,
    eval_fraction: float = 0.05,
    logging_steps: int = 5,
    eval_steps: int = 100,
    save_steps: int = 100,
    sample_every_steps: int = 200,
    sample_max_new_tokens: int = 350,
):
    os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")

    from unsloth import FastModel, is_bfloat16_supported
    import torch
    import wandb
    import librosa
    import numpy as np
    from datasets import Dataset, load_dataset
    from transformers import (
        AutoProcessor,
        CsmForConditionalGeneration,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    if not SOURCE_METADATA.exists():
        raise FileNotFoundError(f"Missing metadata CSV: {SOURCE_METADATA}")

    run_dir = MODEL_ROOT / run_name
    output_dir = run_dir / "outputs"
    lora_dir = run_dir / "lora"
    run_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    processed_cache_path = run_dir / "processed_dataset.jsonl"

    model, fast_processor = FastModel.from_pretrained(
        model_name="unsloth/csm-1b",
        max_seq_length=2048,
        dtype=None,
        auto_model=CsmForConditionalGeneration,
        load_in_4bit=load_in_4bit,
    )
    processor = AutoProcessor.from_pretrained("unsloth/csm-1b")
    print(f"[prep] FastModel processor type: {type(fast_processor)}")
    print(f"[prep] AutoProcessor type: {type(processor)}")

    model = FastModel.get_peft_model(
        model,
        r=32,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=32,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )

    if force_reprocess or not processed_cache_path.exists():
        print(f"[prep] Loading metadata from {SOURCE_METADATA}")
        raw_ds = load_dataset("csv", data_files=str(SOURCE_METADATA), split="train")

        path_col = "file_name" if "file_name" in raw_ds.column_names else "path"
        text_col = "transcription" if "transcription" in raw_ds.column_names else "text"

        def map_row(x):
            file_name = str(x[path_col])
            file_path = (
                file_name
                if file_name.startswith("/")
                else os.path.join(str(AUDIO_ROOT), file_name)
            )
            return {
                "source": str(SPEAKER_ID),
                "text": str(x[text_col]).strip(),
                "audio": file_path,
            }

        raw_ds = raw_ds.map(map_row, remove_columns=raw_ds.column_names)
        raw_ds = raw_ds.filter(
            lambda x: len(x["text"]) > 0 and os.path.exists(x["audio"])
        )

        processed_rows = []
        skipped = 0
        canonical_to_candidates = {
            "input_ids": ["input_ids"],
            "attention_mask": ["attention_mask"],
            "labels": ["labels"],
            "input_values": ["input_values"],
            "input_values_cutoffs": ["input_values_cutoffs", "input_values_cutoff"],
        }

        total_examples = len(raw_ds)
        print(f"[prep] Found {total_examples} rows before preprocessing")
        preview_errors = []
        printed_keys_preview = False
        for idx, example in enumerate(raw_ds, start=1):
            conversation = [
                {
                    "role": str(example["source"]),
                    "content": [
                        {"type": "text", "text": example["text"]},
                        {
                            "type": "audio",
                            "path": librosa.load(
                                example["audio"],
                                sr=24_000,
                                mono=True,
                            )[0].astype(np.float32),
                        },
                    ],
                }
            ]

            try:
                model_inputs = processor.apply_chat_template(
                    conversation,
                    tokenize=True,
                    return_dict=True,
                    output_labels=True,
                    text_kwargs={
                        "padding": "max_length",
                        "max_length": max_text_tokens,
                        "pad_to_multiple_of": 8,
                        "padding_side": "right",
                    },
                    audio_kwargs={
                        "sampling_rate": 24_000,
                        "max_length": max_audio_length,
                        "padding": "max_length",
                    },
                    common_kwargs={"return_tensors": "pt"},
                )

                if not printed_keys_preview:
                    print(
                        f"[prep] Processor output keys: {sorted(list(model_inputs.keys()))}"
                    )
                    printed_keys_preview = True

                row = {}
                for canonical_key, candidates in canonical_to_candidates.items():
                    found_key = None
                    for candidate in candidates:
                        if candidate in model_inputs:
                            found_key = candidate
                            break

                    if found_key is None and canonical_key == "labels":
                        input_ids_value = model_inputs["input_ids"]
                        if isinstance(input_ids_value, torch.Tensor):
                            row["labels"] = input_ids_value[0].clone().cpu().tolist()
                        elif isinstance(input_ids_value, list):
                            first = input_ids_value[0]
                            row["labels"] = (
                                list(first)
                                if isinstance(first, list)
                                else list(input_ids_value)
                            )
                        else:
                            raise TypeError(
                                f"Unsupported input_ids type: {type(input_ids_value)}"
                            )
                        continue

                    if found_key is None:
                        raise KeyError(canonical_key)

                    model_value = model_inputs[found_key]
                    if isinstance(model_value, torch.Tensor):
                        value = model_value[0]
                    elif isinstance(model_value, list):
                        value = model_value[0] if len(model_value) > 0 else model_value
                    else:
                        value = model_value

                    if isinstance(value, torch.Tensor):
                        row[canonical_key] = value.cpu().tolist()
                    else:
                        row[canonical_key] = value

                processed_rows.append(row)
            except Exception as e:
                skipped += 1
                if len(preview_errors) < 5:
                    preview_errors.append(
                        {
                            "idx": idx,
                            "audio": example.get("audio"),
                            "text_preview": example.get("text", "")[:80],
                            "error": str(e),
                        }
                    )

            if idx % 100 == 0 or idx == total_examples:
                print(
                    f"[prep] processed={idx}/{total_examples} "
                    f"kept={len(processed_rows)} skipped={skipped}"
                )

        if not processed_rows:
            if preview_errors:
                print("[prep] Example preprocessing errors:")
                for err in preview_errors:
                    print(
                        "[prep] "
                        f"idx={err['idx']} "
                        f"audio={err['audio']} "
                        f"text='{err['text_preview']}' "
                        f"error={err['error']}"
                    )
            raise RuntimeError("No samples were successfully preprocessed.")

        with processed_cache_path.open("w", encoding="utf-8") as f:
            for row in processed_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[prep] Cached processed dataset to {processed_cache_path}")
    else:
        processed_rows = []
        skipped = 0
        with processed_cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                processed_rows.append(json.loads(line))
        print(f"[prep] Reused cached processed dataset: {processed_cache_path}")

    if max_train_samples > 0:
        processed_rows = processed_rows[:max_train_samples]
        print(f"[prep] Truncated dataset to max_train_samples={max_train_samples}")

    random.Random(3407).shuffle(processed_rows)
    eval_rows = []
    if eval_fraction > 0 and len(processed_rows) >= 20:
        split_idx = max(1, int(len(processed_rows) * (1.0 - eval_fraction)))
        eval_rows = processed_rows[split_idx:]
        processed_rows = processed_rows[:split_idx]
    print(f"[prep] Final split -> train={len(processed_rows)} eval={len(eval_rows)}")

    train_ds = Dataset.from_list(processed_rows).with_format("torch")
    eval_ds = Dataset.from_list(eval_rows).with_format("torch") if eval_rows else None

    def csm_data_collator(features):
        import torch.nn.functional as F
        from torch.nn.utils.rnn import pad_sequence

        if not features:
            return {}

        pad_values = {
            "input_ids": getattr(processor.tokenizer, "pad_token_id", 0),
            "attention_mask": 0,
            "labels": -100,
            "input_values": 0.0,
            "input_values_cutoffs": 0,
        }

        batch = {}
        keys = features[0].keys()
        for key in keys:
            values = [f[key] for f in features]
            tensors = []
            for v in values:
                if isinstance(v, torch.Tensor):
                    t = v
                else:
                    t = torch.tensor(v)
                tensors.append(t)

            if key == "input_values":
                fixed = []
                for t in tensors:
                    # CSM codec expects per-sample shape [channels, time],
                    # typically [1, T]. Keep channel dim intact.
                    if t.ndim == 1:
                        t = t.unsqueeze(0)
                    while t.ndim > 2 and t.shape[0] == 1:
                        t = t.squeeze(0)
                    if t.ndim != 2:
                        raise RuntimeError(
                            f"Unexpected input_values shape {tuple(t.shape)}"
                        )
                    fixed.append(t.to(torch.float32))

                max_t = max(x.shape[-1] for x in fixed)
                padded = [F.pad(x, (0, max_t - x.shape[-1]), value=0.0) for x in fixed]
                batch[key] = torch.stack(padded, dim=0)
                continue

            first = tensors[0]
            if first.ndim == 0:
                batch[key] = torch.stack(tensors)
                continue

            padding_value = pad_values.get(key, 0)
            try:
                batch[key] = pad_sequence(
                    tensors, batch_first=True, padding_value=padding_value
                )
            except RuntimeError as e:
                shape_preview = [tuple(t.shape) for t in tensors[:5]]
                raise RuntimeError(
                    f"Collate failed for key='{key}' with sample shapes={shape_preview}: {e}"
                ) from e

        return batch

    report_to = "wandb" if os.environ.get("WANDB_API_KEY") else "none"
    if report_to == "wandb":
        print("[wandb] WANDB_API_KEY detected. Enabling Weights & Biases logging.")
        wandb.init(
            project="csm-sna-single-speaker",
            name=f"unsloth-speaker-{SPEAKER_ID}-{SPEAKER_GENDER}-{run_name}",
            config={
                "speaker_id": SPEAKER_ID,
                "speaker_gender": SPEAKER_GENDER,
                "run_name": run_name,
                "learning_rate": learning_rate,
                "num_train_epochs": num_train_epochs,
                "batch_size": batch_size,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "warmup_steps": warmup_steps,
                "max_text_tokens": max_text_tokens,
                "max_audio_length": max_audio_length,
                "load_in_4bit": load_in_4bit,
                "train_samples": len(processed_rows),
                "eval_samples": len(eval_rows),
                "preprocess_skipped": skipped,
            },
            dir=str(run_dir / "wandb"),
            reinit=True,
        )
    else:
        print("[wandb] WANDB_API_KEY not found. Using console-only logs.")

    class LiveProgressCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            print("[train] Training started")

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            step = int(state.global_step)
            loss = logs.get("loss")
            lr = logs.get("learning_rate")
            epoch = logs.get("epoch")
            eval_loss = logs.get("eval_loss")
            print(
                "[train] "
                f"step={step} "
                f"epoch={epoch if epoch is not None else 'n/a'} "
                f"loss={loss if loss is not None else 'n/a'} "
                f"eval_loss={eval_loss if eval_loss is not None else 'n/a'} "
                f"lr={lr if lr is not None else 'n/a'}"
            )

        def on_save(self, args, state, control, **kwargs):
            print(f"[train] checkpoint saved at step={state.global_step}")

    class WandbAudioSamplesCallback(TrainerCallback):
        def __init__(self):
            self._last_logged_step = 0

        def on_step_end(self, args, state, control, **kwargs):
            if report_to != "wandb":
                return control
            if sample_every_steps <= 0:
                return control
            step = int(state.global_step)
            if step == 0:
                return control
            if step % sample_every_steps != 0 or step == self._last_logged_step:
                return control

            model_ref = kwargs.get("model")
            if model_ref is None:
                return control

            print(f"[samples] Generating audio samples at step={step}")
            model_ref.eval()
            device = next(model_ref.parameters()).device
            payload = {}

            for i, sentence in enumerate(SAMPLE_SENTENCES):
                try:
                    inputs = processor(
                        f"[{SPEAKER_ID}]{sentence}",
                        add_special_tokens=True,
                        return_tensors="pt",
                    ).to(device)
                    with torch.no_grad():
                        audio_values = model_ref.generate(
                            **inputs,
                            max_new_tokens=sample_max_new_tokens,
                            output_audio=True,
                        )
                    audio = audio_values[0].to(torch.float32).cpu().numpy()
                    payload[f"samples/step_{step}_s{i}"] = wandb.Audio(
                        audio,
                        sample_rate=24000,
                        caption=sentence,
                    )
                except Exception as e:
                    print(f"[samples] Failed sentence {i} at step={step}: {e}")

            if payload:
                wandb.log(payload, step=step)
                self._last_logged_step = step
                print(f"[samples] Logged {len(payload)} sample clips to W&B")

            model_ref.train()
            return control

    callbacks = [LiveProgressCallback()]
    if report_to == "wandb":
        callbacks.append(WandbAudioSamplesCallback())

    trainer = Trainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=csm_data_collator,
        args=TrainingArguments(
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=warmup_steps,
            num_train_epochs=num_train_epochs,
            learning_rate=learning_rate,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=logging_steps,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=str(output_dir),
            report_to=report_to,
            remove_unused_columns=False,
            save_strategy="steps",
            save_steps=save_steps,
            eval_strategy="steps" if eval_ds is not None else "no",
            eval_steps=eval_steps if eval_ds is not None else None,
            per_device_eval_batch_size=batch_size,
            load_best_model_at_end=eval_ds is not None,
            metric_for_best_model="eval_loss" if eval_ds is not None else None,
            greater_is_better=False if eval_ds is not None else None,
            disable_tqdm=False,
        ),
        callbacks=callbacks,
    )

    print("[train] Calling trainer.train()")
    trainer_stats = trainer.train()
    print("[train] Training complete")

    model.save_pretrained(str(lora_dir))
    processor.save_pretrained(str(lora_dir))

    summary = {
        "speaker_id": SPEAKER_ID,
        "speaker_gender": SPEAKER_GENDER,
        "run_name": run_name,
        "train_samples": len(processed_rows),
        "preprocess_skipped": skipped,
        "train_runtime": trainer_stats.metrics.get("train_runtime"),
        "train_steps_per_second": trainer_stats.metrics.get("train_steps_per_second"),
        "train_loss": trainer_stats.metrics.get("train_loss"),
        "eval_samples": len(eval_rows),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "lora_dir": str(lora_dir),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    if report_to == "wandb":
        wandb.finish()

    model_volume.commit()
    print(f"Done. LoRA adapters saved to: {lora_dir}")
    print(f"Summary: {run_dir / 'summary.json'}")


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------


@app.local_entrypoint()
def main(
    run_name: str = RUN_NAME,
    force_reprocess: bool = False,
    learning_rate: float = 8e-6,
    num_train_epochs: int = 8,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    max_text_tokens: int = 256,
    max_audio_length: int = 240001,
    max_train_samples: int = 0,
    load_in_4bit: bool = False,
    warmup_steps: int = 100,
    eval_fraction: float = 0.05,
    logging_steps: int = 5,
    eval_steps: int = 100,
    save_steps: int = 100,
    sample_every_steps: int = 200,
    sample_max_new_tokens: int = 350,
):
    run_train_unsloth_single_speaker.remote(
        run_name=run_name,
        force_reprocess=force_reprocess,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_text_tokens=max_text_tokens,
        max_audio_length=max_audio_length,
        max_train_samples=max_train_samples,
        load_in_4bit=load_in_4bit,
        warmup_steps=warmup_steps,
        eval_fraction=eval_fraction,
        logging_steps=logging_steps,
        eval_steps=eval_steps,
        save_steps=save_steps,
        sample_every_steps=sample_every_steps,
        sample_max_new_tokens=sample_max_new_tokens,
    )
