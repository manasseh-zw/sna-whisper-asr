"""
CPU-only Modal job: build Whisper training cache (mel features + token labels) on the model volume.

Run this before run_unsloth_whisper_finetune.py to avoid paying for a GPU during preprocessing.

  modal run -d preprocess_whisper_dataset.py --run-name sna-whisper-norm-v1

Use the same --run-name and --eval-max-samples as training so paths match.

All preprocessing logic lives in this file so Modal mounts a single self-contained script.
"""

from __future__ import annotations

import json
import os
from functools import partial
from pathlib import Path
from typing import Any, Optional

import modal


def run_dir_for(run_name: str, model_root: Path = Path("/model")) -> Path:
    return model_root / "sna-whisper-asr" / "unsloth" / run_name


def cache_paths(
    run_name: str,
    eval_max_samples: Optional[int],
    model_root: Path = Path("/model"),
) -> tuple[Path, Path, Path]:
    run_dir = run_dir_for(run_name, model_root)
    processed_root = run_dir / "processed"
    train_cache = processed_root / "train"
    eval_suffix = f"n{eval_max_samples}" if eval_max_samples is not None else "all"
    eval_cache = processed_root / f"eval_{eval_suffix}"
    return train_cache, eval_cache, processed_root


def _default_num_proc(requested: Optional[int]) -> int:
    if requested is not None:
        return max(1, requested)
    return 1


def _wav_file_is_readable(path: str) -> bool:
    try:
        import soundfile as sf

        sf.info(path)
        return True
    except Exception:
        return False


def _filter_row_readable(example: dict[str, Any]) -> bool:
    return _wav_file_is_readable(str(example["audio"]))


def _format_batch(examples: dict[str, list], processor: Any) -> dict[str, list]:
    audios = examples["audio"]
    texts = examples["text"]
    input_features_out: list[Any] = []
    for audio in audios:
        features = processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        )
        input_features_out.append(features.input_features[0])
    tok = processor.tokenizer(texts, padding=False, truncation=False)
    labels_out = tok.input_ids
    if hasattr(labels_out, "tolist"):
        labels_out = labels_out.tolist()
    if labels_out and isinstance(labels_out[0], int):
        labels_out = [labels_out]
    return {"input_features": input_features_out, "labels": labels_out}


def build_and_save_processed_datasets(
    *,
    metadata_path: Path,
    data_root: Path,
    run_name: str,
    file_extension: str = ".wav",
    text_column: str = "transcription",
    file_name_column: str = "file_name",
    eval_fraction: float = 0.06,
    eval_max_samples: Optional[int] = 300,
    seed: int = 3407,
    model_id: str = "unsloth/whisper-large-v3-turbo",
    model_root: Path = Path("/model"),
    num_proc: Optional[int] = None,
    map_batch_size: int = 64,
    writer_batch_size: int = 500,
    force_reprocess: bool = False,
) -> dict[str, Any]:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, "1")

    from datasets import Audio, load_dataset
    from transformers import AutoProcessor

    train_cache, eval_cache, processed_root = cache_paths(run_name, eval_max_samples, model_root)

    if (
        not force_reprocess
        and train_cache.exists()
        and eval_cache.exists()
    ):
        return {
            "skipped": True,
            "train_cache": str(train_cache),
            "eval_cache": str(eval_cache),
        }

    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata CSV: {metadata_path}")

    processor = AutoProcessor.from_pretrained(model_id)
    n_proc = _default_num_proc(num_proc)

    raw_ds = load_dataset("csv", data_files=str(metadata_path), split="train")
    if file_name_column not in raw_ds.column_names:
        raise KeyError(
            f"CSV column '{file_name_column}' not found. Columns: {raw_ds.column_names}"
        )
    if text_column not in raw_ds.column_names:
        raise KeyError(
            f"CSV column '{text_column}' not found. Columns: {raw_ds.column_names}"
        )

    def map_row(x: dict[str, Any]) -> dict[str, Any]:
        file_name = str(x[file_name_column])
        if file_name.endswith(file_extension):
            wav_name = file_name
        else:
            wav_name = file_name + file_extension
        wav_path = data_root / wav_name
        return {
            "audio": str(wav_path),
            "text": str(x[text_column]).strip(),
        }

    raw_ds = raw_ds.map(map_row, remove_columns=raw_ds.column_names)
    raw_ds = raw_ds.filter(
        lambda x: len(x["text"]) > 0 and os.path.exists(x["audio"])
    )
    n_before_decode = len(raw_ds)
    wf_proc = min(8, max(1, os.cpu_count() or 8))
    raw_ds = raw_ds.filter(_filter_row_readable, num_proc=wf_proc)
    dropped_unreadable = n_before_decode - len(raw_ds)
    if len(raw_ds) == 0:
        raise RuntimeError("No training samples found after filtering.")

    target_sr = int(processor.feature_extractor.sampling_rate)
    raw_ds = raw_ds.cast_column("audio", Audio(sampling_rate=target_sr))

    split_ds = raw_ds.train_test_split(test_size=eval_fraction, seed=seed)
    train_base = split_ds["train"]
    eval_base = split_ds["test"]
    if eval_max_samples is not None and len(eval_base) > eval_max_samples:
        eval_base = eval_base.shuffle(seed=seed).select(range(eval_max_samples))

    fmt = partial(_format_batch, processor=processor)
    map_kw: dict[str, Any] = {
        "batched": True,
        "batch_size": map_batch_size,
        "remove_columns": train_base.column_names,
        "num_proc": n_proc,
        "writer_batch_size": writer_batch_size,
    }
    train_dataset = train_base.map(fmt, **map_kw)
    map_kw["remove_columns"] = eval_base.column_names
    eval_dataset = eval_base.map(fmt, **map_kw)

    processed_root.mkdir(parents=True, exist_ok=True)
    train_dataset.save_to_disk(str(train_cache))
    eval_dataset.save_to_disk(str(eval_cache))

    return {
        "skipped": False,
        "train_cache": str(train_cache),
        "eval_cache": str(eval_cache),
        "num_train": len(train_dataset),
        "num_eval": len(eval_dataset),
        "num_proc": n_proc,
        "map_batch_size": map_batch_size,
        "dropped_unreadable_wav": dropped_unreadable,
        "wav_filter_num_proc": wf_proc,
    }


DATA_VOLUME_NAME = "sna-data-vol"
MODEL_VOLUME_NAME = "sna-model-vol"

DATA_DIR_NAME_DEFAULT = "wav_normalised"
METADATA_FILENAME_DEFAULT = "metadata_normalized.csv"
RUN_NAME_DEFAULT = "unsloth-whisper-v3-turbo-v1"

app = modal.App("sna-whisper-asr-preprocess")
data_volume = modal.Volume.from_name(DATA_VOLUME_NAME)
model_volume = modal.Volume.from_name(MODEL_VOLUME_NAME)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("ffmpeg", "libsndfile1")
    .uv_pip_install(
        "torch",
        "transformers==4.56.2",
        "datasets>=3.4.1,<4.0.0",
        "accelerate",
        "librosa",
        "soundfile",
    )
)


@app.function(
    image=image,
    cpu=8.0,
    memory=32768,
    volumes={"/data": data_volume, "/model": model_volume},
    timeout=60 * 60 * 8,
)
def run_preprocess_whisper_dataset(
    run_name: str = RUN_NAME_DEFAULT,
    force_reprocess: bool = False,
    data_dir_name: str = DATA_DIR_NAME_DEFAULT,
    metadata_filename: str = METADATA_FILENAME_DEFAULT,
    file_extension: str = ".wav",
    text_column: str = "transcription",
    file_name_column: str = "file_name",
    eval_fraction: float = 0.06,
    eval_max_samples: int | None = 300,
    seed: int = 3407,
    model_id: str = "unsloth/whisper-large-v3-turbo",
    num_proc: int | None = None,
    map_batch_size: int = 64,
    writer_batch_size: int = 500,
) -> dict:
    data_root = Path("/data") / data_dir_name
    metadata_path = data_root / metadata_filename
    result = build_and_save_processed_datasets(
        metadata_path=metadata_path,
        data_root=data_root,
        run_name=run_name,
        file_extension=file_extension,
        text_column=text_column,
        file_name_column=file_name_column,
        eval_fraction=eval_fraction,
        eval_max_samples=eval_max_samples,
        seed=seed,
        model_id=model_id,
        model_root=Path("/model"),
        num_proc=num_proc,
        map_batch_size=map_batch_size,
        writer_batch_size=writer_batch_size,
        force_reprocess=force_reprocess,
    )
    run_dir = Path("/model") / "sna-whisper-asr" / "unsloth" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "preprocess_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    model_volume.commit()
    return result


@app.local_entrypoint()
def main(
    run_name: str = RUN_NAME_DEFAULT,
    force_reprocess: bool = False,
    data_dir_name: str = DATA_DIR_NAME_DEFAULT,
    metadata_filename: str = METADATA_FILENAME_DEFAULT,
    file_extension: str = ".wav",
    text_column: str = "transcription",
    file_name_column: str = "file_name",
    eval_fraction: float = 0.06,
    eval_max_samples: int | None = 300,
    seed: int = 3407,
    model_id: str = "unsloth/whisper-large-v3-turbo",
    num_proc: int | None = None,
    map_batch_size: int = 64,
    writer_batch_size: int = 500,
):
    print(
        run_preprocess_whisper_dataset.remote(
            run_name=run_name,
            force_reprocess=force_reprocess,
            data_dir_name=data_dir_name,
            metadata_filename=metadata_filename,
            file_extension=file_extension,
            text_column=text_column,
            file_name_column=file_name_column,
            eval_fraction=eval_fraction,
            eval_max_samples=eval_max_samples,
            seed=seed,
            model_id=model_id,
            num_proc=num_proc,
            map_batch_size=map_batch_size,
            writer_batch_size=writer_batch_size,
        )
    )
