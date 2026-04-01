"""
Publish Whisper LoRA from Modal volume `sna-model-vol` to Hugging Face Hub.

Reads weights from `/model/sna-whisper-asr/unsloth/<run_name>/<adapter_subpath>/` (no local copy).

Prerequisites:
  - `modal secret` / `.env` wired via `modal.Secret.from_dotenv()` with `HF_TOKEN`
    (or `HUGGINGFACEHUB_API_TOKEN`). Optional: `HF_USERNAME` if you omit `--repo-id`.

Usage:
  uv run modal run publish_hf_lora_modal.py --run-name sna-whisper-norm-v1
  uv run modal run publish_hf_lora_modal.py --run-name sna-whisper-norm-v1 \\
    --repo-id yourname/sna-whisper-asr --private
  uv run modal run publish_hf_lora_modal.py --run-name sna-whisper-norm-v1 \\
    --adapter-subpath outputs/checkpoint-5000
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import modal

MODEL_VOLUME_NAME = "sna-model-vol"

app = modal.App("sna-whisper-asr-publish-hf")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.26.0")
)


def _hub_token() -> str:
    for key in ("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        t = os.environ.get(key, "").strip()
        if t:
            return t
    raise RuntimeError(
        "Set HF_TOKEN (or HUGGINGFACEHUB_API_TOKEN) in Modal secrets / .env for this app."
    )


def _build_readme(
    *,
    repo_id: str,
    base_model: str,
    eval_wer: str,
) -> str:
    return f"""---
language:
  - sn
  - en
tags:
  - whisper
  - peft
  - lora
  - automatic-speech-recognition
  - shona
license: apache-2.0
base_model: {base_model}
pipeline_tag: automatic-speech-recognition
library_name: peft
---

# Shona–English Whisper LoRA (`{repo_id}`)

LoRA adapters fine-tuned on **{base_model}** for **Shona** speech recognition with **English code-switching**.

## Training summary

- **Base model:** `{base_model}`
- **Method:** PEFT / LoRA (Unsloth + Transformers)
- **Labels:** Normalized transcripts (lowercase, punctuation stripped)
- **Approx. eval WER (held-out subset, training setup):** {eval_wer}

## Load locally (Transformers + PEFT)

```python
import torch
from peft import PeftModel
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

BASE = "{base_model}"
ADAPTER = "{repo_id}"

model = AutoModelForSpeechSeq2Seq.from_pretrained(
    BASE,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
)
model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()

processor = AutoProcessor.from_pretrained(BASE)

asr = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    torch_dtype=torch.float16,
    device=0 if torch.cuda.is_available() else -1,
)

out = asr("your.wav", generate_kwargs={{"task": "transcribe"}})
print(out["text"])
```

## Clone weights

```bash
git lfs install
git clone https://huggingface.co/{repo_id}
```

Use the cloned directory as `ADAPTER` with `PeftModel.from_pretrained(model, "path/to/clone")`.
"""


@app.function(
    image=image,
    volumes={"/model": modal.Volume.from_name(MODEL_VOLUME_NAME)},
    secrets=[modal.Secret.from_dotenv()],
    timeout=60 * 45,
)
def publish_lora_to_hub(
    run_name: str,
    repo_id: str = "",
    adapter_subpath: str = "lora",
    base_model: str = "unsloth/whisper-large-v3-turbo",
    eval_wer: str = "~39–40% (300-example held-out eval, normalized references)",
    private: bool = False,
    commit_message: str = "Upload Shona Whisper LoRA adapter",
) -> dict[str, str]:
    from huggingface_hub import HfApi

    token = _hub_token()
    api = HfApi(token=token)

    adapter_dir = (
        Path("/model") / "sna-whisper-asr" / "unsloth" / run_name / adapter_subpath
    )
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"Missing adapter_config.json in {adapter_dir}. "
            "Use adapter_subpath=lora or outputs/checkpoint-XXXX."
        )

    rid = repo_id.strip()
    if not rid:
        user = os.environ.get("HF_USERNAME", "").strip()
        if not user:
            user = api.whoami()["name"]
        rid = f"{user}/sna-whisper-asr"

    api.create_repo(rid, repo_type="model", private=private, exist_ok=True)

    api.upload_folder(
        folder_path=str(adapter_dir),
        repo_id=rid,
        repo_type="model",
        commit_message=commit_message,
        ignore_patterns=[".DS_Store", "__pycache__", "*.pyc", ".git"],
    )

    readme = _build_readme(repo_id=rid, base_model=base_model, eval_wer=eval_wer)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".md", encoding="utf-8", delete=False
    ) as f:
        f.write(readme)
        tmp = f.name
    try:
        api.upload_file(
            path_or_fileobj=tmp,
            path_in_repo="README.md",
            repo_id=rid,
            repo_type="model",
            commit_message="Add model card README",
        )
    finally:
        Path(tmp).unlink(missing_ok=True)

    url = f"https://huggingface.co/{rid}"
    print(f"Published: {url}")
    return {"repo_id": rid, "url": url, "adapter_dir": str(adapter_dir)}


@app.local_entrypoint()
def main(
    run_name: str,
    repo_id: str = "",
    adapter_subpath: str = "lora",
    base_model: str = "unsloth/whisper-large-v3-turbo",
    eval_wer: str = "~39–40% (300-example held-out eval, normalized references)",
    private: bool = False,
):
    out = publish_lora_to_hub.remote(
        run_name=run_name,
        repo_id=repo_id,
        adapter_subpath=adapter_subpath,
        base_model=base_model,
        eval_wer=eval_wer,
        private=private,
    )
    print(out)
