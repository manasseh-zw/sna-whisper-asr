"""
Normalize transcript text in a metadata CSV for ASR training/eval.

- NFC Unicode normalization
- Lowercase
- Canonical apostrophes (ASCII ')
- Strip punctuation; digits become spaces (Shona-only text)
- Combining marks only when following a letter (or prior combining mark in cluster)
- Collapse whitespace

Local:
  python normalize_metadata_transcripts.py --input wav_normalised/metadata.csv --output wav_normalised/metadata_normalized.csv

Modal (sna-data-vol at /data):
  modal run normalize_metadata_transcripts.py --data-dir-name wav_normalised
"""

from __future__ import annotations

import argparse
import csv
import re
import unicodedata
from pathlib import Path

import modal


DATA_VOLUME_NAME = "sna-data-vol"
DATA_DIR_DEFAULT = "wav_normalised"
METADATA_FILENAME_DEFAULT = "metadata.csv"
METADATA_OUTPUT_DEFAULT = "metadata_normalized.csv"

app = modal.App("sna-whisper-asr-normalize-metadata")
data_volume = modal.Volume.from_name(DATA_VOLUME_NAME)
image = modal.Image.debian_slim(python_version="3.11")

_APOSTROPHE_VARIANTS = str.maketrans(
    {
        "\u2019": "'",
        "\u02bb": "'",
        "\u02bc": "'",
        "\u0060": "'",
    }
)


def _last_allows_combining(out: list[str]) -> bool:
    if not out:
        return False
    cat = unicodedata.category(out[-1])
    return cat.startswith("L") or cat in ("Mn", "Mc")


def normalize_metadata_csv(input_path: Path, output_path: Path, column: str = "transcription") -> int:
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    with input_path.open("r", encoding="utf-8", newline="") as f_in, output_path.open(
        "w", encoding="utf-8", newline=""
    ) as f_out:
        reader = csv.DictReader(f_in)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header row")
        fieldnames = list(reader.fieldnames)
        if column not in fieldnames:
            raise KeyError(f"Column '{column}' not in CSV. Columns: {fieldnames}")

        writer = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in reader:
            row = dict(row)
            row[column] = normalize_transcript(row[column])
            writer.writerow(row)
            row_count += 1
    return row_count


def normalize_transcript(text: str) -> str:
    if not text or not str(text).strip():
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = text.lower()
    text = text.translate(_APOSTROPHE_VARIANTS)
    out: list[str] = []
    for ch in text:
        if ch == "'":
            out.append("'")
            continue
        cat = unicodedata.category(ch)
        if cat.startswith("L"):
            out.append(ch)
            continue
        if cat in ("Mn", "Mc"):
            if _last_allows_combining(out):
                out.append(ch)
            continue
        if cat == "Nd":
            out.append(" ")
            continue
        if ch.isspace():
            out.append(" ")
            continue
        out.append(" ")
    s = "".join(out)
    return re.sub(r"\s+", " ", s).strip()


@app.function(
    image=image,
    cpu=4.0,
    memory=16384,
    volumes={"/data": data_volume},
    timeout=60 * 60,
)
def normalize_metadata_transcripts_remote(
    data_dir_name: str = DATA_DIR_DEFAULT,
    metadata_filename: str = METADATA_FILENAME_DEFAULT,
    metadata_output_filename: str = METADATA_OUTPUT_DEFAULT,
    column: str = "transcription",
) -> dict[str, str | int]:
    base = Path("/data") / data_dir_name
    input_path = base / metadata_filename
    output_path = base / metadata_output_filename
    row_count = normalize_metadata_csv(input_path, output_path, column)
    data_volume.commit()
    return {
        "rows": row_count,
        "input": str(input_path),
        "output": str(output_path),
    }


@app.local_entrypoint()
def main(
    data_dir_name: str = DATA_DIR_DEFAULT,
    metadata_filename: str = METADATA_FILENAME_DEFAULT,
    metadata_output_filename: str = METADATA_OUTPUT_DEFAULT,
    column: str = "transcription",
):
    result = normalize_metadata_transcripts_remote.remote(
        data_dir_name=data_dir_name,
        metadata_filename=metadata_filename,
        metadata_output_filename=metadata_output_filename,
        column=column,
    )
    print(f"Wrote {result['rows']} rows")
    print(f"Input:  {result['input']}")
    print(f"Output: {result['output']}")


def cli_main() -> None:
    p = argparse.ArgumentParser(description="Normalize transcription column in metadata CSV.")
    p.add_argument(
        "--input",
        type=Path,
        default=Path("wav_normalised/metadata.csv"),
        help="Input CSV path",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("wav_normalised/metadata_normalized.csv"),
        help="Output CSV path",
    )
    p.add_argument(
        "--column",
        type=str,
        default="transcription",
        help="Column name to normalize",
    )
    args = p.parse_args()

    row_count = normalize_metadata_csv(args.input, args.output, args.column)
    print(f"Wrote {row_count} rows to {args.output}")


if __name__ == "__main__":
    cli_main()
