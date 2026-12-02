"""Fine-tune a small model on Dumbledore's tool-calling format (QLoRA).

    python training/finetune.py --train my.train.jsonl --valid my.valid.jsonl --dry-run
    python training/finetune.py --train my.train.jsonl --valid my.valid.jsonl --out ./tuned

--dry-run checks the data and prints what a run would do. It needs only Dumbledore itself.
A real run needs a GPU and the packages in training/requirements.txt.

Note from the author: the data checking is tested; the training step below follows the
standard TRL + PEFT recipe but has not been run end to end by the author. Library versions
move quickly, so read its output, and expect to adjust a flag or two.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dumbledore.traces.dataset import read_jsonl, stats

DEFAULT_BASE = "Qwen/Qwen2.5-7B-Instruct"
MIN_EXAMPLES_FOR_A_REAL_RUN = 200


def check(train: Path, valid: Path | None) -> dict:
    examples = read_jsonl(train)
    info = stats(examples)
    info["validation_examples"] = (
        len(read_jsonl(valid)) if valid and valid.exists() else 0
    )
    return info


def advice(info: dict) -> list[str]:
    notes = []
    if info["examples"] < MIN_EXAMPLES_FOR_A_REAL_RUN:
        notes.append(
            f"Only {info['examples']} training examples. That is enough to try the pipeline but "
            f"not to improve a model; aim for {MIN_EXAMPLES_FOR_A_REAL_RUN}+ varied, real runs."
        )
    if info["answered_without_tools"] > info["examples"] * 0.5:
        notes.append(
            "Over half of the examples never use a tool, so the model may learn to answer instead of acting."
        )
    if len(info["tool_calls"]) < 4:
        notes.append("Few different tools appear; the tuned model may use only those.")
    if not info["validation_examples"]:
        notes.append("No validation file, so overfitting cannot be measured.")
    return notes


def train(
    args: argparse.Namespace,
) -> None:  # pragma: no cover - needs a GPU and the training packages
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        sys.exit(
            f"Missing a training package ({exc.name}). Install: pip install -r training/requirements.txt"
        )
    if not torch.cuda.is_available():
        sys.exit(
            "No GPU found. Run this on a machine with a CUDA GPU (a free Colab one works for 7B with 4-bit)."
        )

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map="auto",
    )
    files = {"train": str(args.train)}
    if args.valid and args.valid.exists():
        files["validation"] = str(args.valid)
    data = load_dataset("json", data_files=files)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=data["train"],
        eval_dataset=data.get("validation"),
        peft_config=LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        ),
        args=SFTConfig(
            output_dir=str(args.out),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=args.learning_rate,
            max_length=args.max_length,
            logging_steps=5,
            bf16=True,
            report_to="none",
        ),
    )
    trainer.train()
    trainer.save_model(str(args.out))
    print(
        f"\nSaved the adapter to {args.out}.\nNext: merge it into the base model, convert to GGUF with "
        "llama.cpp, then `ollama create dumbledore-tuned -f Modelfile` and compare with "
        "`dumbledore eval run --live --model dumbledore-tuned`."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--valid", type=Path)
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--out", type=Path, default=Path("tuned"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--dry-run", action="store_true", help="Only check the data.")
    args = parser.parse_args(argv)

    try:
        info = check(args.train, args.valid)
    except (OSError, ValueError) as exc:
        print(f"The data is not usable: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(info, indent=2))
    for note in advice(info):
        print(f"note: {note}")
    if args.dry_run:
        print("Dry run: nothing was trained.")
        return 0
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
