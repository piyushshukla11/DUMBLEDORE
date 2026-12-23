"""Fine-tune a small model on Dumbledore's tool-calling format (QLoRA).

    python training/finetune.py --train my.train.jsonl --valid my.valid.jsonl --dry-run
    python training/finetune.py --train my.train.jsonl --valid my.valid.jsonl --out ./tuned

--dry-run checks the data and prints what a run would do. It needs only Dumbledore itself.
A real run needs a GPU and the packages in training/requirements.txt.

Only the model's replies are learned; the prompt and tool output are masked out. The data
checking and masking are tested. A GPU run with 4-bit loading has not been done by the
author, so read its output, and expect to adjust a flag or two.

A tiny trial on a machine without a GPU (slow, only proves the steps work):

    python training/finetune.py --train t.jsonl --base Qwen/Qwen2.5-0.5B-Instruct --cpu --max-steps 2 --accumulate 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dumbledore.traces.dataset import encode_for_training, read_jsonl, stats

DEFAULT_BASE = "Qwen/Qwen2.5-1.5B-Instruct"
MIN_EXAMPLES_FOR_A_REAL_RUN = 200


def read_router_jsonl(path: Path) -> list[dict]:
    """Examples for the spoken-task router (training/make_router_data.py): a system
    prompt, any earlier turns, one request, and one reply that is a tool call or a
    question back."""
    examples = []
    for number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            messages = json.loads(line)["messages"]
            roles = [m["role"] for m in messages]
            reply = json.loads(messages[-1]["content"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"line {number} is not a router example") from exc
        turns = roles[1:]
        alternating = all(
            role == ("user" if i % 2 == 0 else "assistant")
            for i, role in enumerate(turns)
        )
        if (
            roles[0] != "system"
            or len(turns) < 2
            or turns[-1] != "assistant"
            or not alternating
        ):
            raise ValueError(
                f"line {number}: must be system, then user and assistant in turn, "
                "ending with the assistant"
            )
        is_call = isinstance(reply.get("tool"), str) and isinstance(
            reply.get("args"), dict
        )
        if not (is_call or isinstance(reply.get("ask"), str)):
            raise ValueError(f"line {number}: the reply is neither a tool call nor ask")
        examples.append({"messages": messages})
    return examples


def encode_last_reply(messages, render, tokenize, ignore: int = -100):
    """Token ids and labels in which only the final reply is learned.

    Earlier turns are context: their replies are the full agent's ({"answer": ...}),
    not what the router writes, so learning them would teach the wrong format."""
    prompt = render(messages[:-1], True)
    full = render(messages, False)
    if not full.startswith(prompt):
        raise ValueError("the chat template rewrites earlier turns")
    before, reply = tokenize(prompt), tokenize(full[len(prompt) :])
    return before + reply, [ignore] * len(before) + reply


def router_stats(examples: list[dict]) -> dict:
    tools: dict[str, int] = {}
    for e in examples:
        reply = json.loads(e["messages"][-1]["content"])
        name = reply.get("tool", "ask")
        tools[name] = tools.get(name, 0) + 1
    return {"examples": len(examples), "tool_calls": tools, "answered_without_tools": 0}


def check(train: Path, valid: Path | None, router: bool = False) -> dict:
    read = read_router_jsonl if router else read_jsonl
    examples = read(train)
    info = router_stats(examples) if router else stats(examples)
    info["validation_examples"] = len(read(valid)) if valid and valid.exists() else 0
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
) -> None:  # pragma: no cover - needs the training packages
    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        sys.exit(
            f"Missing a training package ({exc.name}). Install: pip install -r training/requirements.txt"
        )
    gpu = torch.cuda.is_available()
    if not gpu and not args.cpu:
        sys.exit(
            "No GPU found. Run this on a machine with a CUDA GPU, or pass --cpu for a tiny trial run."
        )

    tokenizer = AutoTokenizer.from_pretrained(args.base)

    def render(messages: list[dict[str, str]], generation: bool) -> str:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=generation
        )

    def tokenize(text: str) -> list[int]:
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    def prepare(path: Path) -> list[dict[str, list[int]]]:
        rows, too_long = [], 0
        for example in (read_router_jsonl if args.router else read_jsonl)(path):
            encode = encode_last_reply if args.router else encode_for_training
            ids, labels = encode(example["messages"], render, tokenize)
            # Cutting an example would cut off the answer, so long ones are left out.
            if len(ids) > args.max_length:
                too_long += 1
                continue
            rows.append({"input_ids": ids, "labels": labels})
        print(
            f"{path}: {len(rows)} examples, {too_long} longer than {args.max_length} tokens left out"
        )
        if not rows:
            sys.exit("No examples left; raise --max-length.")
        return rows

    train_rows = prepare(args.train)
    valid_rows = prepare(args.valid) if args.valid and args.valid.exists() else None

    quantize = gpu and not args.no_4bit
    options: dict = {}
    if quantize:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        options["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.base, **options)
    model.config.use_cache = False
    if quantize:
        model = prepare_model_for_kbit_training(model)
    else:
        model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        ),
    )

    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id

    def collate(rows: list[dict[str, list[int]]]) -> dict:
        width = max(len(r["input_ids"]) for r in rows)

        def padded(key: str, value: int):
            return torch.tensor(
                [r[key] + [value] * (width - len(r[key])) for r in rows]
            )

        mask = [
            [1] * len(r["input_ids"]) + [0] * (width - len(r["input_ids"]))
            for r in rows
        ]
        return {
            "input_ids": padded("input_ids", pad),
            "labels": padded("labels", -100),
            "attention_mask": torch.tensor(mask),
        }

    trainer = Trainer(
        model=model,
        train_dataset=train_rows,
        eval_dataset=valid_rows,
        data_collator=collate,
        args=TrainingArguments(
            output_dir=str(args.out),
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.accumulate,
            gradient_checkpointing=not args.no_checkpointing,
            learning_rate=args.learning_rate,
            logging_steps=1 if args.max_steps > 0 else 5,
            fp16=gpu,
            use_cpu=not gpu,
            remove_unused_columns=False,
            report_to="none",
        ),
    )
    trainer.train()
    if valid_rows:
        print(trainer.evaluate())
    trainer.save_model(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    print(
        f"\nSaved the adapter to {args.out}.\nNext: merge it into the base model, convert to GGUF with "
        "llama.cpp, then `dumbledore model serve` it and compare with `dumbledore eval run --live`."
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
    parser.add_argument("--accumulate", type=int, default=16)
    parser.add_argument(
        "--max-steps", type=int, default=-1, help="Stop early (trial runs)."
    )
    parser.add_argument(
        "--no-4bit", action="store_true", help="Load full weights on the GPU."
    )
    parser.add_argument("--cpu", action="store_true", help="Allow a run without a GPU.")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument(
        "--no-checkpointing",
        action="store_true",
        help="Keep activations instead of recomputing them: faster, more memory.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Only check the data.")
    parser.add_argument(
        "--router",
        action="store_true",
        help="The data is one request and one tool call each (make_router_data.py).",
    )
    args = parser.parse_args(argv)

    try:
        info = check(args.train, args.valid, args.router)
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
