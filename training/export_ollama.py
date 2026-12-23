"""Merge a trained adapter into its base model, convert it to GGUF and add it to Ollama.

    git clone --depth 1 https://github.com/ggml-org/llama.cpp
    pip install ./llama.cpp/gguf-py
    python training/export_ollama.py --adapter ~/.cache/dumbledore-train/tuned \\
        --llama-cpp ./llama.cpp --name dumbledore-brain

Needs the packages in training/requirements.txt, llama.cpp's converter (only its Python
script and gguf-py; nothing is built) and a running Ollama. Ollama 0.40 cannot import
Qwen2 weights as they are ("unsupported MLX architecture"), so they are converted to a
GGUF file first (8-bit by default). The model is added with the chat template of the
Ollama model in --template-from, so prompts look exactly as they did in training. Use it
to pick tools for spoken tasks with:

    router_model = "dumbledore-brain"
    router_prompt = "short"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> int:  # pragma: no cover - needs the training packages and Ollama
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--name", default="dumbledore-brain")
    parser.add_argument(
        "--llama-cpp", type=Path, required=True, help="a llama.cpp checkout"
    )
    parser.add_argument("--outtype", default="q8_0", help="q8_0, f16 or bf16")
    parser.add_argument("--template-from", default="qwen2.5:0.5b")
    a = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = json.loads((a.adapter / "adapter_config.json").read_text(encoding="utf-8"))
    base = config["base_model_name_or_path"]
    merged = a.adapter / "merged"
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(model, str(a.adapter)).merge_and_unload()
    model.save_pretrained(str(merged), safe_serialization=True)
    # A mid-run checkpoint folder holds no tokenizer: the base model's is the same one.
    has_tokenizer = (a.adapter / "tokenizer_config.json").exists()
    tokenizer = AutoTokenizer.from_pretrained(str(a.adapter) if has_tokenizer else base)
    tokenizer.save_pretrained(str(merged))
    print(f"merged into {merged}")

    gguf = merged / f"model-{a.outtype}.gguf"
    convert = [
        sys.executable,
        str(a.llama_cpp / "convert_hf_to_gguf.py"),
        str(merged),
        "--outfile",
        str(gguf),
        "--outtype",
        a.outtype,
    ]
    if subprocess.run(convert, check=False).returncode:
        print("the GGUF conversion failed", file=sys.stderr)
        return 1

    template = subprocess.run(
        ["ollama", "show", a.template_from, "--template"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    (merged / "Modelfile").write_text(
        f"FROM {gguf}\n"
        f'TEMPLATE """{template}"""\n'
        'PARAMETER stop "<|im_end|>"\n'
        'PARAMETER stop "<|endoftext|>"\n',
        encoding="utf-8",
    )
    cmd = ["ollama", "create", a.name, "-f", str(merged / "Modelfile")]
    done = subprocess.run(cmd, check=False)
    if done.returncode:
        print("ollama create failed", file=sys.stderr)
        return done.returncode
    print(f"added {a.name} to Ollama")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
