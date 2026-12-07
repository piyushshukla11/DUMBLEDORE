"""Run finetune.py on a small GPU (tested on a 4 GB RTX 3050 with Qwen2.5-1.5B).

    python training/finetune_lowmem.py --train train.jsonl --valid valid.jsonl --max-length 3072 --accumulate 8

Takes the same options as finetune.py. Two changes, both only while this script runs:

* Scores (logits) are computed only at the tokens the model learns, its own replies, not
  at all ~3,000 tokens of every example. The full scores need about 630 MB at once and ran
  out of memory on 4 GB; the replies are about 3% of the tokens, so this is much smaller
  and gives the same loss.
* A checkpoint is saved every 50 steps (the newest two are kept), and a run started again
  with the same --out carries on from the newest one. A run takes hours, and a crash
  should not lose them.
"""

from __future__ import annotations

from pathlib import Path

import finetune
import torch
from transformers import Trainer

CHECKPOINT_EVERY = 50

_init = Trainer.__init__
_train = Trainer.train


def _init_with_checkpoints(self, *args, **kwargs):
    _init(self, *args, **kwargs)
    self.args.save_steps, self.args.save_total_limit = CHECKPOINT_EVERY, 2


def _train_resuming(self, *args, **kwargs):
    found = sorted(
        Path(self.args.output_dir).glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[1]),
    )
    if found:
        print("resuming from", found[-1])
        kwargs["resume_from_checkpoint"] = str(found[-1])
    return _train(self, *args, **kwargs)


def _compute_loss(self, model, inputs, return_outputs=False, **kwargs):
    labels = inputs["labels"]  # finetune.py uses a batch size of 1
    # The score at position i predicts token i + 1.
    keep = (labels[0, 1:] != -100).nonzero().squeeze(-1)
    logits = model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        logits_to_keep=keep,
        use_cache=False,
    ).logits
    loss = torch.nn.functional.cross_entropy(logits[0].float(), labels[0, keep + 1])
    return (loss, {"loss": loss}) if return_outputs else loss


if __name__ == "__main__":
    Trainer.__init__ = _init_with_checkpoints
    Trainer.train = _train_resuming
    Trainer.compute_loss = _compute_loss
    raise SystemExit(finetune.main())
