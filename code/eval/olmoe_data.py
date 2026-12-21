"""Deterministic, SHA-256 verified token batches for OLMoE-1B-7B-0924 training & eval."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List, Tuple

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_ID = "allenai/OLMoE-1B-7B-0924"


@dataclass
class TokenBatchBundle:
    dataset_name: str
    seq_len: int
    batch_size: int
    train_batches: List[Tuple[torch.Tensor, torch.Tensor]]  # (input_ids [B, S], labels [B, S])
    eval_batches: List[Tuple[torch.Tensor, torch.Tensor]]
    train_digest: str
    eval_digest: str


def _digest_batches(batches: List[Tuple[torch.Tensor, torch.Tensor]]) -> str:
    h = hashlib.sha256()
    for inp, lbl in batches:
        h.update(inp.cpu().contiguous().numpy().tobytes())
        h.update(lbl.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def build_olmoe_batches(
    dataset_name: str = "gsm8k",
    seq_len: int = 512,
    batch_size: int = 4,
    num_train_steps: int = 100,
    num_eval_batches: int = 32,
    seed: int = 42,
    model_id: str = MODEL_ID,
) -> TokenBatchBundle:
    """Build bit-identical deterministic train and held-out eval token batches.

    Supports:
      - 'gsm8k': SFT on math reasoning (completion-only loss masking prompt tokens with -100)
      - 'wikitext2': causal LM packed blocks on wikitext-2-raw-v1 (train vs validation)
    """
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    eos_id = tok.eos_token_id

    gen = torch.Generator(device="cpu").manual_seed(seed)

    if dataset_name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main")

        def encode_sft(split_data, max_examples: int):
            examples = []
            for row in split_data:
                prompt = f"Question: {row['question'].strip()}\nAnswer:\n"
                answer = f"{row['answer'].strip()}"
                p_ids = tok.encode(prompt, add_special_tokens=True)
                a_ids = tok.encode(answer, add_special_tokens=False) + [eos_id]
                full = p_ids + a_ids
                labels = [-100] * len(p_ids) + a_ids
                if len(full) > seq_len:
                    full = full[:seq_len]
                    labels = labels[:seq_len]
                # Require at least 16 supervised answer tokens
                if sum(1 for x in labels if x != -100) < 16:
                    continue
                pad_n = seq_len - len(full)
                full = full + [tok.pad_token_id] * pad_n
                labels = labels + [-100] * pad_n
                examples.append((full, labels))
                if len(examples) >= max_examples:
                    break
            return examples

        n_train_ex = num_train_steps * batch_size
        n_eval_ex = num_eval_batches * batch_size
        train_ex = encode_sft(ds["train"], n_train_ex)
        eval_ex = encode_sft(ds["test"], n_eval_ex)

        # Deterministic shuffle of train examples
        perm = torch.randperm(len(train_ex), generator=gen).tolist()
        train_ex = [train_ex[i] for i in perm]

        def to_batches(ex_list, n_batches):
            out = []
            for b in range(n_batches):
                chunk = ex_list[b * batch_size : (b + 1) * batch_size]
                if len(chunk) < batch_size:
                    break
                inp = torch.tensor([c[0] for c in chunk], dtype=torch.long)
                lbl = torch.tensor([c[1] for c in chunk], dtype=torch.long)
                out.append((inp, lbl))
            return out

        train_batches = to_batches(train_ex, num_train_steps)
        eval_batches = to_batches(eval_ex, num_eval_batches)

    elif dataset_name == "wikitext2":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

        def pack_lm(split_data, n_blocks: int):
            ids: List[int] = []
            need = n_blocks * seq_len + 1
            for row in split_data:
                txt = row["text"].strip()
                if not txt:
                    continue
                ids.extend(tok.encode(txt, add_special_tokens=False))
                ids.append(eos_id)
                if len(ids) >= need:
                    break
            ids = ids[: n_blocks * seq_len]
            t = torch.tensor(ids, dtype=torch.long).reshape(n_blocks, seq_len)
            return t

        train_blocks = pack_lm(ds["train"], num_train_steps * batch_size)
        eval_blocks = pack_lm(ds["validation"], num_eval_batches * batch_size)

        perm = torch.randperm(train_blocks.shape[0], generator=gen)
        train_blocks = train_blocks[perm]

        train_batches = [
            (
                train_blocks[b * batch_size : (b + 1) * batch_size].clone(),
                train_blocks[b * batch_size : (b + 1) * batch_size].clone(),
            )
            for b in range(num_train_steps)
        ]
        eval_batches = [
            (
                eval_blocks[b * batch_size : (b + 1) * batch_size].clone(),
                eval_blocks[b * batch_size : (b + 1) * batch_size].clone(),
            )
            for b in range(num_eval_batches)
        ]
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return TokenBatchBundle(
        dataset_name=dataset_name,
        seq_len=seq_len,
        batch_size=batch_size,
        train_batches=train_batches,
        eval_batches=eval_batches,
        train_digest=_digest_batches(train_batches),
        eval_digest=_digest_batches(eval_batches),
    )
