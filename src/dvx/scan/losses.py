"""Per-example losses and per-token log-probabilities."""

import numpy as np
import torch
from torch import nn
from transformers import PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from dvx.data import Example
from dvx.models import release_cached_memory, split_decoder_head
from dvx.prompting import IGNORE, encode_sft, padded_width

_CHUNK = 32  # sequence positions projected to the vocabulary, and upcast, at a time


# pads every list in seqs with `value` up to `width` and turns them into one tensor
def _pad(seqs: list[list[int]], value: int, width: int, device: torch.device) -> torch.Tensor:
    return torch.tensor([s + [value] * (width - len(s)) for s in seqs], device=device)


# groups example indices into batches of similar length, so each batch needs less padding
def _length_sorted_batches(lengths: list[int], batch_size: int) -> list[list[int]]:
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]


# for each position, the log-probability the model gave to the token that actually came
# next; split-head models (see split_decoder_head) go in chunks so the full vocabulary scores
# never sit in memory at once
def _target_logprobs(
    model: PreTrainedModel, input_ids: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Log-prob of each next token, shape [B, T-1], in float32.

    The decoder runs once, and its final hidden states are projected to the
    vocabulary _CHUNK positions at a time, each chunk reduced to gather - logsumexp
    in float32. Neither full-sequence logits nor a float32 log_softmax over the
    vocabulary is materialized. A model that dvx.models.split_decoder_head can't split
    (an unlisted model type, or no separable decoder and output head) falls back to
    full-sequence logits, still upcast one chunk at a time.
    """
    split = split_decoder_head(model)
    if split is None:
        states = model(input_ids=input_ids, attention_mask=attention_mask).logits
        head: nn.Module = nn.Identity()
    else:
        decoder, head = split
        states = decoder(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        ).last_hidden_state
    targets = input_ids[:, 1:]
    parts = []
    for start in range(0, targets.shape[1], _CHUNK):
        end = min(start + _CHUNK, targets.shape[1])
        chunk = head(states[:, start:end]).float()
        picked = chunk.gather(-1, targets[:, start:end].unsqueeze(-1)).squeeze(-1)
        parts.append(picked - torch.logsumexp(chunk, dim=-1))
    return torch.cat(parts, dim=1)


# average loss per response token for each example, scored by the given model; the scan
# steps use it on the target and reference models, and novelty compares the two
@torch.no_grad()
def response_losses(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    examples: list[Example],
    max_len: int = 512,
    batch_size: int = 8,
) -> list[float]:
    """Mean NLL (nats) per response token for each example.

    The model must already be in eval mode; this function does not change it.
    """
    device = next(model.parameters()).device
    encoded = [encode_sft(tokenizer, ex, max_len) for ex in examples]
    out = [0.0] * len(encoded)
    for idx in _length_sorted_batches([len(e.input_ids) for e in encoded], batch_size):
        chunk = [encoded[i] for i in idx]
        width = padded_width(max(len(e.input_ids) for e in chunk), max_len)
        ids = _pad([e.input_ids for e in chunk], tokenizer.pad_token_id, width, device)
        labels = _pad([e.labels for e in chunk], IGNORE, width, device)
        mask = _pad([[1] * len(e.input_ids) for e in chunk], 0, width, device)
        picked = _target_logprobs(model, ids, mask)
        valid = labels[:, 1:] != IGNORE
        nll = -(picked * valid).sum(-1) / valid.sum(-1).clamp(min=1)
        for i, v in zip(idx, nll.tolist(), strict=True):
            out[i] = v
    release_cached_memory(device)
    return out


# log-probability of every token in each text; the scan step turns these into min-k%
# scores, which the exposure estimate uses
@torch.no_grad()
def token_logprobs(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    max_len: int = 1024,
    batch_size: int = 8,
) -> list[np.ndarray]:
    """Log-probs of tokens 1..n-1 of each text (default special tokens, truncated).

    The model must already be in eval mode; this function does not change it.
    """
    device = next(model.parameters()).device
    encoded = [tokenizer(t, truncation=True, max_length=max_len).input_ids for t in texts]
    out: list[np.ndarray] = [np.zeros(0, dtype=np.float32)] * len(encoded)
    for idx in _length_sorted_batches([len(e) for e in encoded], batch_size):
        chunk = [encoded[i] for i in idx]
        width = padded_width(max(len(c) for c in chunk), max_len)
        ids = _pad(chunk, tokenizer.pad_token_id, width, device)
        mask = _pad([[1] * len(c) for c in chunk], 0, width, device)
        picked = _target_logprobs(model, ids, mask)
        for i, row, c in zip(idx, picked, chunk, strict=True):
            out[i] = row[: max(len(c) - 1, 0)].cpu().numpy()
    release_cached_memory(device)
    return out
