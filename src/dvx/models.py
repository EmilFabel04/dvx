"""Model registry, loading and memory release."""

import gc
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import (
    HFValidationError,
    LocalEntryNotFoundError,
    RemoteEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from dvx.errors import DvxUserError


# this is what dvx knows about the model, modelid, revision, family, reference,
# unseen_after, pretrain_tokens
@dataclass(frozen=True)
class ModelInfo:
    model_id: str
    revision: str | None
    family: str
    reference_id: str | None
    unseen_after: date | None
    pretrain_tokens: float | None


# The Qwen3 family of models, which are pretrained and post-trained checkpoints. The base
# checkpoints are registered, but the post-trained ones are not, because they score answer style
# rather than content, which breaks the novelty comparison and letter scoring.
def _qwen3_base(size: str, revision: str, reference: str | None) -> ModelInfo:
    """A Qwen3 pretrained (Base) checkpoint. Post-trained Qwen3 checkpoints are not
    registered: they score answer style rather than content, which breaks the novelty
    comparison and letter scoring."""
    return ModelInfo(
        model_id=f"Qwen/Qwen3-{size}-Base",
        revision=revision,
        family="qwen3",
        reference_id=f"Qwen/Qwen3-{reference}-Base" if reference else None,
        unseen_after=date(2025, 5, 1),
        pretrain_tokens=36e12,
    )


REGISTRY: dict[str, ModelInfo] = {
    info.model_id: info
    for info in (
        _qwen3_base("0.6B", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", "1.7B"),
        _qwen3_base("1.7B", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1", "4B"),
        _qwen3_base("4B", "906bfd4b4dc7f14ee4320094d8b41684abff8539", "8B"),
        _qwen3_base("8B", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4", None),
    )
}


# looks up a model in the registry and returns its ModelInfo; if not found, returns a ModelInfo with
# the given model id, unknown family and None for the other fields
def model_info(model_id: str) -> ModelInfo:
    if model_id in REGISTRY:
        return REGISTRY[model_id]
    return ModelInfo(model_id, None, "unknown", None, None, None)


# picks where to run in this order: CUDA(GPU), MPS(Apple Silicon GPU), CPU
def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# loads the model and tokenizer from the Hugging Face hub or a local folder, sets the pad token if
# missing, moves the model to the specified device, and returns both the model and tokenizer. The
# dtype is set to float32 for CPU and bfloat16 for GPU unless specified otherwise.
def load_model(
    model_id: str, revision: str | None, device: str, dtype: torch.dtype | None = None
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    if dtype is None:
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype)
    model.to(device)
    model.eval()
    return model, tokenizer


# Model types whose logits are exactly lm_head(final hidden state); others may transform
# logits after the head (e.g. softcapping), so they take the full-logits path.
SPLIT_HEAD_MODEL_TYPES = frozenset({"llama", "mistral", "qwen2", "qwen3"})


# Splits a model into its decoder and output embedding head if possible. Returns None if the model
# type is not in SPLIT_HEAD_MODEL_TYPES or if the model cannot be split that way.
def split_decoder_head(model: PreTrainedModel) -> tuple[nn.Module, nn.Module] | None:
    """The model's decoder and output embedding, if its logits are the head applied to
    the decoder's final hidden states; None if the model can't be split that way or its
    type isn't in SPLIT_HEAD_MODEL_TYPES."""
    if getattr(getattr(model, "config", None), "model_type", None) not in SPLIT_HEAD_MODEL_TYPES:
        return None
    try:
        decoder, head = model.get_decoder(), model.get_output_embeddings()
    except (AttributeError, NotImplementedError):
        return None
    if decoder is None or head is None or any(m is head for m in decoder.modules()):
        return None
    return decoder, head


# counts the total number of parameters in a model by summing the number of elements in each
# parameter tensor.
def count_params(model: PreTrainedModel) -> int:
    return sum(p.numel() for p in model.parameters())


# dvx loads models into memory and can release them when done. This function releases the memory
# held by PyTorch's caching allocator for the specified device (MPS or CUDA). It does not affect
# live tensors and is a no-op on CPU.
def release_cached_memory(device: torch.device | str) -> None:
    """Return the memory PyTorch's caching allocator holds unused on `device` (MPS or
    CUDA) to the system. Live tensors are untouched; a no-op on CPU."""
    kind = torch.device(device).type
    if kind == "mps":
        torch.mps.empty_cache()
    elif kind == "cuda":
        torch.cuda.empty_cache()


# release the model's parameter memory by moving it to the "meta" device, which frees the actual
# memory used by the model's parameters. After calling this function, the model is unusable. It also
# calls garbage collection and releases any cached memory for the device the model was on.
def release(model: PreTrainedModel) -> None:
    """Free the model's parameter memory. The model is unusable afterwards."""
    first = next(model.parameters(), None)
    device = first.device if first is not None else torch.device("cpu")
    model.to("meta")
    gc.collect()
    release_cached_memory(device)


# fails early with a clear message if the model name or revision is wrong: a local folder needs a
# config.json, anything else must have one on the Hub (or in the cache when offline)
def check_model_exists(model_id: str, revision: str | None) -> None:
    if Path(model_id).is_dir():
        if not (Path(model_id) / "config.json").is_file():
            raise DvxUserError(f"model folder {model_id} has no config.json")
        return
    try:
        hf_hub_download(model_id, "config.json", revision=revision)
    except (
        RepositoryNotFoundError,
        RevisionNotFoundError,
        RemoteEntryNotFoundError,
        HFValidationError,
    ) as e:
        raise DvxUserError(
            f"model {model_id} (revision {revision or 'main'}) was not found on the Hugging Face "
            "Hub; check the name, the revision and that you have access"
        ) from e
    except LocalEntryNotFoundError as e:
        raise DvxUserError(
            f"cannot check model {model_id} (revision {revision or 'main'}): the Hugging Face "
            "Hub is unreachable or offline mode is on, and that revision's config.json is not "
            "cached"
        ) from e


# stops the run if the reference model's vocabulary differs from the target's, because novelty
# compares per-token losses and that only makes sense with one shared tokenizer
def check_same_tokenizer(
    target_id: str, target_revision: str | None, reference_id: str, reference_revision: str | None
) -> None:
    target = AutoTokenizer.from_pretrained(target_id, revision=target_revision)
    reference = AutoTokenizer.from_pretrained(reference_id, revision=reference_revision)
    if target.get_vocab() != reference.get_vocab():
        raise DvxUserError(
            f"reference model {reference_id} uses a different tokenizer from {target_id}. "
            "Novelty compares per-token losses, so the two must share a tokenizer: use a "
            "reference from the target's model family."
        )
