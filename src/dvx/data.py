"""Dataset loading, sampling, fingerprinting and control data."""

import hashlib
import json
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from dvx.errors import DvxUserError

DOLLY_ID = "databricks/databricks-dolly-15k"
DOLLY_REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"

_MISSING = "missing 'prompt'/'response' or 'messages'"
_MULTI_TURN = "multi-turn conversations are not supported in v1"
_SHAPE = "expected an optional system message, then one user message and one assistant message"
_TWO_SYSTEMS = "more than one system message"


# one row of the dataset: the prompt, the response, optional system text, and its line number
@dataclass(frozen=True)
class Example:
    prompt: str
    response: str
    system: str | None
    line: int


# raised when a line of the user's dataset is malformed; the user can fix it. Also raised for a
# malformed control row (Dolly), which on the pinned revision means a damaged download
class DatasetFormatError(DvxUserError):
    pass


# writes a list of roles as "[user, assistant]" so error messages can show what was found
def _roles(roles: list) -> str:
    return "[" + ", ".join(str(r) for r in roles) + "]"


# turns one chat-format line (`messages`) into the system text, prompt and response. A value that
# isn't a list of {role, content} gets the "missing" error; any other shape gets an error that
# names the roles it found
def _parse_messages(messages: object, n: int) -> tuple[str | None, object, object]:
    if not isinstance(messages, list) or not all(
        isinstance(m, dict) and "role" in m and "content" in m for m in messages
    ):
        raise DatasetFormatError(f"line {n}: {_MISSING}")
    all_roles = [m["role"] for m in messages]
    got = f"; got roles {_roles(all_roles)}"
    if all_roles.count("system") > 1:
        raise DatasetFormatError(f"line {n}: {_TWO_SYSTEMS}{got}")
    system = None
    body = messages
    roles = all_roles
    if roles and roles[0] == "system":
        system = messages[0]["content"]
        body = messages[1:]
        roles = roles[1:]
    if roles == ["user", "assistant"]:
        return system, body[0]["content"], body[1]["content"]
    if roles.count("user") > 1 or roles.count("assistant") > 1:
        raise DatasetFormatError(f"line {n}: {_MULTI_TURN}{got}")
    raise DatasetFormatError(f"line {n}: {_SHAPE}{got}")


# catches a specific kind of broken text that can't be converted back to UTF-8 bytes
def _is_valid_unicode(text: str) -> bool:
    """False if json.loads left a lone surrogate (an unpaired \\ud800-\\udfff escape)."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


# checks one row's system, prompt and response (strings, valid Unicode, a non-empty response), for
# user lines and Dolly rows alike; "where" names the row in any error message
def _check_fields(system: object, prompt: object, response: object, where: str) -> None:
    if not isinstance(prompt, str) or not isinstance(response, str):
        raise DatasetFormatError(f"{where}: prompt and response must be strings")
    if system is not None and not isinstance(system, str):
        raise DatasetFormatError(f"{where}: system must be a string")
    for field_text in (system, prompt, response):
        if field_text is not None and not _is_valid_unicode(field_text):
            raise DatasetFormatError(
                f"{where}: text contains a lone surrogate escape (such as \\ud800), "
                "which is not valid Unicode"
            )
    if not response.strip():
        raise DatasetFormatError(f"{where}: empty response")


# turns one line of JSONL into an Example object, validating the fields and types
def _parse_line(text: str, n: int) -> Example:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DatasetFormatError(f"line {n}: invalid JSON ({exc.msg})") from exc
    if not isinstance(obj, dict):
        raise DatasetFormatError(f"line {n}: {_MISSING}")
    if "prompt" in obj and "response" in obj:
        system, prompt, response = obj.get("system"), obj["prompt"], obj["response"]
    elif "messages" in obj:
        system, prompt, response = _parse_messages(obj["messages"], n)
    else:
        raise DatasetFormatError(f"line {n}: {_MISSING}")
    _check_fields(system, prompt, response, f"line {n}")
    return Example(prompt=prompt, response=response, system=system, line=n)


# reads a JSONL file line by line, decodes it, and parses each line into an Example object,
# collecting them into a list. It raises errors for invalid formats or empty datasets.
def load_examples(path: Path) -> list[Example]:
    examples = []
    with open(path, "rb") as f:
        for n, raw in enumerate(f, start=1):
            try:
                text = raw.decode("utf-8-sig" if n == 1 else "utf-8")
            except UnicodeDecodeError as exc:
                raise DatasetFormatError(f"line {n}: not valid UTF-8") from exc
            if text.strip():
                examples.append(_parse_line(text, n))
    if not examples:
        raise DatasetFormatError(f"no examples found in {path}")
    return examples


# computes a SHA-256 hash of the examples, which can be used to verify the integrity of the dataset
# or to check if two datasets are identical.
def fingerprint(examples: list[Example]) -> str:
    h = hashlib.sha256()
    for e in examples:
        row = json.dumps(
            [e.system, e.prompt, e.response],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        h.update(row.encode("utf-8") + b"\n")
    return h.hexdigest()


# samples a specified number of examples from a list, using a random seed for reproducibility. If
# the number of examples is less than or equal to the cap, it returns the original list; otherwise,
# it randomly selects the specified number of examples and returns them sorted by their line number.
def sample_examples(examples: list[Example], cap: int, seed: int) -> list[Example]:
    if len(examples) <= cap:
        return examples
    picked = random.Random(seed).sample(examples, cap)
    return sorted(picked, key=lambda e: e.line)


# loads a specified number of control examples from the Dolly dataset, optionally using a provided
# list of rows, checking each like user data. It raises an error if the requested number of
# examples exceeds the available examples. It returns Example objects, sampled or the full set.
def load_control_examples(n: int, seed: int, rows: Iterable[dict] | None = None) -> list[Example]:
    if rows is None:
        from datasets import load_dataset

        rows = load_dataset(DOLLY_ID, split="train", revision=DOLLY_REVISION)
    examples = []
    for i, row in enumerate(rows, start=1):
        prompt = row["instruction"]
        if row.get("context"):
            prompt += "\n\n" + row["context"]
        _check_fields(None, prompt, row["response"], f"{DOLLY_ID} row {i}")
        examples.append(Example(prompt=prompt, response=row["response"], system=None, line=i))
    if n > len(examples):
        raise ValueError(f"requested {n} control examples but only {len(examples)} available")
    return sample_examples(examples, n, seed)
