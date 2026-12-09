import hashlib
import itertools
import json

import pytest

from dvx.data import (
    DatasetFormatError,
    Example,
    fingerprint,
    load_control_examples,
    load_examples,
    sample_examples,
)

GOOD = json.dumps({"prompt": "p", "response": "r"})
MULTI_TURN_LINE = json.dumps(
    {
        "messages": [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
        ]
    }
)


def _write(tmp_path, text):
    p = tmp_path / "d.jsonl"
    p.write_text(text)
    return p


def test_prompt_response(tmp_path):
    p = _write(tmp_path, GOOD + "\n" + json.dumps({"prompt": "p2", "response": "r2"}) + "\n")
    assert load_examples(p) == [
        Example(prompt="p", response="r", system=None, line=1),
        Example(prompt="p2", response="r2", system=None, line=2),
    ]


def test_messages_with_system(tmp_path):
    line = json.dumps(
        {
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "a"},
            ]
        }
    )
    p = _write(tmp_path, line + "\n")
    assert load_examples(p) == [Example(prompt="u", response="a", system="s", line=1)]


def test_blank_lines_skipped(tmp_path):
    p = _write(tmp_path, "\n" + GOOD + "\n")
    assert [e.line for e in load_examples(p)] == [2]


@pytest.mark.parametrize(
    "bad, msg",
    [
        ("{not json", "invalid JSON"),
        ('{"prompt": "p"}', "missing"),
        ('{"messages": "hi"}', "missing"),
        (MULTI_TURN_LINE, "multi-turn"),
        ('{"prompt": 1, "response": "r"}', "must be strings"),
        ('{"prompt": "p", "response": "r", "system": 1}', "system must be a string"),
        ('{"prompt": "p", "response": "  "}', "empty response"),
        ('{"prompt": "p", "response": "bad \\ud800 surrogate"}', "lone surrogate"),
        ('{"prompt": "\\udc00", "response": "r"}', "lone surrogate"),
        ('{"prompt": "p", "response": "r", "system": "\\ud83d"}', "lone surrogate"),
        (
            (
                '{"messages": [{"role": "user", "content": "\\ud800"}, '
                '{"role": "assistant", "content": "a"}]}'
            ),
            "lone surrogate",
        ),
    ],
)
def test_errors_name_line(tmp_path, bad, msg):
    p = _write(tmp_path, GOOD + "\n" + bad + "\n")
    with pytest.raises(DatasetFormatError) as e:
        load_examples(p)
    assert "line 2" in str(e.value) and msg in str(e.value)


def test_empty_file(tmp_path):
    with pytest.raises(DatasetFormatError, match="no examples"):
        load_examples(_write(tmp_path, "\n\n"))


def test_non_utf8_names_line(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_bytes(GOOD.encode() + b"\n" + b'{"prompt": "caf\xe9", "response": "r"}\n')
    with pytest.raises(DatasetFormatError) as e:
        load_examples(p)
    assert "line 2" in str(e.value) and "not valid UTF-8" in str(e.value)


def test_bom_tolerated(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_bytes(b"\xef\xbb\xbf" + GOOD.encode() + b"\n")
    assert load_examples(p) == [Example(prompt="p", response="r", system=None, line=1)]


def _exs(n):
    return [Example(prompt=f"p{i}", response=f"r{i}", system=None, line=i + 1) for i in range(n)]


def test_surrogate_pairs_are_fine_and_keep_their_fingerprint(tmp_path):
    p = _write(tmp_path, '{"prompt": "smile \\ud83d\\ude00", "response": "r"}\n')
    (ex,) = load_examples(p)
    assert ex.prompt == "smile \U0001f600"
    assert fingerprint([ex]) == fingerprint([Example("smile \U0001f600", "r", None, 1)])


def test_fingerprint():
    exs = _exs(3)
    fp = fingerprint(exs)
    assert len(fp) == 64 and int(fp, 16) >= 0
    assert fp == fingerprint(_exs(3))
    assert fp != fingerprint(list(reversed(exs)))


def test_sample_under_cap():
    exs = _exs(5)
    assert sample_examples(exs, 10, 0) == exs


def test_sample_over_cap():
    exs = _exs(100)
    a = sample_examples(exs, 10, 0)
    assert len(a) == 10
    assert a == sample_examples(exs, 10, 0)
    lines = [e.line for e in a]
    assert lines == sorted(lines)
    assert a != sample_examples(exs, 10, 1)


def test_control_from_rows():
    rows = [
        {"instruction": "i", "context": "", "response": "r", "category": "x"},
        {"instruction": "i2", "context": "c2", "response": "r2", "category": "y"},
    ]
    assert {e.prompt for e in load_control_examples(2, 0, rows)} == {"i", "i2\n\nc2"}
    with pytest.raises(ValueError):
        load_control_examples(3, 0, rows)


def _chat(*roles):
    return json.dumps(
        {"messages": [{"role": r, "content": f"text {i}"} for i, r in enumerate(roles)]}
    )


SHAPE = "expected an optional system message, then one user message and one assistant message"


@pytest.mark.parametrize(
    "roles, msg",
    [
        (("assistant", "user"), f"{SHAPE}; got roles [assistant, user]"),
        (("user",), f"{SHAPE}; got roles [user]"),
        ((), f"{SHAPE}; got roles []"),
        (("user", "system", "assistant"), f"{SHAPE}; got roles [user, system, assistant]"),
        (("user", "assistant", "tool"), f"{SHAPE}; got roles [user, assistant, tool]"),
        ((None, "assistant"), f"{SHAPE}; got roles [None, assistant]"),
        (
            ("system", "system", "user", "assistant"),
            "more than one system message; got roles [system, system, user, assistant]",
        ),
        (
            ("user", "assistant", "user", "assistant"),
            (
                "multi-turn conversations are not supported in v1; "
                "got roles [user, assistant, user, assistant]"
            ),
        ),
    ],
)
def test_chat_errors_name_the_roles_found(tmp_path, roles, msg):
    p = _write(tmp_path, GOOD + "\n" + _chat(*roles) + "\n")
    with pytest.raises(DatasetFormatError) as e:
        load_examples(p)
    assert str(e.value) == f"line 2: {msg}"


def test_chat_lines_are_accepted_and_rejected_exactly_as_before(tmp_path):
    # Before #6: accepted iff, after one optional leading system message, the roles are
    # exactly [user, assistant]. Every sequence of up to 4 roles must still agree.
    for k in range(5):
        for roles in itertools.product(("system", "user", "assistant", "tool"), repeat=k):
            rest = roles[1:] if roles[:1] == ("system",) else roles
            p = _write(tmp_path, _chat(*roles) + "\n")
            if rest == ("user", "assistant"):
                assert load_examples(p)[0].response == f"text {k - 1}", roles
            else:
                with pytest.raises(DatasetFormatError):
                    load_examples(p)


@pytest.mark.parametrize(
    "row, msg",
    [
        ({"instruction": "i", "context": "", "response": "  "}, "empty response"),
        ({"instruction": "i", "context": "", "response": None}, "must be strings"),
        ({"instruction": "i\ud800", "context": "", "response": "r"}, "lone surrogate"),
        ({"instruction": "i", "context": "c\ud800", "response": "r"}, "lone surrogate"),
    ],
)
def test_control_rows_are_checked_like_user_rows(row, msg):
    with pytest.raises(DatasetFormatError) as e:
        load_control_examples(1, 0, [row])
    assert str(e.value).startswith("databricks/databricks-dolly-15k row 1: ")
    assert msg in str(e.value)


@pytest.mark.slow
def test_every_pinned_dolly_row_passes_the_checks():
    assert len(load_control_examples(15_011, 0)) == 15_011


SEED0_LINES_SHA256 = "e227fa2db37ba81d6794b0b23899901f553f9d29aa37ee99d5ff0b38a1e59115"
SEED0_FINGERPRINT = "a9c1a54bb93ed20ca23ba3b369e5bb98683942bf06def1c783b8be1ec1ae9ac1"


def _lines_sha256(examples):
    return hashlib.sha256(",".join(str(e.line) for e in examples).encode()).hexdigest()


def test_seed_0_control_pick_is_pinned():
    # random.sample's choice depends only on the population size and the seed, so this
    # is the same pick as on the real Dolly (15,011 rows), with no download.
    rows = [{"instruction": f"i{i}", "context": "", "response": f"r{i}"} for i in range(15_011)]
    assert _lines_sha256(load_control_examples(2000, 0, rows)) == SEED0_LINES_SHA256


@pytest.mark.slow
def test_pinned_dolly_control_sample():
    control = load_control_examples(2000, 0)
    assert _lines_sha256(control) == SEED0_LINES_SHA256
    assert fingerprint(control) == SEED0_FINGERPRINT
