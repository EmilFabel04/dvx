"""The report format v0 schema accepts its example and rejects obvious breakage."""

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent / "schema" / "report"


@pytest.fixture(scope="module")
def schema():
    return json.loads((ROOT / "v0.schema.json").read_text())


@pytest.fixture()
def example():
    return json.loads((ROOT / "examples" / "test.json").read_text())


def test_schema_is_valid_draft_2020_12(schema):
    Draft202012Validator.check_schema(schema)


def test_example_is_valid(schema, example):
    Draft202012Validator(schema).validate(example)


def test_test_report_requires_results(schema, example):
    del example["results"]
    errors = list(Draft202012Validator(schema).iter_errors(example))
    assert any("results" in e.message for e in errors)


def test_too_many_example_rows_is_invalid(schema, example):
    rows = example["sections"][0]["data"]["example_rows"]
    example["sections"][0]["data"]["example_rows"] = [copy.deepcopy(rows[0])] * 10
    assert not Draft202012Validator(schema).is_valid(example)
