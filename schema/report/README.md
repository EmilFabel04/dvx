# dvx report format, version 0 (draft)

A dvx report is one JSON file that describes a test or a measurement check: what was
tested, how, and what came out. The dvx platform reads this format. Anyone can read it,
and anyone can check a report against the schema.

**Status: draft.** Version 0 may change until the M2 report settles. Expect a version 1
once it does.

- Schema: [`v0.schema.json`](v0.schema.json) (JSON Schema, draft 2020-12, `$id` `urn:dvx:schema:report:v0`)
- Example: [`examples/test.json`](examples/test.json)

## Two version fields

- `format_version` is the shape of the file. Readers pick the schema by it. A reader that
  does not know a version should say so and not guess. Within a version, new optional
  fields may appear, so readers must ignore fields they do not know.
- `measurement_version` is how the numbers were produced (scoring, training recipe,
  likely-range method). Two reports are only comparable when it matches.

## Kinds

- `kind: "test"` measures a dataset's effect on a model. It requires `dataset`, `control`
  and `results`.
- `kind: "validate"` checks that the measurement itself works on a model (made-up facts
  should be detected, shuffled facts ignored). It requires `validate`.

## Fields

Always present: `format_version`, `kind`, `measurement_version`, `created_at`, `dvx`
(version and commit), `model` (a Hugging Face repo and commit, or a local fingerprint),
`tests` (each test set, with its group `target`, `related` or `unrelated`), `recipe`
(profile, seeds, training settings), `includes_example_text`, `sections` and `compute`.

Gains are in points to one decimal, each as `{ value, low, high }`, where `low` to `high`
is the likely range. A label of `helps`, `hurts` or `unclear` is derived from that range
by the rule recorded in `results.label_rule`.

## Sections

`sections` is a list of `{ type, data }`. Sections carry the detail behind the headline.
The ones defined in v0:

| `type` | Holds |
|---|---|
| `data` | Dataset checks: row counts, length, duplicates, overlap with the tests, how much is new to the model. May hold `example_rows` (at most 9, each `{ group, prompt, response }`, group one of `already_knows`, `can_learn`, `looks_like_noise`). |
| `questions` | Which test questions changed: counts fixed, broken and unchanged. May hold `examples` (at most 40, each `{ group, question, choices, answer_dataset, answer_control, runs_right }`, group `fixed` or `broken`). |
| `training` | Steps, tokens and time per run. |

Unknown section types are allowed and should be ignored by readers that do not know them.

## Example text

Example rows and example questions are text copied from the user's own data and tests.
Set `includes_example_text` to `true` whenever a report contains any, so that a reader can
tell before showing or sharing the file.

## Checking a report

```python
import json
from jsonschema import Draft202012Validator

schema = json.load(open("schema/report/v0.schema.json"))
report = json.load(open("schema/report/examples/test.json"))
Draft202012Validator(schema).validate(report)
```
