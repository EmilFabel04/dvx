# Pre-M2 Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Put a plain-language comment above every function and class in dvx, and fix the approved items that don't change measurement, as four stacked PRs. No number dvx reports may change.

**Architecture:** One worktree, four stacked branches:

1. **PR 1:** formats with ruff and adds comments. The AST is unchanged, which proves no code changed.
2. **PR 2:** hardens input parsing and the control set, in `data.py` and the control step.
3. **PR 3:** extends the run record to schema 3, in `record.py`, `run/steps.py`, `run/pipeline.py`, `models.py`, `report.py` and `scan/novelty.py`.
4. **PR 4:** fixes tests only.

Acceptance is in two parts. First, a deterministic tiny-model CPU comparison of `main` against the PR 4 head. Second, a GPU rerun of M1 run 2.

**Tech Stack:** Python 3.12, uv, pytest, ruff 0.17.3, torch 2.15 (cu132), transformers 5.22, huggingface_hub 2.4, datasets 5.1.

**Spec:** `docs/superpowers/specs/2026-12-08-pre-m2-cleanup-design.md` (approved by Emil 2026-12-08). Read it before starting any task.

## Global Constraints

**What must not change**
- No number dvx reports may change: no sampling, scoring, training or threshold logic. If a task seems to need one, stop and ask Emil.
- **Schema.** `SCHEMA_VERSION` goes 2 → 3 in PR 3. Code that reads records (the report, `dvx list`) keeps reading schema-2 and schema-1 rows.
- **Dependencies.** No new ones. `pyproject.toml` changes only to scope the formatter.

**Checks every PR must pass**
- From PR 1 on, every PR must pass `.venv/bin/ruff format --check .`, `.venv/bin/ruff check .` and `.venv/bin/pytest`.

**Comments**
- **Coverage.** Every `def` and `class` in `src/dvx/**/*.py` and `scripts/*.py` gets a `#` comment on the line directly above it. If it has decorators, the comment goes above them.
- **Style.**
  - Plain everyday words, 1–3 lines, wrapped at 100 characters.
  - Say what the code does and where it fits in a run.
  - Don't repeat the docstring.
  - Write `# ` with a space after the hash.
- **New and changed code.** This holds for every function added or changed in PRs 2–4. A changed function's comment is updated in the same commit.
- **Accuracy.** A comment must never misdescribe the code (an anti-goal).

**Git and PRs**
- **Branches.** Never push to or merge `main`. Push the `cleanup/*` branches and open PRs for Emil. He merges.
- **Branch names and bases:**
  - `cleanup/pr1-comments` (base `main`);
  - `cleanup/pr2-input-control` (base `cleanup/pr1-comments`);
  - `cleanup/pr3-run-record` (base `cleanup/pr2-input-control`);
  - `cleanup/pr4-tests` (base `cleanup/pr3-run-record`).
- **Commit messages** end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **PR bodies** end with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`.

**Emil's checkout (`/home/emil/projects/dvx`)**
- Read it only.
- You may run `git diff` there, and write under `.dvx/` (gitignored run output).
- Never edit, stash, check out or delete files in it.

**Working folders**
- `WT=/home/emil/projects/dvx-cleanup` is the build worktree. Run commands from it unless a step says otherwise.
- `TOOLS=/home/emil/projects/dvx/.dvx/cleanup-tools` holds the helper scripts. It is gitignored and survives reboots.

**GPU**
- Before any GPU work, run `nvidia-smi`. The card is shared with the family's Ollama. Ask Emil before stopping Ollama.

**Pinned values**
These were computed on 2026-12-08 from the cached Dolly at `DOLLY_REVISION`.
- `sample_examples` of 15,011 rows with `n=2000, seed=0` picks lines whose SHA-256 (of `",".join(str(line))`) is `e227fa2db37ba81d6794b0b23899901f553f9d29aa37ee99d5ff0b38a1e59115`.
- The `fingerprint()` of those Dolly rows is `a9c1a54bb93ed20ca23ba3b369e5bb98683942bf06def1c783b8be1ec1ae9ac1`.
- The Qwen3 0.6B, 1.7B and 4B Base tokenizers have identical vocabularies (151,669 entries).

## Review Focus

These are the inputs the spec implies but no headline test covers. Each is pinned by a test in the task named.

1. **Resuming a run started before these PRs.** Its step files have no `_provenance` and no `control_lines`. Its `request.json` has no `provenance`, and its `engine` has two keys. It must resume with no warning, give the same results, and record None for what it lacks. *Task 13, extended in Task 14.*
2. **A dirty tree whose only changes are untracked files.** `dvx_dirty` is true, and `diff_sha256` is the hash of an empty diff, as the docstring states. *Task 12.*
3. **A local model folder as the target or the reference.** The early check passes when the folder has `config.json` and fails clearly when it doesn't. *Task 15.*
4. **A chat line whose roles are null or not strings.** The new error message still formats, and the line is still rejected. *Task 7.*
5. **An offline machine with the models cached at pinned revisions.** The early existence check needs no network. *Task 15.*

## Files

| File | PR | Responsibility in this plan |
|---|---|---|
| `pyproject.toml`, `.github/workflows/ci.yml` | 1 | Formatter scope (excludes `docs/`); CI format check |
| every `.py` in `src/dvx`, `scripts` | 1 | Comments (and ruff formatting for 11 files) |
| `src/dvx/data.py` | 2 | Chat-format errors name the roles; one field check shared by user and Dolly rows; #11 |
| `src/dvx/run/pipeline.py` | 2, 3 | Control step saves its rows; per-step provenance; record fields; early model checks |
| `src/dvx/scan/novelty.py`, `src/dvx/report.py` | 3 | No-losses `n_excluded`; reference line; provenance line |
| `src/dvx/record.py`, `src/dvx/run/steps.py` | 3 | Diff hash; `step_provenance`; `_provenance` in step files; schema 3 |
| `src/dvx/models.py` | 3 | Drop `params_b`; `check_model_exists`, `check_same_tokenizer` |
| `tests/*` | 2–4 | Tests named in each task; PR 4: tests that need git skip cleanly; coverage boundary |

---

## PR 1: comments and formatting only

### Task 1: Worktree, helper scripts and the formatting commit

**Files:**
- Modify: `pyproject.toml`, `.github/workflows/ci.yml`
- Reformatted by ruff (expected exactly these 11):
  - `scripts/make_medmcqa_sample.py`;
  - `src/dvx/{evals/scorer,report,run/pipeline,scan/calibration,scan/exposure}.py`;
  - `tests/{test_calibration,test_config,test_novelty,test_record,test_report}.py`.
- Create (outside the repo): `$TOOLS/ast_same.py`, `$TOOLS/check_comments.py`

**Interfaces:**
- Produces: `python $TOOLS/ast_same.py <base-ref> [files...]`, which exits 0 when every changed `.py` file parses to the same AST as at `<base-ref>`. Also `python $TOOLS/check_comments.py <files...>`, which exits 0 when every def or class has a comment above it. Tasks 2–6 use both.

- [ ] **Step 1: Create the worktree and its environment**

```bash
git -C /home/emil/projects/dvx fetch origin
git -C /home/emil/projects/dvx rev-parse origin/main   # expect e90db00…; if not, stop and tell Emil
git -C /home/emil/projects/dvx worktree add /home/emil/projects/dvx-cleanup -b cleanup/pr1-comments origin/main
cd /home/emil/projects/dvx-cleanup && uv sync --extra dev
.venv/bin/ruff --version        # expect: ruff 0.17.3
.venv/bin/pytest -q             # expect: all pass; note the count
```

- [ ] **Step 2: Write the two helper scripts**

`$TOOLS/ast_same.py`:

```python
"""Exit 0 if every changed .py file parses to the same AST as at BASE (comments and
formatting don't change an AST; docstrings and code do)."""
import ast
import subprocess
import sys

base, *files = sys.argv[1:]
if not files:
    out = subprocess.run(["git", "diff", "--name-only", base, "--", "*.py"],
                         capture_output=True, text=True, check=True).stdout
    files = out.split()
bad = []
for f in files:
    old = subprocess.run(["git", "show", f"{base}:{f}"], capture_output=True, text=True,
                         check=True).stdout
    if ast.dump(ast.parse(old)) != ast.dump(ast.parse(open(f, encoding="utf-8").read())):
        bad.append(f)
print(f"{len(files)} changed .py files vs {base}; AST differs in: {', '.join(bad) or 'none'}")
sys.exit(1 if bad else 0)
```

`$TOOLS/check_comments.py`:

```python
"""Exit 0 if every def and class has a # comment directly above it (above decorators)."""
import ast
import pathlib
import sys

missing = []
for path in sys.argv[1:]:
    lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
    for node in ast.walk(ast.parse("\n".join(lines))):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            if first < 2 or not lines[first - 2].lstrip().startswith("#"):
                missing.append(f"{path}:{node.lineno} {node.name}")
print("\n".join(missing) or f"every def and class has a comment ({len(sys.argv) - 1} files)")
sys.exit(1 if missing else 0)
```

- [ ] **Step 3: Keep the formatter out of `docs/`**

Append to `pyproject.toml`:

```toml
[tool.ruff.format]
exclude = ["docs/**"]
```

- [ ] **Step 4: Format and check**

```bash
.venv/bin/ruff format .            # expect: 11 files reformatted (the list above)
.venv/bin/ruff format --check .    # expect: 0 would be reformatted
python $TOOLS/ast_same.py origin/main   # expect: "11 changed .py files …; AST differs in: none"
```

- [ ] **Step 5: Add the CI format check**

In `.github/workflows/ci.yml`, add `- run: .venv/bin/ruff format --check .` directly after the `ruff check .` line.

- [ ] **Step 6: Lint and test**

Run: `.venv/bin/ruff check . && .venv/bin/pytest -q`
Expected: all checks passed; the same pass count as Step 1.

- [ ] **Step 7: Commit**

```bash
git add -A && git commit -m "Format with ruff and check formatting in CI

ruff format --check failed on main (11 .py files plus the M1 plan's Markdown);
docs/ is now outside the formatter. Every reformatted file has an identical AST.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task 2: Comments in Emil's files and the small core modules

**Files:**
- Modify:
  - Emil's commented files: `src/dvx/data.py`, `models.py`, `prompting.py`, `scan/duplicates.py`;
  - `src/dvx/config.py`, `errors.py`, `run/steps.py`, `record.py`.

  That's 50 definitions.

**Interfaces:**
- Consumes: Task 1's helper scripts.

- [ ] **Step 1: Bring over Emil's comments**

```bash
git -C /home/emil/projects/dvx diff -- src/dvx/data.py src/dvx/models.py src/dvx/prompting.py \
  src/dvx/scan/duplicates.py > $TOOLS/emil-comments.patch
git apply $TOOLS/emil-comments.patch
python $TOOLS/ast_same.py HEAD     # expect: AST differs in: none (his diff is comments only)
```

If the patch doesn't apply, or the AST differs, Emil's working copy has changed since 2026-12-08. Stop and show him what's there.

- [ ] **Step 2: Fix the three wrong comments and tidy all of his**

Keep his wording. For every one of his comments:
- add the space after `#`;
- wrap it at 100 characters.

Make these three fixes:

| Where | His comment | Replace with (plain wording, same voice) |
|---|---|---|
| `_parse_messages` | it parses the dataset and fine-tunes | it turns one chat-format line (`messages`) into the system text, prompt and response, and rejects any other shape |
| `_adds_bos` | it adds BOS | it only answers whether the tokenizer adds a BOS token by itself; `encode_prompt_text` uses the answer |
| `_qwen3_base` | "Tghe" | "The" |

His other comments were checked against the code on 2026-12-08 and match it. If you find one that doesn't, fix it minimally and list it in the PR description.

- [ ] **Step 3: Comment every remaining definition in these 8 files**

Follow the Global Constraints style.

- [ ] **Step 4: Verify**

```bash
.venv/bin/ruff format src scripts     # restores the two blank lines above each comment
python $TOOLS/check_comments.py src/dvx/{data,models,prompting,config,errors,record}.py \
  src/dvx/scan/duplicates.py src/dvx/run/steps.py         # expect: every def and class has a comment
python $TOOLS/ast_same.py HEAD        # expect: AST differs in: none
.venv/bin/ruff format --check . && .venv/bin/ruff check . && .venv/bin/pytest -q
```

- [ ] **Step 5: Commit** with `git commit -am "Comment data, models, prompting, duplicates, config, errors, steps, record"` and the trailer.

### Task 3: Comments in the pipeline and the CLI

**Files:**
- Modify: `src/dvx/run/pipeline.py` and `src/dvx/cli.py` (58 definitions, including nested ones such as `group` and `delta` inside `_impact`).

- [ ] **Step 1: Comment every definition in both files**

Say where each step sits in a run, for example "runs once per run, after the dataset step". For `SEED`, the existing inline comment already lists its uses; leave it.

- [ ] **Step 2: Verify**

Run the same checks as Task 2 Step 4, with these two files passed to `check_comments.py`.

- [ ] **Step 3: Commit** with message "Comment the pipeline and CLI" and the trailer.

### Task 4: Comments in the report, evals and contamination

**Files:**
- Modify: `src/dvx/report.py`, `evals/registry.py`, `evals/scorer.py`, `evals/stats.py` and `contamination.py` (59 definitions).

- [ ] **Step 1: Comment every definition**
- [ ] **Step 2: Verify** with the same checks as Task 2 Step 4, on these files.
- [ ] **Step 3: Commit** with message "Comment the report, evals and contamination" and the trailer.

### Task 5: Comments in the scan modules, training and the script

**Files:**
- Modify: `src/dvx/scan/calibration.py`, `scan/exposure.py`, `scan/losses.py`, `scan/novelty.py`, `src/dvx/train.py` and `scripts/make_medmcqa_sample.py` (37 definitions).

- [ ] **Step 1: Comment every definition**

The comments above `NoveltyResult` and `classify` must say this: an `"inconclusive"` result still carries its bucket counts and fractions, so anything reading them must check `status` first. (Spec, PR 3 item 6.)

- [ ] **Step 2: Verify the whole PR**

```bash
python $TOOLS/check_comments.py $(git ls-files 'src/dvx/*.py' 'src/dvx/**/*.py' 'scripts/*.py')
python $TOOLS/ast_same.py origin/main     # every .py file in the PR: AST differs in: none
.venv/bin/ruff format --check . && .venv/bin/ruff check . && .venv/bin/pytest -q
```

Expected: about 204 definitions, all commented. Save both outputs for the PR description.

- [ ] **Step 3: Commit** with message "Comment the scan modules, training and the sample script" and the trailer.

### Task 6: Open PR 1

**Files:**
- Create: `docs/superpowers/specs/2026-12-08-pre-m2-cleanup-design.md` and `docs/superpowers/plans/2026-12-08-pre-m2-cleanup.md`, copied from Emil's checkout, where they sit untracked.

- [ ] **Step 1: Add the design and the plan**

```bash
mkdir -p docs/superpowers/specs docs/superpowers/plans
cp /home/emil/projects/dvx/docs/superpowers/specs/2026-12-08-pre-m2-cleanup-design.md docs/superpowers/specs/
cp /home/emil/projects/dvx/docs/superpowers/plans/2026-12-08-pre-m2-cleanup.md docs/superpowers/plans/
git add docs && git commit -m "Add the pre-M2 cleanup design and plan" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

- [ ] **Step 2: Push and open the PR**

```bash
gh auth status    # if not logged in, stop: ask Emil to run `! gh auth login`
git push -u origin cleanup/pr1-comments
gh pr create --base main --head cleanup/pr1-comments \
  --title "Comments above every function and class; ruff formatting" --body-file $TOOLS/pr1-body.md
```

Write `pr1-body.md` with these parts:
- **What changed:** formatting, comments, and Emil's comments carried over with the three fixes.
- **Proof:** the `ast_same.py origin/main` command and its output, and the `check_comments.py` output.
- **Stacking:** "first of four stacked PRs; merge in order".
- **The trailer.**

### PR 1 done when

The PR is open, CI is green, and the AST proof says `none`.

---

## PR 2: input and control

Branch: `git switch -c cleanup/pr2-input-control` (from the head of `cleanup/pr1-comments`).

### Task 7: Chat-format errors name the roles they found (#6)

**Files:**
- Modify: `src/dvx/data.py` (`_parse_messages`; new `_roles`; new constants)
- Test: `tests/test_data.py`

**Interfaces:**
- Produces:
  - `_SHAPE = "expected an optional system message, then one user message and one assistant message"`;
  - `_TWO_SYSTEMS = "more than one system message"`;
  - `_roles(roles: list) -> str`, which gives `"[assistant, user]"` using `str()` on each role.

- [ ] **Step 1: Write the failing tests**

Add `import itertools` to `tests/test_data.py`, then:

```python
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
            "multi-turn conversations are not supported in v1; "
            "got roles [user, assistant, user, assistant]",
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
```

Also add `('{"messages": "hi"}', "missing")` to the `test_errors_name_line` parameters. The "not a list" message stays the same.

- [ ] **Step 2: Run it and see it fail**

Run: `.venv/bin/pytest tests/test_data.py -q`
Expected: `test_chat_errors_name_the_roles_found` FAILS on every case. The acceptance test PASSES both before and after the change.

- [ ] **Step 3: Implement the new messages in `_parse_messages`**

Take `roles` from the whole message list, then check in this order:
1. Not a list of `{role, content}`: keep `_MISSING`.
2. More than one `"system"` role anywhere: `_TWO_SYSTEMS`.
3. After one leading system message, the roles are `[user, assistant]`: accept.
4. More than one `user` or more than one `assistant`: `_MULTI_TURN`.
5. Anything else: `_SHAPE`.

Cases 2, 4 and 5 append `f"; got roles {_roles(roles)}"`. Each message is prefixed with `f"line {n}: "`. Update the comment above `_parse_messages`.

- [ ] **Step 4: Run the tests again**

Run: `.venv/bin/pytest tests/test_data.py -q`. Expected: PASS.

- [ ] **Step 5: Commit** with message "Name the roles found in chat-format errors (#6)" and the trailer.

### Task 8: Dolly rows are checked like user rows (#10); remove the redundant conditional (#11)

**Files:**
- Modify: `src/dvx/data.py` (new `_check_fields`; `_parse_line`; `load_control_examples`)
- Test: `tests/test_data.py`

**Interfaces:**
- Produces: `_check_fields(system: object, prompt: object, response: object, where: str) -> None`. It raises `DatasetFormatError` with messages that start `f"{where}: "`, in today's wording:
  - "prompt and response must be strings";
  - "system must be a string";
  - the lone-surrogate message;
  - "empty response".

  `_parse_line` passes `where=f"line {n}"`, so user-facing messages stay exactly the same. `load_control_examples` passes `where=f"{DOLLY_ID} row {i}"`, with `i` 1-based.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize(
    "row, msg",
    [
        ({"instruction": "i", "context": "", "response": "  "}, "empty response"),
        ({"instruction": "i", "context": "", "response": None}, "must be strings"),
        ({"instruction": "i\ud800", "context": "", "response": "r"}, "lone surrogate"),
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
```

- [ ] **Step 2: Run them and see them fail**

Run: `.venv/bin/pytest tests/test_data.py -q -k control_rows`
Expected: FAIL. No error is raised for the empty response, and the other two cases fail differently.

- [ ] **Step 3: Implement**

1. Move `_parse_line`'s checks into `_check_fields`.
2. In `load_control_examples`, call it after `context` has been joined onto the prompt.
3. Replace the last line of `load_control_examples` with `return sample_examples(examples, n, seed)` (#11).

Comment `_check_fields` and update the comments on the two callers.

- [ ] **Step 4: Run the tests again**

Run: `.venv/bin/pytest tests/test_data.py -q && .venv/bin/pytest -q -m slow tests/test_data.py`
Expected: PASS. The slow test loads the cached pinned Dolly.

- [ ] **Step 5: Commit** with message "Check Dolly rows like user rows (#10); drop a redundant conditional (#11)" and the trailer.

### Task 9: The control step saves the rows it trained on; pin seed 0's pick

**Files:**
- Modify: `src/dvx/run/pipeline.py` (new `_control_step`; `_execute`)
- Test: `tests/test_data.py`, `tests/test_pipeline.py`

**Interfaces:**
- Produces: `_control_step(run: _Run, n: int) -> dict`. It returns `_finetune_step`'s output plus two keys:
  - `"control_lines"`: a list of 1-based `Example.line` values;
  - `"control_fingerprint"`: `fingerprint(control)`.

  `_execute` calls it as `run.step(f"control_s{run.seed}", lambda: _control_step(run, len(train)))`. `control_lines` and `control_fingerprint` are what Task 14 reads.

- [ ] **Step 1: Write the failing tests**

In `tests/test_data.py` (add `import hashlib`):

```python
SEED0_LINES_SHA256 = "e227fa2db37ba81d6794b0b23899901f553f9d29aa37ee99d5ff0b38a1e59115"
SEED0_FINGERPRINT = "a9c1a54bb93ed20ca23ba3b369e5bb98683942bf06def1c783b8be1ec1ae9ac1"


def _lines_sha256(examples):
    return hashlib.sha256(",".join(str(e.line) for e in examples).encode()).hexdigest()


def test_seed_0_control_pick_is_pinned():
    # random.sample's choice depends only on the population size and the seed, so this
    # is the same pick as on the real Dolly (15,011 rows), with no download.
    rows = [Example(f"p{i}", f"r{i}", None, i) for i in range(1, 15_012)]
    assert _lines_sha256(sample_examples(rows, 2000, 0)) == SEED0_LINES_SHA256


@pytest.mark.slow
def test_pinned_dolly_control_sample():
    control = load_control_examples(2000, 0)
    assert _lines_sha256(control) == SEED0_LINES_SHA256
    assert fingerprint(control) == SEED0_FINGERPRINT
```

In `tests/test_pipeline.py` (import `fingerprint` from `dvx.data`):

```python
def test_control_step_saves_the_rows_it_trained_on(tmp_path):
    req = make_request(tmp_path)
    rec = start_run(req, **overrides())
    step = json.loads((run_dir(req, rec) / "steps" / "control_s0.json").read_text())
    expected = fake_control(8, 0)
    assert step["control_lines"] == [e.line for e in expected] == list(range(1, 9))
    assert step["control_fingerprint"] == fingerprint(expected)
```

- [ ] **Step 2: Run them**

Run: `.venv/bin/pytest -q tests/test_data.py::test_seed_0_control_pick_is_pinned tests/test_pipeline.py::test_control_step_saves_the_rows_it_trained_on`
Expected: the data test PASSES, which pins today's behaviour. The pipeline test FAILS with `KeyError: 'control_lines'`.

- [ ] **Step 3: Implement `_control_step` and call it from `_execute`**

It must pass the same `Example` list, in the same order, to `_finetune_step` as today.

- [ ] **Step 4: Run the tests again**

Run: `.venv/bin/pytest -q && .venv/bin/pytest -q -m slow tests/test_data.py`. Expected: PASS.

- [ ] **Step 5: Commit** with message "Save which Dolly rows the control trained on; pin seed 0's pick" and the trailer.

### Task 10: Open PR 2

- [ ] **Step 1: Run every check**

```bash
.venv/bin/ruff format --check . && .venv/bin/ruff check . && .venv/bin/pytest -q
python $TOOLS/check_comments.py $(git ls-files 'src/dvx/*.py' 'src/dvx/**/*.py' 'scripts/*.py')
```

- [ ] **Step 2: Push and open the PR**

```bash
git push -u origin cleanup/pr2-input-control
gh pr create --base cleanup/pr1-comments --head cleanup/pr2-input-control \
  --title "Clearer chat errors, checked Dolly rows, and saved control rows" --body-file $TOOLS/pr2-body.md
```

The body covers:
- one paragraph per item (#6, #10, #11, the saved rows);
- the statement that the same lines are accepted and rejected (the acceptance test);
- the statement that the same control rows are drawn (the pinned hash);
- the trailer.

---

## PR 3: run record (schema 3)

Branch: `git switch -c cleanup/pr3-run-record` (from the head of `cleanup/pr2-input-control`).

### Task 11: Novelty's no-losses edge case; the report's reference line

**Files:**
- Modify: `src/dvx/scan/novelty.py` (`classify`'s no-losses return); `src/dvx/report.py` (`_novelty_lines`)
- Test: `tests/test_novelty.py`, `tests/test_report.py`

- [ ] **Step 1: Write the failing tests**

In `tests/test_novelty.py`, extend `test_no_finite_losses_is_inconclusive`'s second case:

```python
    r = _classify([1.0], [0.5], mismatched=[], true_pairs=[])
    assert r.status == "inconclusive" and r.reason == "no finite losses to compare"
    assert r.n_excluded == 0 and r.n_pairs_excluded == 0  # the example's own losses are finite
```

In `tests/test_report.py`:

```python
def test_reference_line_shows_without_a_noise_threshold():
    rec = sample_record(
        results={
            "novelty": {
                "status": "inconclusive",
                "reason": "no finite losses to compare",
                "noise_threshold": None,
                "reliability": None,
                "loss_quartiles": None,
            }
        }
    )
    r = render_report(rec)
    assert "Reference model: Qwen/Qwen3-1.7B-Base (revision refrev456)." in r
    assert "Thresholds:" not in r
```

- [ ] **Step 2: Run them and see them fail**

Run: `.venv/bin/pytest -q tests/test_novelty.py tests/test_report.py`
Expected: FAIL. `n_excluded` is 1, and the reference line is missing.

- [ ] **Step 3: Implement**

- **Novelty.** The no-losses return uses `n_excluded=excluded[0]`. Its labels stay `[EXCLUDED] * len(t)`.
- **Report.** Show `f"Reference model: {id} (revision {rev})."` whenever there's a reference. Append the existing `" Thresholds: …"` text only when `noise_threshold` is not None. The full line must stay byte-identical when there is a threshold; the existing `NOVELTY_DETAIL` test pins this.

Update both comments.

- [ ] **Step 4: Run the tests again**

Run: `.venv/bin/pytest -q`. Expected: PASS.

- [ ] **Step 5: Commit** with message "Novelty: count only examples with missing losses as excluded; show the reference without a threshold" and the trailer.

### Task 12: Diff hash, step provenance, and the engine comparison on resume

**Files:**
- Modify: `src/dvx/record.py` (`engine_source`, `env_info`; new `_git_bytes`, `PROVENANCE_KEYS`, `step_provenance`); `src/dvx/run/pipeline.py` (`_warn_if_engine_changed`)
- Test: `tests/test_record.py`, `tests/test_pipeline.py`

**Interfaces:**
- Produces:
  - `engine_source() -> dict`, with keys `{"commit", "dirty", "diff_sha256"}`. `diff_sha256` is the SHA-256 hex of the raw bytes of `git diff HEAD --binary` when dirty. It is None when the tree is clean or has no checkout. Docstring: untracked files are not covered.
  - `PROVENANCE_KEYS = ("device", "device_name", "dvx_commit", "dvx_dirty", "dvx_diff_sha256", "torch", "transformers", "peft")`.
  - `step_provenance(device: str) -> dict`: exactly those keys, in that order.
  - `env_info(device) -> dict`: `{**step_provenance(device), …}` plus `python`, `platform`, `datasets`, `dvx`, `machine`, `processor` and `ram_bytes`. Its key set is today's plus `dvx_diff_sha256`.

  Tasks 13 and 14 use `PROVENANCE_KEYS` and `step_provenance`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_record.py` (add `import hashlib, shutil, subprocess`; import `PROVENANCE_KEYS`, `step_provenance`):
1. In `test_env_info`, add `"dvx_diff_sha256"` to the expected key set.
2. Make `test_engine_source_without_git` and `test_engine_source_ignores_an_enclosing_repository` expect `{"commit": None, "dirty": None, "diff_sha256": None}`.
3. Add:

```python
def test_step_provenance_is_the_hardware_code_and_library_part_of_env():
    prov = step_provenance("cpu")
    assert tuple(prov) == PROVENANCE_KEYS and prov["device"] == "cpu"
    env = env_info("cpu")
    assert prov == {k: env[k] for k in PROVENANCE_KEYS}


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_diff_sha256_hashes_the_uncommitted_diff(monkeypatch, tmp_path):
    pkg = tmp_path / "src" / "dvx"
    pkg.mkdir(parents=True)
    (pkg / "a.py").write_text("x = 1\n")
    git = ["git", "-C", str(tmp_path), "-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "init"]):
        subprocess.run([*git, *args], check=True)
    monkeypatch.setattr(record, "_PACKAGE_DIR", pkg.resolve())
    assert engine_source()["diff_sha256"] is None  # clean
    (tmp_path / "notes.txt").write_text("untracked\n")
    src = engine_source()
    assert src["dirty"] is True and src["diff_sha256"] == hashlib.sha256(b"").hexdigest()
    (pkg / "a.py").write_text("x = 2\n")
    diff = subprocess.run([*git, "diff", "HEAD", "--binary"], capture_output=True, check=True).stdout
    assert engine_source()["diff_sha256"] == hashlib.sha256(diff).hexdigest()
```

In `tests/test_pipeline.py`:
1. In `test_reproducibility_fields`, expect `request["engine"] == {"commit": env["dvx_commit"], "dirty": env["dvx_dirty"], "diff_sha256": env["dvx_diff_sha256"]}`.
2. Add:

```python
def test_resume_is_quiet_for_a_request_saved_before_diff_hashes(tmp_path, capsys):
    req = make_request(tmp_path)
    rec = run_scan(req, **overrides())
    out = run_dir(req, rec)
    (out / "record.json").unlink()
    saved = json.loads((out / "request.json").read_text())
    del saved["engine"]["diff_sha256"]
    (out / "request.json").write_text(json.dumps(saved))
    capsys.readouterr()
    resume_run(rec.run_id, req.home, **overrides())
    assert "warning" not in capsys.readouterr().err
```

- [ ] **Step 2: Run them and see them fail**

Run: `.venv/bin/pytest -q tests/test_record.py tests/test_pipeline.py -k "env_info or engine_source or provenance or diff or reproducibility or quiet"`
Expected: FAIL, with ImportError and KeyError.

- [ ] **Step 3: Implement**

1. `_git_bytes(*args) -> bytes` runs `git -C _PACKAGE_DIR …` like `_git`, but returns stdout as raw bytes.
2. Add `engine_source`, `PROVENANCE_KEYS`, `step_provenance` and `env_info` as described under Interfaces.
3. `_warn_if_engine_changed` compares `(started.get("commit"), started.get("dirty"))` with `(now["commit"], now["dirty"])`. Its message is unchanged.

Comment every new or changed function.

- [ ] **Step 4: Run the tests again**

Run: `.venv/bin/pytest -q`. Expected: PASS.

- [ ] **Step 5: Commit** with message "Hash a dirty tree's diff; add step_provenance" and the trailer.

### Task 13: Each step records where it ran

**Files:**
- Modify:
  - `src/dvx/run/steps.py` (`cached_step`);
  - `src/dvx/run/pipeline.py` (`_Run`, `_prepare`, `_Run.step`, `_public`, `_compute`, `_new_run`, `resume_run`; new `_SETUP_KEYS` and `_warn_if_setup_changed`);
  - `src/dvx/report.py` (new `_provenance_line`, in `_warnings`).
- Test: `tests/test_steps.py`, `tests/test_pipeline.py`, `tests/test_report.py`

**Interfaces:**
- Consumes: `step_provenance` and `PROVENANCE_KEYS` from Task 12.
- Produces:
  - `cached_step(run_dir: Path, name: str, fn: Callable[[], dict], provenance: dict | None = None) -> dict`. When `provenance` is given, the saved output gains `"_provenance": provenance`.
  - A new `_Run.provenance: dict` field, set in `_prepare` to `step_provenance(device)` using the resolved device.
  - Each `compute.steps[name]` is `{"wall_seconds": …, **{k: saved_provenance.get(k) for k in PROVENANCE_KEYS}}`. Every provenance value is None when the step file has no `_provenance`.
  - `request.json` gains `"provenance"`.
  - `_SETUP_KEYS = ("device", "device_name", "torch", "transformers", "peft")`.
  - The resume warning text is exactly `f"dvx: warning: run {run_id} was started with {before}, now {after}; its cached steps ran on the earlier setup."`. Here `before` is `", ".join(f"{k} {started[k]}" for k in changed)` and `after` is the same list with the current values. There is no warning when `request.json` has no `provenance`.
  - The report line is exactly `"Steps of this run ran on different code, hardware or library versions; see compute.steps in record.json."`. It appears when the `compute.steps` entries, ignoring `wall_seconds`, are not all equal.

- [ ] **Step 1: Write the failing tests**

`tests/test_steps.py`:

```python
def test_cached_step_saves_the_provenance_it_is_given(tmp_path):
    out = cached_step(tmp_path, "a", lambda: {"x": 1}, provenance={"device": "cpu"})
    saved = json.loads((tmp_path / "steps" / "a.json").read_text())
    assert saved["_provenance"] == out["_provenance"] == {"device": "cpu"}
    assert "_provenance" not in cached_step(tmp_path, "b", lambda: {"x": 1})
```

`tests/test_pipeline.py` (import `PROVENANCE_KEYS` and `step_provenance` from `dvx.record`):

```python
def test_each_step_records_where_it_ran(tmp_path):
    req = make_request(tmp_path)
    rec = start_run(req, **overrides())
    out = run_dir(req, rec)
    expected = step_provenance("cpu")
    for path in (out / "steps").glob("*.json"):
        assert json.loads(path.read_text())["_provenance"] == expected, path.name
    for name, step in rec.compute["steps"].items():
        assert step == {"wall_seconds": step["wall_seconds"], **expected}, name
    assert json.loads((out / "request.json").read_text())["provenance"] == expected
    for section in ("duplicates", "contamination"):  # step keys starting "_" stay out of results
        assert not any(k.startswith("_") for k in rec.results[section]), section
    assert "different code, hardware or library versions" not in (out / "report.md").read_text()


def test_resume_of_a_run_started_before_schema_3(tmp_path, capsys):
    req = make_request(tmp_path)
    rec = start_run(req, **overrides())
    out = run_dir(req, rec)
    for path in (out / "steps").glob("*.json"):
        step = json.loads(path.read_text())
        for key in ("_provenance", "control_lines", "control_fingerprint"):
            step.pop(key, None)
        path.write_text(json.dumps(step))
    request = json.loads((out / "request.json").read_text())
    request.pop("provenance")
    request["engine"].pop("diff_sha256")
    (out / "request.json").write_text(json.dumps(request))
    (out / "record.json").unlink()
    (req.home / "corpus.jsonl").write_text("")
    capsys.readouterr()
    resumed = resume_run(rec.run_id, req.home, **overrides())
    assert "warning" not in capsys.readouterr().err
    assert resumed.results == rec.results
    assert all(s["device"] is None for s in resumed.compute["steps"].values())


def test_resume_warns_when_the_hardware_or_libraries_changed(tmp_path, monkeypatch, capsys):
    req = make_request(tmp_path)
    rec = run_scan(req, **overrides())
    (run_dir(req, rec) / "record.json").unlink()
    real = pipeline.step_provenance
    torch_then = real("cpu")["torch"]
    monkeypatch.setattr(pipeline, "step_provenance", lambda device: {**real(device), "torch": "0.0.0"})
    capsys.readouterr()
    resume_run(rec.run_id, req.home, **overrides())
    err = capsys.readouterr().err
    assert f"dvx: warning: run {rec.run_id} was started with torch {torch_then}, now torch 0.0.0" in err
```

`tests/test_report.py`:

```python
MIXED = "Steps of this run ran on different code, hardware or library versions; see compute.steps in record.json."


def test_report_flags_steps_that_ran_on_different_setups():
    assert MIXED not in render_report(sample_record())  # schema 2: steps hold only wall_seconds
    same = {"a": {"wall_seconds": 1.0, "device": "cuda"}, "b": {"wall_seconds": 2.0, "device": "cuda"}}
    assert MIXED not in render_report(sample_record(compute={"steps": same}))
    mixed = {"a": {"wall_seconds": 1.0, "device": "cuda"}, "b": {"wall_seconds": 2.0, "device": "mps"}}
    assert MIXED in render_report(sample_record(compute={"steps": mixed}))
```

- [ ] **Step 2: Run them and see them fail**

Run: `.venv/bin/pytest -q tests/test_steps.py tests/test_pipeline.py tests/test_report.py`
Expected: the new tests FAIL.

- [ ] **Step 3: Implement as described under Interfaces**

`_public` drops every key that starts with `_`, not only `_wall_seconds`. `resume_run` calls `_warn_if_setup_changed(run_id, saved.get("provenance"), run.provenance)` after `_prepare`.

Comment and update the comments of everything touched.

- [ ] **Step 4: Run the tests again**

Run: `.venv/bin/pytest -q`. Expected: PASS.

- [ ] **Step 5: Commit** with message "Record each step's code, hardware and library versions" and the trailer.

### Task 14: The record names the control set and pretraining tokens; drop `params_b`; schema 3

**Files:**
- Modify:
  - `src/dvx/models.py` (`ModelInfo`, `_qwen3_base`, `REGISTRY`, `model_info`);
  - `src/dvx/run/pipeline.py` (new `_control_record`, and `_finish`);
  - `src/dvx/record.py` (`SCHEMA_VERSION = 3`, and the `RunRecord` docstring).
- Test: `tests/test_models.py`, `tests/test_record.py`, `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `control_lines` and `control_fingerprint` from Task 9.
- Produces:
  - **`ModelInfo`** has the fields `(model_id, revision, family, reference_id, unseen_after, pretrain_tokens)`.
  - **`_qwen3_base`** has the signature `(size: str, revision: str, reference: str | None)`.
  - **`_control_record(run: _Run) -> dict | None`** returns None when `run.outputs` has no `f"control_s{run.seed}"`. Otherwise it returns `{"id": DOLLY_ID, "revision": DOLLY_REVISION, "seed": SEED, "n": out["train"]["n_examples"], "fingerprint": out.get("control_fingerprint")}`.
  - **The record:** `dataset["control"] = _control_record(run)` and `model["pretrain_tokens"] = model_info(req.model_id).pretrain_tokens`.
  - **The `RunRecord` docstring** says:
    - schema 3 adds `dataset.control`, `model.pretrain_tokens`, per-step provenance in `compute.steps` and `env.dvx_diff_sha256`;
    - consumers must check `results.novelty.status` before using its fractions.

- [ ] **Step 1: Write the failing tests**

- `tests/test_models.py`: in `test_registry_qwen3_base`, expect `(i.family, i.pretrain_tokens) == ("qwen3", 36e12)` and `not hasattr(i, "params_b")`.
- `tests/test_record.py`: rename the schema test to `test_schema_3_and_older_records_still_load`, asserting `SCHEMA_VERSION == 3`.
- `tests/test_pipeline.py`: import `DOLLY_ID` and `DOLLY_REVISION` from `dvx.data`, and `ModelInfo` from `dvx.models`.

```python
def test_record_names_the_control_set(tmp_path):
    rec = start_run(make_request(tmp_path), **overrides())
    assert rec.schema_version == 3
    assert rec.dataset["control"] == {
        "id": DOLLY_ID,
        "revision": DOLLY_REVISION,
        "seed": 0,
        "n": 8,
        "fingerprint": fingerprint(fake_control(8, 0)),
    }
    assert rec.model["pretrain_tokens"] is None  # the tiny model isn't in the registry


def test_no_control_set_without_a_control_arm(tmp_path):
    assert run_scan(make_request(tmp_path), **overrides()).dataset["control"] is None


def test_record_takes_pretraining_tokens_from_the_registry(tmp_path, monkeypatch):
    info = ModelInfo(TINY, TINY_REV, "test", TINY, date(2024, 1, 1), 1e12)
    monkeypatch.setattr(pipeline, "model_info", lambda model_id: info)
    assert run_scan(make_request(tmp_path), **overrides()).model["pretrain_tokens"] == 1e12
```

Also add `assert rec.dataset["control"] is None` to `test_baseline_stop`. Extend `test_resume_of_a_run_started_before_schema_3` (Task 13) with `assert resumed.dataset["control"]["fingerprint"] is None and resumed.dataset["control"]["n"] == 8`.

- [ ] **Step 2: Run them and see them fail**

Run: `.venv/bin/pytest -q`
Expected: the new and changed tests FAIL.

- [ ] **Step 3: Implement as described under Interfaces**

Update Emil's comment above `ModelInfo`, which lists "params", and the comment above `_qwen3_base`.

- [ ] **Step 4: Run the tests again**

Run: `.venv/bin/pytest -q`. Expected: PASS.

- [ ] **Step 5: Commit** with message "Record the control set and pretraining tokens; drop params_b; schema 3 (#8)" and the trailer.

### Task 15: Check the models before the first step

**Files:**
- Modify:
  - `src/dvx/models.py` (new `check_model_exists` and `check_same_tokenizer`; import `hf_hub_download` and the `huggingface_hub.errors` classes);
  - `src/dvx/run/pipeline.py` (new `ModelChecker` and `check_models`; `start_run`, `run_scan` and `_new_run`).
- Test: `tests/test_models.py`, `tests/test_pipeline.py`

**Interfaces:**
- Produces:
  - **`check_model_exists(model_id: str, revision: str | None) -> None`.**
    - **A local folder** (`Path(model_id).is_dir()`) must contain `config.json`. Otherwise it raises `DvxUserError(f"model folder {model_id} has no config.json")`.
    - **Any other id** calls `hf_hub_download(model_id, "config.json", revision=revision)`.
    - **`RepositoryNotFoundError`, `RevisionNotFoundError`, `RemoteEntryNotFoundError` or `HFValidationError`** raises `DvxUserError(f"model {model_id} (revision {revision or 'main'}) was not found on the Hugging Face Hub; check the name, the revision and that you have access")`.
    - **`LocalEntryNotFoundError`** raises `DvxUserError(f"cannot check model {model_id}: the Hugging Face Hub is unreachable and its config.json is not cached")`.
  - **`check_same_tokenizer(target_id, target_revision, reference_id, reference_revision) -> None`** compares `AutoTokenizer.from_pretrained(id, revision=rev).get_vocab()` for the two models. If they differ, it raises `DvxUserError(f"reference model {reference_id} uses a different tokenizer from {target_id}. Novelty compares per-token losses, so the two must share a tokenizer: use a reference from the target's model family.")`.
  - **`ModelChecker = Callable[[RunRequest], None]`.**
  - **`check_models(req: RunRequest) -> None`** checks that the target exists. If there's a reference whose `(id, _reference_revision(req))` differs from the target's `(id, revision)`, it also checks that the reference exists and that the two tokenizers match.
  - **`start_run` and `run_scan`** gain `model_checker: ModelChecker = check_models`. `_new_run(req, *, scan_only, now, model_checker, **resolve)` does this, in order:
    1. `load_examples`;
    2. `req = _resolve_request(req)`;
    3. `model_checker(req)`;
    4. `_prepare(…)`.

    So no run folder, benchmark download, calibration fetch or model load happens before the checks.
  - **`resume_run`** does not take or call it.

- [ ] **Step 1: Write the failing tests**

`tests/test_models.py`:
- Add `import huggingface_hub`, `from types import SimpleNamespace`, `from conftest import TINY, TINY_REV`, `from dvx import models` and `from dvx.errors import DvxUserError`.
- Import the two checks.

```python
def test_check_model_exists_finds_a_cached_pinned_model_offline(monkeypatch):
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    check_model_exists(TINY, TINY_REV)


def test_check_model_exists_rejects_an_invalid_name():
    with pytest.raises(DvxUserError, match="was not found on the Hugging Face Hub"):
        check_model_exists("not a model name!!", None)


def test_check_model_exists_accepts_a_local_folder_with_a_config(tmp_path):
    with pytest.raises(DvxUserError, match="has no config.json"):
        check_model_exists(str(tmp_path), None)
    (tmp_path / "config.json").write_text("{}")
    check_model_exists(str(tmp_path), None)


def test_check_same_tokenizer_compares_vocabularies(monkeypatch):
    vocabs = {"a": {"x": 0, "y": 1}, "b": {"x": 0, "y": 1}, "c": {"x": 1, "y": 0}}

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id, revision=None):
            return SimpleNamespace(get_vocab=lambda: vocabs[model_id])

    monkeypatch.setattr(models, "AutoTokenizer", FakeAutoTokenizer)
    check_same_tokenizer("a", None, "b", None)
    with pytest.raises(DvxUserError, match="uses a different tokenizer from a"):
        check_same_tokenizer("a", None, "c", None)


@pytest.mark.slow
def test_check_model_exists_rejects_a_missing_hub_repo():
    with pytest.raises(DvxUserError, match="was not found"):
        check_model_exists("hf-internal-testing/dvx-no-such-model", None)
```

`tests/test_pipeline.py`:

```python
def test_model_checks_run_before_anything_loads(tmp_path, monkeypatch):
    for name in ("load_suite_items", "load_model"):
        monkeypatch.setattr(pipeline, name, fail)

    def reject(req):
        raise DvxUserError("no such model")

    for entry in (start_run, run_scan):
        with pytest.raises(DvxUserError, match="no such model"):
            entry(make_request(tmp_path), calibration_fetcher=fail, control_loader=fail,
                  model_checker=reject)
    assert not (tmp_path / "home").exists()


def test_model_checks_get_the_resolved_request(tmp_path):
    checked = []
    req = make_request(tmp_path)
    run_scan(req, **overrides(model_checker=checked.append))
    assert checked == [pipeline._resolve_request(req)]


def test_check_models_compares_tokenizers_only_for_another_reference(tmp_path, monkeypatch):
    exists, compared = [], []
    monkeypatch.setattr(pipeline, "check_model_exists", lambda m, r: exists.append((m, r)))
    monkeypatch.setattr(pipeline, "check_same_tokenizer", lambda *a: compared.append(a))
    pipeline.check_models(make_request(tmp_path))  # the reference is the target itself
    assert exists == [(TINY, TINY_REV)] and compared == []
    pipeline.check_models(make_request(tmp_path, reference_id="other/model"))
    assert exists[-1] == ("other/model", None)
    assert compared == [(TINY, TINY_REV, "other/model", None)]


def test_resume_skips_the_model_checks(tmp_path, monkeypatch):
    req = make_request(tmp_path)
    rec = run_scan(req, **overrides())
    (run_dir(req, rec) / "record.json").unlink()
    monkeypatch.setattr(pipeline, "check_model_exists", fail)
    monkeypatch.setattr(pipeline, "check_same_tokenizer", fail)
    assert resume_run(rec.run_id, req.home, **overrides()).status == "scan_only"
```

Existing pipeline tests keep calling the real `check_models`. It reaches only what their model loads already reach: the tiny model at a pinned revision, served from the cache.

- [ ] **Step 2: Run them and see them fail**

Run: `.venv/bin/pytest -q tests/test_models.py tests/test_pipeline.py`
Expected: the new tests FAIL with ImportError or TypeError.

- [ ] **Step 3: Implement as described under Interfaces**

The real-model check in Task 21 relies on the Qwen3 Base tokenizers having identical vocabularies, which was confirmed on 2026-12-08.

- [ ] **Step 4: Run the tests again**

Run: `.venv/bin/pytest -q && .venv/bin/pytest -q -m slow tests/test_models.py`. Expected: PASS. The slow test makes one Hub call.

- [ ] **Step 5: Commit** with message "Check that the models exist and share a tokenizer before the first step" and the trailer.

### Task 16: Open PR 3

- [ ] **Step 1: Run every check** (same as Task 10 Step 1)
- [ ] **Step 2: Push and open the PR**

```bash
git push -u origin cleanup/pr3-run-record
gh pr create --base cleanup/pr2-input-control --head cleanup/pr3-run-record \
  --title "Run record schema 3: control set, per-step provenance, early model checks" --body-file $TOOLS/pr3-body.md
```

The body lists:
- the new record fields;
- the resume warnings;
- the novelty edge case;
- the early checks, including their exact error messages;
- that schema-2 records still render.

---

## PR 4: tests

Branch: `git switch -c cleanup/pr4-tests` (from the head of `cleanup/pr3-run-record`).

### Task 17: Tests that need git skip cleanly; the enclosing-repo test reaches its branch

**Files:**
- Modify: `tests/conftest.py`, `tests/test_record.py`, `tests/test_pipeline.py`

**Interfaces:**
- Produces, in `tests/conftest.py`:
  - `needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")`;
  - `needs_checkout = pytest.mark.skipif(engine_source()["commit"] is None, reason="needs a git checkout of dvx")`.

- [ ] **Step 1: Find every test that assumes git or this checkout**

Run: `grep -n "dvx_commit\|engine_source\|engine\"\]\|subprocess\|\"git\"\|fullmatch" tests/*.py`

Expect at least these four:
- `test_engine_source_in_this_checkout`;
- `test_engine_source_ignores_an_enclosing_repository`;
- `test_diff_sha256_hashes_the_uncommitted_diff`;
- in `test_reproducibility_fields`, the 40-hex check on `dvx_commit`.

Also check `test_resume_warns_when_the_engine_source_changed`. Its expected text includes `started['commit']`, which is the string "None" outside a checkout, whereas the warning prints "unknown".

- [ ] **Step 2: Change the tests**

1. `test_engine_source_in_this_checkout` gets `@needs_checkout`.
2. `test_diff_sha256_hashes_the_uncommitted_diff` uses `@needs_git` instead of its inline `skipif`.
3. `test_engine_source_ignores_an_enclosing_repository` gets `@needs_git` and a real enclosing repo:

```python
    pkg = tmp_path / "site-packages" / "dvx"
    pkg.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    monkeypatch.setattr(record, "_PACKAGE_DIR", pkg)
    calls, real = [], record._git
    monkeypatch.setattr(record, "_git", lambda *a: calls.append(a) or real(*a))
    assert engine_source() == {"commit": None, "dirty": None, "diff_sha256": None}
    assert calls == [("rev-parse", "--show-toplevel")]  # found the enclosing repo, then stopped
```

4. In `test_reproducibility_fields`, replace the 40-hex check with `assert env["dvx_commit"] == engine_source()["commit"] and env["dvx_dirty"] == engine_source()["dirty"]`.
5. `test_resume_warns_when_the_engine_source_changed` builds its expected text with `pipeline._describe(started)`.

- [ ] **Step 3: Run with git, and again with git hidden**

```bash
.venv/bin/pytest -q                                   # expect: all pass
mkdir -p $TOOLS/nogit && for f in /usr/bin/*; do [ "$(basename "$f")" = git ] || ln -sf "$f" $TOOLS/nogit/; done
env PATH="$PWD/.venv/bin:$TOOLS/nogit" .venv/bin/pytest -q -rs
```

Expected without git:
- every test passes;
- the skipped tests are exactly the `needs_git` and `needs_checkout` tests, with those reasons;
- nothing fails because of git.

If some other test fails only because `PATH` changed, report it rather than marking it.

- [ ] **Step 4: Commit** with message "Tests that need git skip cleanly; the enclosing-repo test reaches its branch" and the trailer.

### Task 18: Pin the contamination coverage boundary

**Files:**
- Modify: `tests/test_contamination.py`

Finding (2026-12-08): `test_flags_most_of_an_items_13grams` says its snippet covers "10 of the question's 16 13-grams". It covers 8, exactly `MIN_COVERAGE`. Measured with `_words` and `_ngrams`, 8 of 16 is flagged and 7 of 16 is not. The spec's "today's tests use 10 of 16" repeated that comment.

- [ ] **Step 1: Correct the existing test and add the boundary test**

1. Rename `test_flags_most_of_an_items_13grams` to `test_flags_a_snippet_holding_half_an_items_13grams`.
2. Change its comment to `# 8 of the question's 16 13-grams: exactly MIN_COVERAGE`.
3. Add the following (import `MIN_COVERAGE` and `_words` from `dvx.contamination`):

```python
def test_coverage_boundary_is_half_of_the_questions_13grams():
    assert MIN_COVERAGE == 0.5
    item = _item("medqa", QUESTION, ("Influenza", "Pneumonia"))
    words = _words(QUESTION)  # 28 normalized words: 16 13-grams
    assert find_contamination([_ex(1, " ".join(words[:20]))], [item]).n_flagged == 1  # 8 of 16
    assert find_contamination([_ex(1, " ".join(words[:19]))], [item]).n_flagged == 0  # 7 of 16
```

- [ ] **Step 2: Run the tests**

Run: `.venv/bin/pytest -q tests/test_contamination.py`. Expected: PASS. This test pins today's behaviour.

- [ ] **Step 3: Commit** with message "Pin the contamination coverage boundary; correct a test comment" and the trailer.

### Task 19: Open PR 4

- [ ] **Step 1: Run every check** (same as Task 10 Step 1)
- [ ] **Step 2: Push and open the PR**

```bash
git push -u origin cleanup/pr4-tests
gh pr create --base cleanup/pr3-run-record --head cleanup/pr4-tests \
  --title "Tests: skip cleanly without git; contamination coverage boundary" --body-file $TOOLS/pr4-body.md
```

The body says that acceptance results will be added (Tasks 20–21).

---

## Acceptance

### Task 20: CPU proof that nothing reported changed

**Files:**
- Create (outside the repo): `$TOOLS/run_tiny.py` and `$TOOLS/compare_runs.py`

**Interfaces:**
- Produces: `python $TOOLS/compare_runs.py <run_dir_a> <run_dir_b>`. It exits 0 when the two runs match, ignoring timing and the fields these PRs add. Task 21 uses it.

- [ ] **Step 1: Write the scripts**

`$TOOLS/run_tiny.py`:

```python
"""One pipeline run on the tiny model on CPU, using clean main's test_pipeline fixtures."""
import sys
from datetime import UTC, datetime
from pathlib import Path

tests_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(tests_dir))
import test_pipeline as tp  # noqa: E402

from dvx.run.pipeline import start_run  # noqa: E402

out_dir.mkdir(parents=True)
req = tp.make_request(out_dir)
rec = start_run(req, **tp.overrides(), now=datetime(2026, 12, 8, tzinfo=UTC))
print(req.home / "runs" / rec.run_id)
```

`$TOOLS/compare_runs.py`:

```python
"""Compare two run folders' step files and records, ignoring timing and the new fields."""
import json
import sys
from pathlib import Path

STEP_DROP = ("_wall_seconds", "_provenance", "control_lines", "control_fingerprint",
             "train.wall_seconds")
RECORD_DROP = ("dataset.control", "model.pretrain_tokens",
               "results.impact.train.tuned.wall_seconds",
               "results.impact.train.control.wall_seconds")
RECORD_KEEP = ("status", "dataset", "model", "seeds", "config", "results", "evaluation",
               "compute.tokens_trained_total", "compute.est_flops_total")


def drop(obj, dotted):
    *parents, last = dotted.split(".")
    for p in parents:
        obj = obj.get(p) if isinstance(obj, dict) else None
    if isinstance(obj, dict):
        obj.pop(last, None)


def get(obj, dotted):
    for p in dotted.split("."):
        obj = obj[p]
    return obj


def diffs(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            yield from diffs(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from diffs(x, y, f"{path}[{i}]")
    elif a != b:
        yield f"{path}: {a!r} != {b!r}"


a, b = Path(sys.argv[1]), Path(sys.argv[2])
names = sorted({p.name for d in (a, b) for p in (d / "steps").glob("*.json")})
sections = {}
for name in names:
    x, y = (json.loads((d / "steps" / name).read_text()) for d in (a, b))
    for key in STEP_DROP:
        drop(x, key), drop(y, key)
    sections[f"steps/{name}"] = list(diffs(x, y))
ra, rb = (json.loads((d / "record.json").read_text()) for d in (a, b))
for key in RECORD_DROP:
    drop(ra, key), drop(rb, key)
for key in RECORD_KEEP:
    sections[f"record.{key}"] = list(diffs(get(ra, key), get(rb, key)))
for name, found in sections.items():
    print(f"{name}: {'same' if not found else f'{len(found)} differences'}")
    for line in found[:10]:
        print("    ", line)
sys.exit(1 if any(sections.values()) else 0)
```

- [ ] **Step 2: Make sure `main`'s code is the stack's base**

```bash
git -C /home/emil/projects/dvx-gpu-run rev-parse HEAD
git -C /home/emil/projects/dvx-cleanup merge-base origin/main cleanup/pr4-tests   # must equal the line above
git -C /home/emil/projects/dvx-gpu-run status --porcelain                          # must be empty
```

- [ ] **Step 3: Run `main` twice and the PR 4 head once**

All three runs are on the CPU, with the GPU hidden.

```bash
T=/home/emil/projects/dvx-gpu-run/tests; P=$TOOLS/cpu-proof; PY=/home/emil/projects/dvx-cleanup/.venv/bin/python
export CUDA_VISIBLE_DEVICES=""
PYTHONPATH=/home/emil/projects/dvx-gpu-run/src $PY -c "import dvx; print(dvx.__file__)"   # expect dvx-gpu-run/src/dvx/__init__.py
A=$(PYTHONPATH=/home/emil/projects/dvx-gpu-run/src $PY $TOOLS/run_tiny.py $T $P/main-1 | tail -1)
B=$(PYTHONPATH=/home/emil/projects/dvx-gpu-run/src $PY $TOOLS/run_tiny.py $T $P/main-2 | tail -1)
C=$(PYTHONPATH=/home/emil/projects/dvx-cleanup/src $PY $TOOLS/run_tiny.py $T $P/pr4 | tail -1)
$PY $TOOLS/compare_runs.py $A $B    # expect: every section "same" (CPU runs repeat exactly)
$PY $TOOLS/compare_runs.py $A $C    # expect: every section "same"
```

If `main` differs from itself, CPU training isn't deterministic here. Stop and tell Emil, because the proof then needs the GPU rule from Task 21. If `main` and PR 4 differ, it's a bug in this round. Find it before going on.

- [ ] **Step 4: Save the two outputs** to `$TOOLS/cpu-proof/result.txt` for the PR 4 description.

### Task 21: Slow tests and the GPU confirmation

- [ ] **Step 1: Check the GPU is free**

Run: `nvidia-smi`. If Ollama holds memory, ask Emil whether to stop it, and wait for his answer.

- [ ] **Step 2: Run the slow tests that fit on the card**

```bash
cd /home/emil/projects/dvx-cleanup && git switch --detach cleanup/pr4-tests
.venv/bin/pytest -m slow --collect-only -q | grep 4B-Base          # confirm the 4B→8B test's id
.venv/bin/pytest -m slow -q --deselect "tests/test_novelty.py::test_registry_reference_has_lower_loss_than_its_target[Qwen/Qwen3-4B-Base]"
```

Expected: everything passes, except the deselected test (it needs about 17 GB).

- [ ] **Step 3: Rerun M1 run 2's inputs at the PR 4 head**

Run from the clean worktree with a fresh home. Run it in the background; it takes 19–40 minutes.

```bash
test -z "$(git status --porcelain)"           # the worktree must be clean (dvx_dirty false)
H=/home/emil/projects/dvx/.dvx/acceptance/2026-12-08-cleanup/pr4
mkdir -p $H/calibration && cp /home/emil/projects/dvx/.dvx/calibration/wiki_v2_2025-05-01_200.json $H/calibration/
/usr/bin/time -v .venv/bin/dvx run /home/emil/projects/dvx/data/medmcqa_train_2k.jsonl \
  --model Qwen/Qwen3-1.7B-Base --domain medical-qa --profile quick --type medical-qa \
  --home $H > $H/stdout.txt 2> $H/stderr.txt
```

- [ ] **Step 4: Compare with the reference run**

```bash
REF=/home/emil/projects/dvx/.dvx/runs/20261207-141955-8c7ff65f
NEW=$(ls -d $H/runs/*)
.venv/bin/python $TOOLS/compare_runs.py $REF $NEW
.venv/bin/python -c "import json,sys; [print(k, *(json.load(open(f'{d}/record.json'))['env'][k] for d in sys.argv[1:])) for k in ('torch','transformers','peft','device_name')]" $REF $NEW
```

These must be "same":
- the step files `dataset`, `duplicates`, `contamination`, `scan_target`, `scan_reference` and `eval_base`;
- `record.results`' `duplicates`, `contamination`, `novelty`, `exposure` and `baseline`.

The libraries and the device name must match. A difference in those explains any difference elsewhere, so report it.

If `tuned_s0.json`, `control_s0.json` and `results.impact` are also "same": pass. Skip Step 5.

- [ ] **Step 5 (only if a trained arm differs): Rerun `main` once and compare**

Use the same command from `/home/emil/projects/dvx-gpu-run` (its own `.venv/bin/dvx`), with `H=…/acceptance/2026-12-08-cleanup/main`. Then compare `REF` with that run.

**Pass rule** (from the spec): PR 4 differs from the reference no more than `main` differs from itself. Compare these two counts:
- the differing `predicted` entries in `tuned_s0.json` and `control_s0.json`;
- the difference in the headline `delta_data_specific.target.value`.

If PR 4's differences exceed `main`'s, it isn't a pass. Report both sets of numbers to Emil.

- [ ] **Step 6: Check the new fields in the PR 4 run's `record.json`**

- `schema_version == 3`.
- `dataset.control == {"id": "databricks/databricks-dolly-15k", "revision": "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a", "seed": 0, "n": 2000, "fingerprint": "a9c1a54bb93ed20ca23ba3b369e5bb98683942bf06def1c783b8be1ec1ae9ac1"}`. This is the pinned fingerprint again, this time from a real run.
- `model.pretrain_tokens == 36e12`.
- Every `compute.steps` entry has `device_name == "NVIDIA GeForce RTX 5070 Ti"` and `dvx_dirty == false`.
- There is no provenance line in `report.md`.

### Task 22: Write up and hand over

- [ ] **Step 1: Add the results to PR 4's description**

Use `gh pr edit cleanup/pr4-tests --body-file …`. Include:
- the CPU proof output;
- the slow-test result;
- the GPU comparison;
- the new-field check.

- [ ] **Step 2: Update the Research Log and memory**

1. In the Research Log Claude Doc (id `239d3ed3-bc7c-4dc7-be68-99f7104f203c`), read it first, then add a decision-log row: the PRs opened, and the acceptance result.
2. Update the memory note `dvx-cleanup-round.md`.

- [ ] **Step 3: Tell Emil**

- The four PR links, to be merged in order.
- What the acceptance showed.
- **Before he runs `git pull` on `main` after PR 1 merges,** two kinds of local file would block the pull:
  - **His four commented files** (`data.py`, `models.py`, `prompting.py`, `scan/duplicates.py`). Their comments are in PR 1, rewrapped and with the three fixes, so he can discard his local edits to those files.
  - **The two untracked copies of the design and the plan** in `docs/superpowers/`, which are now in PR 1.
- The contamination test comment that said 10 of 16 when it was 8 (Task 18).

## Calls made while planning (beyond the spec)

1. **How tests swap out the model checks.** The existing tests keep the real `check_models`, because it reaches only the tiny pinned model the tests already load from the cache. New tests swap it out where they need to.
2. **The resume warning compares more than the spec named.** It checks `device` as well as `device_name` and the three library versions (`_SETUP_KEYS`). A switch from CPU to GPU on one machine shows up either way.
3. **The comments land in four commits**, one per group of modules, after the formatting commit. That gives each group its own review. The spec said "the second commit".
4. **The ruff version isn't pinned.** CI's format check uses whatever ruff `.[dev]` installs, and that version isn't pinned. If a future ruff changes its style, CI will flag files, and they get reformatted then.
5. **The contamination test's comment and name get corrected** (Task 18), because the comment misstated the coverage.
