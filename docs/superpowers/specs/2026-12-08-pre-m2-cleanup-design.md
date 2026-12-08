# Pre-M2 cleanup: comments, and fixes that leave the measurement unchanged

**Date:** 2026-12-08
**Status:** Approved by Emil, 2026-12-08 (reviewed by a builder check the same day)
**Scope approved:** 2026-12-07 (the "do now" list); PR layout approved 2026-12-08

## Why

dvx promises an open, verifiable report: anyone with the same inputs can rerun a run and check it. Every run record must also be good enough to train the value predictor later (design spec, 2026-10-30). This round prepares the code for Milestone 2 in two ways:

- **It makes the code readable.** Emil is learning it, and the repo is public.
- **It closes gaps in what a run records and checks.** Today a record doesn't name the control rows it trained on. It doesn't say which code or device produced each step of a resumed run. A typo in a model name is only caught after minutes of work.

M2 will change *what dvx measures*. This round must not, for two reasons. M2's runs should be comparable with M1's. And measurement changes should be decided once, in M2's design, rather than trickling in during a cleanup.

## Goals

1. A plain-language comment above every function and class in `src/dvx` and `scripts`.
2. Fix the parked items approved on 2026-12-07 as "do now".
3. Make a run record name everything a rerun needs: the control rows, and the code and device each step ran on.

## Non-goals

- **Anything that changes a number dvx reports.** That covers:
  - duplicate counting (issues #1, #3, #4, #5);
  - the training window (#2);
  - novelty, exposure, a format-matched control and the contamination rules (backlog 1–4);
  - merging the LoRA adapter before evaluation (backlog 7);
  - the PubMedQA prompt (backlog 8).

  All of these go to M2's design.
- **M2 itself**, starting with the positive control. It is on hold.
- **Two dropped items.** Changing the sampler (#9) and the end-of-text token on cut-off answers (#7) are dropped.
- **The fixed control seed.** The Dolly rows are always picked with seed 0, whatever the training seed. That's an M2 design question; this round logs it and leaves it alone.
- **GitHub issues.** `issuesisaw.md` stays as it is; it isn't turned into issues.

## Anti-goals: these would be failures even if everything else worked

- A run on the same inputs, hardware and seed reports a different number after these PRs than before.
- A comment that misdescribes the code.
- Real code changes buried among comments.
- Any M2 measurement change slipping in.

## Constraints

- **Pull requests only.** Every change goes in as a PR that Emil reviews and merges. Nothing is pushed to `main` (public repo).
- **Four stacked PRs, merged in order.** Each one passes `ruff format --check`, `ruff check` and `pytest`.
  - `ruff format --check` fails on `main` today (12 files). CI only runs `ruff check`, so nobody noticed. PR 1 fixes this (see below).
  - The slow tests that touch changed code pass too, where they fit on this PC. The 4B→8B case of `test_registry_reference_has_lower_loss_than_its_target` needs about 17 GB, more than the 5070 Ti has, so it's skipped. The registry entries it reads don't change.
- **Emil's checkout is left alone.** His uncommitted comments stay in his working copy; the work happens in a separate git worktree.
- **The record schema is versioned.** The record changes come with a schema bump from 2 to 3, so readers of the corpus can tell old rows from new. Code that reads records (the report, `dvx list`) keeps reading schema-2 rows.
- **No new dependencies.**

## Approaches

### Packaging

| Option | Trade-off |
|---|---|
| One PR with everything | About 15 lines of real change would sit under about 200 comments, so review is all risk-hunting |
| **Four stacked PRs by theme (chosen)** | Each PR reads as one idea. The comments PR can be proved to change no code |
| One PR per item (about 12) | A lot of review overhead for small items |

Emil approved four stacked PRs on 2026-12-08.

### How a run records where its steps came from (PR 3)

| Option | Trade-off |
|---|---|
| Record the commit the run started on, next to the one it finished on | Shows that something changed, but not which steps it affected |
| **Record the commit and device for each step (chosen; my call)** | Shows exactly which steps came from which code and hardware. About the same amount of code |

Per-step recording is chosen because M1 showed that the Mac and the GPU give different answers on 1–5.5% of items. A run resumed on another device is a real case, and the record should show where the switch happened.

## The design

### PR 1: comments and formatting only

**Formatting comes first, as its own commit.**
- `ruff format` runs on every Python file. Today that changes 11 files: 5 in `src`, 1 script and 5 tests. Each one was checked on 2026-12-08 and parses to an identical AST before and after.
- `docs/` is excluded from the formatter, so the historical M1 plan isn't rewritten. Ruff 0.17 formats Python blocks inside Markdown.
- CI gains a `ruff format --check` step, so formatting stays fixed.

**Comments go in the second commit.**

**Where.** Above every `def` and `class` in `src/dvx/**/*.py` and `scripts/*.py`, about 204 of them. If a definition has decorators, the comment goes above them. Module-level constants get a comment only where the name doesn't explain itself.

**Style (Emil's).** `# `, then everyday language: what the code does, and where it fits in a run. It takes one to three lines, wrapped at 100 characters. Where a docstring already exists, the comment doesn't repeat it. It says the same thing more plainly, or adds the "why", or where it's used. Imports keep their following blank line, so ruff's import-sort check (I001) passes.

**Emil's existing comments** in `data.py`, `models.py`, `prompting.py` and `scan/duplicates.py` stay in his wording, with three fixes:

| Where | What his comment says | What the code does |
|---|---|---|
| `_parse_messages` | It parses the dataset and fine-tunes | It turns one chat-format line into system, prompt and response |
| `_adds_bos` | It adds a BOS token | It only answers whether the tokenizer adds one by itself |
| `_qwen3_base` | "Tghe" | Typo for "The" |

**Proof that only comments changed.** For every changed `.py` file, `ast.dump(ast.parse(...))` is identical before and after. An AST ignores comments, but it keeps docstrings, so a changed docstring would show up. The check's command and output go in the PR description.

**Also in this PR:** this design doc and the implementation plan.

### PR 2: input and control

1. **Clearer chat-format errors (#6).** Every `_parse_messages` error names the roles it found. For example: `line 3: expected an optional system message, then one user message and one assistant message; got roles [assistant, user]`. The cases are:
   - not a list of `{role, content}` (today's "missing" message stays);
   - roles in the wrong order;
   - two system messages;
   - a true multi-turn chat (today's multi-turn message stays, with the roles added).

   Exactly the same lines are accepted and rejected as today; only the messages change.
2. **Dolly rows are validated like user rows (#10).** Each control row goes through the same checks a user's row gets: strings, valid Unicode, a non-empty response. One shared helper does the checking for both. The checks apply to the prompt and response as built, with Dolly's `context` already joined to the prompt. A failing row raises an error. All 15,011 rows at the pinned revision pass (checked 2026-12-07), so a failure would mean a broken download. A slow test loads the pinned revision and asserts that every row passes.
3. **The redundant conditional goes (#11)** in `load_control_examples`. `sample_examples` already returns the full list when `n >= len(examples)`.
4. **Each run saves which control rows it used.** The control step's output (`steps/control_s{seed}.json`) gains:
   - `control_lines`: the Dolly row numbers used, 1-based, as in `Example.line`;
   - `control_fingerprint`: `fingerprint()` of those examples, the same function used for the user's dataset.

   **Tests:**
   - A fast test pins the pick. `sample_examples` over 15,011 synthetic rows with `n=2000, seed=0` must give a fixed SHA-256 of the chosen line numbers. If a future Python changes `random.sample`, this test fails, with no network needed.
   - A slow test ties that pick to the real data. On the pinned Dolly revision, it pins the same line hash plus the control fingerprint.

   No number changes: the same rows are drawn; they're only written down.

### PR 3: run record (schema 3)

1. **Pretraining tokens in the record (#8).** `model.pretrain_tokens` is taken from the registry; it is None for unregistered models. `ModelInfo.params_b` is removed (my call). Nothing reads it, and every record already stores the counted parameter count as `model.params`, which is more precise.
2. **The record names the control set.** `dataset.control` = `{id, revision, seed, n, fingerprint}`, filled from the control step. It is None when no control arm ran (a scan, or a run stopped at the baseline check).
3. **Each step records where it came from.**
   - Every step file gains `_provenance` next to `_wall_seconds`. It holds:
     - `device`: `cuda`, `mps` or `cpu`;
     - `device_name`: the actual hardware, such as "NVIDIA GeForce RTX 5070 Ti" or the Mac's chip;
     - `dvx_commit`, `dvx_dirty` and `dvx_diff_sha256`;
     - the `torch`, `transformers` and `peft` versions.

     Hardware and library versions are included because either one can change the numbers. M1 showed that the Mac and the GPU disagree on 1–5.5% of items, and M2 may resume runs on rented GPUs, which would also report as `cuda`.
   - In the record, each `compute.steps[name]` entry gains the same fields. They are None for step files written before this change.
   - `env` keeps describing the process that finished the run.
   - `request.json` also saves the provenance the run started with. On resume, dvx warns when the device name or a library version differs, as it already does for a changed commit.
   - The report adds one line when the steps differ in any provenance field, pointing to `compute.steps` in `record.json`.
4. **A dirty run says which uncommitted code it ran.** When the tree is dirty, `engine_source()` adds `diff_sha256`, the SHA-256 of `git diff HEAD --binary`. It is None when the tree is clean or git is unavailable, and `env` gains `dvx_diff_sha256`. Untracked files aren't covered, and the docstring says so. The resume warning compares commit and dirty only, so an old `request.json` without the new key doesn't warn on its own account.
5. **The no-losses edge case in novelty.** When no mismatched pair has a finite loss, `n_excluded` will count only the examples whose own loss is missing; today it counts all of them. The report's reference line will show even when there is no noise threshold. Normal runs are unaffected.
6. **No code change for inconclusive novelty's fractions (my call).** An inconclusive novelty keeps its bucket fractions. That's deliberate (the docstring says so), and M1's novelty analysis used them. The comment in PR 1 and the record's docstring say that consumers must check `novelty.status` first.
7. **Checks before the first step** of a new run or scan, right after the dataset loads and before the calibration fetch or any model load:
   - **The models exist.** The target and the reference (if any) must exist at their revisions. dvx fetches each one's `config.json` through the Hugging Face cache; for a local folder, the folder must contain `config.json`. A failure raises `DvxUserError` naming the model and revision.
   - **The tokenizers match.** dvx loads both tokenizers and compares their vocabularies. A mismatch raises `DvxUserError`. The message explains that novelty compares per-token losses, and suggests a reference from the same model family.

     This fails fast rather than marking novelty unavailable (my call). A mismatched reference is always a mistake, and the user should find out in seconds, not after two hours.
   - **Tests stay offline.** Both checks can be swapped out, as `calibration_fetcher` can be.
   - **Resume skips them,** because the run already passed them at the start.
8. **The schema goes from 2 to 3.**

### PR 4: tests

1. **The enclosing-repo test actually reaches its branch.** `tmp_path` becomes a real git repo (`git init`), so `engine_source` gets past `rev-parse` and takes the "a different repository" branch. The test is skipped if git is missing.
2. **Tests that need git skip cleanly** when git or the dvx checkout is absent, for example when testing an installed copy. `test_engine_source_in_this_checkout` is one; the builder should search for others.
3. **A test pins the contamination coverage boundary.**
   - An example containing exactly `MIN_COVERAGE` of an item's 13-grams (8 of 16) is flagged; one with 7 of 16 is not. Today's tests use 10 of 16 and 1 of 16.
   - This is my reading of the backlog note "no test pins per-example contamination coverage". The other reading, that every scanned example is checked, already has a test: `test_contamination_checks_the_whole_scan_sample`.

## How we know it worked

- **Each PR:** lint and tests pass. PR 1's AST check passes.
- **The main proof is on the CPU, because it's deterministic there.**
  - Run the pipeline end to end on the tiny test model, at `main` and at the PR 4 head, with the same small dataset.
  - `results` must be identical except for the timing fields (`wall_seconds`) and the new fields.
- **Confirmation on the GPU.** Rerun M1 run 2's inputs from a clean worktree of the PR 4 head:
  - Qwen3-1.7B-Base, reference 4B-Base, the quick profile;
  - `data/medmcqa_train_2k.jsonl`.

  **Where it runs.** It uses a fresh `--home` holding a copy of the reference run's Wikipedia calibration cache. That way the check runs on the same calibration texts and adds no rows to the real corpus.

  **What must match.** Compare against run `20261207-141955-8c7ff65f`, ignoring timing fields.
  - Every step without training must match exactly: dataset, duplicates, contamination, novelty, exposure, the base eval and the baseline check.
  - The trained arms should match too. If they don't, rerun `main` once with the same setup. The check passes if PR 4 differs from the reference no more than `main` differs from itself, since CUDA training may not be bit-reproducible: dvx seeds its random numbers but doesn't force deterministic kernels.

  **Cost.** 19 to 40 minutes of GPU time. Check that Ollama is idle first.
- **The new record fields are filled** in that run: the control set, pretraining tokens and per-step provenance.

## Left to the builder

- The exact wording of comments, following the style above, and of error messages.
- Test names, helper names, and where the shared validation helper lives.
- Whether per-step provenance is written by `cached_step` or by `_Run.step`.

## Calls I made (for Emil to check)

1. Per-step provenance, rather than only a start commit. It includes the hardware name and library versions, not just `cuda`/`mps`/`cpu`.
2. Reformatting all Python files in PR 1, and adding the format check to CI.
3. The acceptance check: CPU first, then the GPU, with a fallback for CUDA training that isn't bit-reproducible.
4. Dropping `params_b`, rather than storing it next to `params`.
5. Failing fast on mismatched tokenizers, rather than marking novelty unavailable.
6. Keeping inconclusive novelty's fractions.
7. Adding a diff hash for dirty runs (backlog 5).
8. My reading of the contamination-coverage test item.
9. Putting this design doc and the plan in PR 1.
