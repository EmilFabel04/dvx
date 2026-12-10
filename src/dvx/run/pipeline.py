"""Step-cached pipeline: dataset scan, quick impact run, and resume.

A run lives in ``home/runs/<run_id>/``: ``request.json`` (what was asked), one JSON
file per finished step under ``steps/``, then ``report.md`` and ``record.json``.
Each step loads the models it needs and releases them before returning, so at most
one model is in memory at a time.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import get_args

import numpy as np
from huggingface_hub import try_to_load_from_cache
from transformers import PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

import dvx
from dvx.config import PROFILES, Profile, ScanConfig, TrainConfig
from dvx.contamination import find_contamination
from dvx.data import (
    DOLLY_ID,
    DOLLY_REVISION,
    Example,
    fingerprint,
    load_control_examples,
    load_examples,
    sample_examples,
)
from dvx.errors import DvxUserError
from dvx.evals.registry import (
    LETTERS,
    N_SHOTS,
    Group,
    Suite,
    SuiteItems,
    get_suite,
    load_suite_items,
    load_suite_shots,
)
from dvx.evals.scorer import PROTOCOL, score_mcq
from dvx.evals.stats import (
    BaselineCheck,
    baseline_check,
    chance_level,
    group_accuracy,
    paired_delta,
)
from dvx.models import (
    check_model_exists,
    check_same_tokenizer,
    count_params,
    load_model,
    model_info,
    pick_device,
    release,
)
from dvx.record import (
    PROVENANCE_KEYS,
    SCHEMA_VERSION,
    RunRecord,
    append_to_corpus,
    engine_source,
    env_info,
    new_run_id,
    read_corpus,
    save_record,
    step_provenance,
)
from dvx.report import render_report
from dvx.run.steps import cached_step, write_json_atomic
from dvx.scan.calibration import (
    CALIBRATION_SOURCE,
    CalibrationSet,
    CalibrationUnavailable,
    calibration_sha256,
    fetch_calibration_texts,
)
from dvx.scan.duplicates import duplicate_stats
from dvx.scan.exposure import assess_exposure, exposure_inconclusive, min_k_score
from dvx.scan.losses import response_losses, token_logprobs
from dvx.scan.novelty import (
    NoveltyResult,
    bucket_examples,
    classify,
    mismatched_pairs,
    novelty_unavailable,
)
from dvx.train import finetune_lora

GROUPS: tuple[Group, ...] = get_args(Group)
SEED = 0  # scan and train samples, mismatched pairs, control sample, bootstrap
NO_RELEASE_DATE = "model release date unknown; pass --unseen-after"
NO_REFERENCE = "no reference model"
TOO_FEW_EXAMPLES = "need at least 2 examples"
_SNAPSHOT = re.compile(r"snapshots/([0-9a-f]{40})/")

CalibrationFetcher = Callable[[date, int, Path], CalibrationSet]
ControlLoader = Callable[[int, int], list[Example]]


# everything the user asked for in one run: the data, the model, the domain, the profile
# and the declared details; saved as request.json so a resumed run knows what was asked
@dataclass(frozen=True)
class RunRequest:
    data_path: Path
    model_id: str
    revision: str | None
    domain: str
    profile: str
    reference_id: str | None
    unseen_after: date | None
    declared_type: str | None
    declared_date_range: tuple[str, str] | None
    home: Path


# a function that checks a request's models before a new run starts and raises DvxUserError
# if they cannot be used; start_run and run_scan take one so tests can swap it out
ModelChecker = Callable[[RunRequest], None]


# the default ModelChecker: the target must exist, and so must a reference that is a different
# model, with the same tokenizer as the target; runs right after the dataset loads
def check_models(req: RunRequest) -> None:
    check_model_exists(req.model_id, req.revision)
    ref_revision = _reference_revision(req)
    if req.reference_id is not None and (req.reference_id, ref_revision) != (
        req.model_id,
        req.revision,
    ):
        check_model_exists(req.reference_id, ref_revision)
        check_same_tokenizer(req.model_id, req.revision, req.reference_id, ref_revision)


# one run's working state, passed to every step; resume rebuilds it from request.json
@dataclass
class _Run:
    """One run's resolved inputs, plus the outputs of the steps it has passed."""

    req: RunRequest
    run_id: str
    created_at: str
    scan_only: bool
    examples: list[Example]
    fingerprint: str
    profile: Profile
    suite: Suite
    items: SuiteItems
    shots: SuiteItems  # few-shot examples per benchmark; empty for a scan
    device: str
    calibration_fetcher: CalibrationFetcher
    control_loader: ControlLoader
    provenance: dict  # where this run's new steps run: device, dvx commit, library versions
    outputs: dict[str, dict] = field(default_factory=dict)
    reference_revision: str | None = None  # resolved when the reference step runs

    # the folder holding this run's request, step files, report and record
    @property
    def dir(self) -> Path:
        return self.req.home / "runs" / self.run_id

    # the single training seed of this run's profile, used in the tuned/control step names
    @property
    def seed(self) -> int:
        return self.profile.seeds[0]

    # runs one step through cached_step, so a resumed run reuses finished steps, and keeps
    # its output in run.outputs for the later steps and the record; new steps save run.provenance
    def step(self, name: str, fn: Callable[[], dict]) -> dict:
        self.outputs[name] = cached_step(self.dir, name, fn, provenance=self.provenance)
        return self.outputs[name]


# a whole run: the scan, the base model's eval and baseline check, then the tuned and control
# fine-tunes, after the models are checked; used by `dvx run`
def start_run(
    req: RunRequest,
    *,
    profile_obj: Profile | None = None,
    items: SuiteItems | None = None,
    shots: SuiteItems | None = None,
    calibration_fetcher: CalibrationFetcher = fetch_calibration_texts,
    control_loader: ControlLoader = load_control_examples,
    model_checker: ModelChecker = check_models,
    device: str | None = None,
    now: datetime | None = None,
) -> RunRecord:
    """Scan the dataset, then measure its impact with one tuned and one control fine-tune."""
    return _new_run(
        req,
        scan_only=False,
        now=now,
        profile_obj=profile_obj,
        items=items,
        shots=shots,
        calibration_fetcher=calibration_fetcher,
        control_loader=control_loader,
        model_checker=model_checker,
        device=device,
    )


# the scan only, no training or evaluation, after the models are checked; used by `dvx scan`
def run_scan(
    req: RunRequest,
    *,
    profile_obj: Profile | None = None,
    items: SuiteItems | None = None,
    shots: SuiteItems | None = None,
    calibration_fetcher: CalibrationFetcher = fetch_calibration_texts,
    control_loader: ControlLoader = load_control_examples,
    model_checker: ModelChecker = check_models,
    device: str | None = None,
    now: datetime | None = None,
) -> RunRecord:
    """Run only the scan steps (no evaluation or training); the status is "scan_only"."""
    return _new_run(
        req,
        scan_only=True,
        now=now,
        profile_obj=profile_obj,
        items=items,
        shots=shots,
        calibration_fetcher=calibration_fetcher,
        control_loader=control_loader,
        model_checker=model_checker,
        device=device,
    )


# used by `dvx resume`: rebuilds the run from request.json, refuses if the suite version
# or a profile override differs, warns if the code or setup changed, then runs _execute so
# only unfinished steps are redone
def resume_run(
    run_id: str,
    home: Path,
    *,
    profile_obj: Profile | None = None,
    items: SuiteItems | None = None,
    shots: SuiteItems | None = None,
    calibration_fetcher: CalibrationFetcher = fetch_calibration_texts,
    control_loader: ControlLoader = load_control_examples,
    device: str | None = None,
) -> RunRecord:
    """Continue a run from its saved steps. A finished run's record is returned as saved."""
    home = Path(home)
    run_dir = home / "runs" / run_id
    request_path = run_dir / "request.json"
    if not request_path.exists():
        raise FileNotFoundError(f"no run {run_id!r} in {home / 'runs'}")
    record_path = run_dir / "record.json"
    if record_path.exists():
        return RunRecord(**json.loads(record_path.read_text(encoding="utf-8")))
    saved = json.loads(request_path.read_text(encoding="utf-8"))
    domain = saved["request"]["domain"]
    started_with, current = saved.get("suite_version", "1"), get_suite(domain).version
    if started_with != current:
        raise DvxUserError(
            f"run {run_id} was started with suite v{started_with}; this dvx scores {domain} "
            f"with v{current}, so its cached eval steps are not comparable. Start a new run."
        )
    _warn_if_engine_changed(run_id, saved.get("engine", {"commit": None, "dirty": None}))
    profile = _profile_from_json(saved["profile"])
    if profile_obj is not None and profile_obj != profile:
        raise DvxUserError(
            f"the profile override differs from the profile run {run_id} was started with; "
            "resume without one so cached and new steps share a config"
        )
    req = replace(_request_from_json(saved["request"]), home=home)
    examples = load_examples(req.data_path)
    run = _prepare(
        req,
        run_id,
        saved["created_at"],
        saved["scan_only"],
        examples,
        profile_obj=profile,
        items=items,
        shots=shots,
        calibration_fetcher=calibration_fetcher,
        control_loader=control_loader,
        device=device,
    )
    _warn_if_setup_changed(run_id, saved.get("provenance"), run.provenance)
    return _execute(run)


# starts a fresh run for start_run and run_scan: loads the data, checks the models, makes a new
# run id, saves request.json (with where the run starts), then hands over to _execute
def _new_run(
    req: RunRequest,
    *,
    scan_only: bool,
    now: datetime | None,
    model_checker: ModelChecker,
    **resolve,
) -> RunRecord:
    examples = load_examples(req.data_path)  # first, so format errors fail before any loading
    req = _resolve_request(req)
    model_checker(req)  # before any folder, download or model load
    now = now or datetime.now(UTC)
    run_id = new_run_id(now, fingerprint(examples))
    run = _prepare(req, run_id, now.isoformat(), scan_only, examples, **resolve)
    run.dir.mkdir(parents=True)  # FileExistsError rather than reuse another run's steps
    request = {
        "created_at": run.created_at,
        "scan_only": scan_only,
        "profile": asdict(run.profile),
        "request": _request_to_json(run.req),
        "suite_version": run.suite.version,  # resume refuses another version's cached evals
        "engine": engine_source(),
        "provenance": run.provenance,
    }
    write_json_atomic(run.dir / "request.json", request, indent=2)
    return _execute(run)


# turns a saved engine commit into short text for the warning, adding (dirty) if it had edits
def _describe(source: dict) -> str:
    commit = source.get("commit") or "unknown"
    return commit + (" (dirty)" if source.get("dirty") else "")


# called on resume only: warns if the dvx commit or its dirty flag differs from when the run
# started (the diff hash is not compared, so older saved requests stay quiet)
def _warn_if_engine_changed(run_id: str, started: dict) -> None:
    now = engine_source()
    if (started.get("commit"), started.get("dirty")) != (now["commit"], now["dirty"]):
        print(
            f"dvx: warning: run {run_id} was started with dvx commit {_describe(started)}, "
            f"now {_describe(now)}; its cached steps came from the earlier code.",
            file=sys.stderr,
        )


# the setup fields whose change on resume is worth a warning (the dvx commit has its own)
_SETUP_KEYS = ("device", "device_name", "torch", "transformers", "peft")


# called on resume only: warns if the device or a library version differs from when the run
# started; a run saved without provenance (before schema 3) stays quiet
def _warn_if_setup_changed(run_id: str, started: dict | None, now: dict) -> None:
    if not started:
        return
    changed = [k for k in _SETUP_KEYS if started.get(k) != now.get(k)]
    if changed:
        before = ", ".join(f"{k} {started.get(k)}" for k in changed)
        after = ", ".join(f"{k} {now.get(k)}" for k in changed)
        print(
            f"dvx: warning: run {run_id} was started with {before}, now {after}; "
            "its cached steps ran on the earlier setup.",
            file=sys.stderr,
        )


# builds the _Run for a new or resumed run: picks the profile, loads the benchmark items and
# few-shot examples (shots stay empty for a scan), picks the device and notes the setup (device,
# dvx code, library versions) that new steps will save
def _prepare(
    req: RunRequest,
    run_id: str,
    created_at: str,
    scan_only: bool,
    examples: list[Example],
    *,
    profile_obj: Profile | None,
    items: SuiteItems | None,
    shots: SuiteItems | None,
    calibration_fetcher: CalibrationFetcher,
    control_loader: ControlLoader,
    device: str | None,
) -> _Run:
    profile = profile_obj or PROFILES[req.profile]
    if len(profile.seeds) != 1:
        raise ValueError(
            f"the pipeline trains exactly one seed; profile {profile.name!r} has {profile.seeds}"
        )
    suite = get_suite(req.domain)
    if items is None:
        items = load_suite_items(suite)
    if shots is None:
        shots = {} if scan_only else load_suite_shots(suite, items)
    device = device or pick_device()
    return _Run(
        req=req,
        run_id=run_id,
        created_at=created_at,
        scan_only=scan_only,
        examples=examples,
        fingerprint=fingerprint(examples),
        profile=profile,
        suite=suite,
        items=items,
        shots=shots,
        device=device,
        calibration_fetcher=calibration_fetcher,
        control_loader=control_loader,
        provenance=step_provenance(device),
    )


# new runs only: fills in the model's default revision, reference and release date from
# the registry, and makes the data path absolute so resume works from any folder
def _resolve_request(req: RunRequest) -> RunRequest:
    """Fill model defaults from the registry and make the data path absolute, so a run
    can be resumed from any working directory."""
    info = model_info(req.model_id)
    return replace(
        req,
        data_path=Path(req.data_path).resolve(),
        revision=req.revision or info.revision,
        reference_id=req.reference_id or info.reference_id,
        unseen_after=req.unseen_after or info.unseen_after,
    )


# finds which revision of the reference model to load; used before the reference step and
# when it loads the model
def _reference_revision(req: RunRequest) -> str | None:
    """The reference's pinned revision: the target's if they are the same model, else the
    registry's; None if neither pins one (the reference step then records the commit)."""
    if req.reference_id is None:
        return None
    if req.reference_id == req.model_id:
        return req.revision
    return model_info(req.reference_id).revision


# turns a RunRequest into plain JSON-friendly values for request.json
def _request_to_json(req: RunRequest) -> dict:
    return {
        **asdict(req),
        "data_path": str(req.data_path),
        "home": str(req.home),
        "unseen_after": req.unseen_after.isoformat() if req.unseen_after else None,
        "declared_date_range": _date_range(req),
    }


# the reverse of _request_to_json, used by resume to rebuild the request
def _request_from_json(d: dict) -> RunRequest:
    return RunRequest(
        **{
            **d,
            "data_path": Path(d["data_path"]),
            "home": Path(d["home"]),
            "unseen_after": date.fromisoformat(d["unseen_after"]) if d["unseen_after"] else None,
            "declared_date_range": (
                tuple(d["declared_date_range"]) if d["declared_date_range"] else None
            ),
        }
    )


# rebuilds the saved Profile from request.json on resume (lists back into tuples)
def _profile_from_json(d: dict) -> Profile:
    train = d["train"]
    return Profile(
        **{
            **d,
            "seeds": tuple(d["seeds"]),
            "train": TrainConfig(
                **{**train, "lora_target_modules": tuple(train["lora_target_modules"])}
            ),
            "scan": ScanConfig(**d["scan"]),
        }
    )


# the declared date range as a list (or None), for request.json and the record
def _date_range(req: RunRequest) -> list[str] | None:
    return list(req.declared_date_range) if req.declared_date_range else None


# the heart of a run, shared by new and resumed runs: runs each step in order (dataset,
# scan steps, then eval and fine-tunes unless scan-only or the baseline check fails) and finishes
def _execute(run: _Run) -> RunRecord:
    ds = run.step("dataset", lambda: _dataset_step(run))
    if ds["fingerprint"] != run.fingerprint:
        raise DvxUserError(
            f"dataset {run.req.data_path} changed since run {run.run_id} started "
            f"(fingerprint was {ds['fingerprint'][:12]}, now {run.fingerprint[:12]})"
        )
    by_line = {e.line: e for e in run.examples}
    scan = [by_line[n] for n in ds["scan_lines"]]
    train = [by_line[n] for n in ds["train_lines"]]
    results = {
        "duplicates": _public(run.step("duplicates", lambda: _duplicates_step(run))),
        "contamination": _public(run.step("contamination", lambda: _contamination_step(run, scan))),
    }
    target = run.step("scan_target", lambda: _scan_target_step(run, scan))
    if run.req.revision is None:  # pin later loads and the record to the commit just loaded
        run.req = replace(run.req, revision=target["commit"])
    run.reference_revision = _reference_revision(run.req)
    skip = _reference_skip(run.req, scan)
    if skip:
        novelty = novelty_unavailable(skip, len(scan))
    else:
        ref = run.step("scan_reference", lambda: _scan_reference_step(run, scan))
        run.reference_revision = run.reference_revision or ref["commit"]
        novelty = _novelty(run, target, ref)
    results["novelty"] = _novelty_summary(run, novelty, scan)
    results["exposure"] = _exposure(run, target)
    if run.scan_only:
        return _finish(run, "scan_only", results, ds, target)

    base = run.step("eval_base", lambda: _eval_base_step(run))
    check = _baseline(run, base["correct"])
    results["baseline"] = asdict(check)
    if not check.ok:
        return _finish(run, "stopped_baseline", results, ds, target)

    tuned = run.step(f"tuned_s{run.seed}", lambda: _finetune_step(run, train))
    control = run.step(f"control_s{run.seed}", lambda: _control_step(run, len(train)))
    results["impact"] = _impact(run, base, tuned, control)
    return _finish(run, "complete", results, ds, target)


# --- steps ----------------------------------------------------------------------------


# loads a model for one step and always frees it afterwards, so only one model is in
# memory at a time
@contextmanager
def _loaded(
    model_id: str, revision: str | None, device: str
) -> Iterator[tuple[PreTrainedModel, PreTrainedTokenizerBase]]:
    """A freshly loaded model, released on exit (it is unusable afterwards)."""
    model, tokenizer = load_model(model_id, revision, device)
    try:
        yield model, tokenizer
    finally:
        release(model)


# first step of every run: picks which examples to scan and which to train on, and saves
# their line numbers and the dataset fingerprint
def _dataset_step(run: _Run) -> dict:
    scan = sample_examples(run.examples, run.profile.measure_cap, SEED)
    train = sample_examples(scan, run.profile.train_cap, SEED)
    return {
        "fingerprint": run.fingerprint,
        "n_total": len(run.examples),
        "scan_lines": [e.line for e in scan],
        "train_lines": [e.line for e in train],
    }


# scan step: counts exact and near-duplicate examples in the whole dataset
def _duplicates_step(run: _Run) -> dict:
    cfg = run.profile.scan
    stats = duplicate_stats(run.examples, cfg.minhash_threshold, cfg.shingle_words, cfg.num_perm)
    return asdict(stats)


# scan step: checks the scanned examples for overlap with the benchmark items, so a gain
# can't just come from test items sitting in the data
def _contamination_step(run: _Run, scan: list[Example]) -> dict:
    """Checks the whole scan sample (up to measure_cap), which contains the train sample."""
    items = [item for b in run.suite.benchmarks for item in run.items[b.name]]
    return asdict(find_contamination(scan, items))


# scan step: loads the model being measured and scores the scanned examples (loss and
# min-k%), plus the calibration texts the exposure check compares against
def _scan_target_step(run: _Run, scan: list[Example]) -> dict:
    cal, reason = _calibration_texts(run)
    seen, unseen = (cal.seen, cal.unseen) if cal else ([], [])
    texts = [e.prompt + "\n" + e.response for e in scan]
    with _loaded(run.req.model_id, run.req.revision, run.device) as (model, tok):
        return {
            "n_params": count_params(model),
            "commit": _loaded_commit(run.req.model_id, run.req.revision),
            "losses": _losses(run, model, tok, scan),
            "scores": _min_k_scores(run, model, tok, texts),
            "calibration": {
                "reason": reason,
                "seen": _min_k_scores(run, model, tok, seen),
                "unseen": _min_k_scores(run, model, tok, unseen),
                "set": _calibration_set(cal),
            },
        }


# describes the calibration texts (source, hash, date, counts) for the saved results
def _calibration_set(cal: CalibrationSet | None) -> dict | None:
    """What the calibration texts were: their hash, fetch date and counts."""
    if cal is None:
        return None
    return {
        "source": CALIBRATION_SOURCE,
        "sha256": calibration_sha256(cal.seen, cal.unseen),
        "fetched_on": cal.fetched_on,
        "n_seen": len(cal.seen),
        "n_unseen": len(cal.unseen),
    }


# scan step, skipped with no reference or under 2 examples: loads the reference model and scores the
# same examples, plus deliberately mismatched pairs for the novelty check
def _scan_reference_step(run: _Run, scan: list[Example]) -> dict:
    mismatched, true_index = mismatched_pairs(scan, run.profile.scan.mismatched_n, seed=SEED)
    ref_id, revision = run.req.reference_id, _reference_revision(run.req)
    with _loaded(ref_id, revision, run.device) as (model, tok):
        return {
            "commit": _loaded_commit(ref_id, revision),
            "losses": _losses(run, model, tok, scan),
            "mismatched_losses": _losses(run, model, tok, mismatched),
            "mismatched_true_index": true_index,  # scan index of each pair's true pair
        }


# run step (not in a scan): scores the untouched model on the benchmarks; the baseline check
# and the deltas use it
def _eval_base_step(run: _Run) -> dict:
    with _loaded(run.req.model_id, run.req.revision, run.device) as (model, tok):
        return _evaluate(run, model, tok)


# run step (not in a scan), done twice (on the user's data and the control set): fine-tunes a
# fresh copy of the model with LoRA, then scores it on the benchmarks
def _finetune_step(run: _Run, examples: list[Example]) -> dict:
    # A fresh target every time: peft wraps the model in place.
    with _loaded(run.req.model_id, run.req.revision, run.device) as (model, tok):
        tuned, stats = finetune_lora(model, tok, examples, run.profile.train, seed=run.seed)
        return {"train": asdict(stats), **_evaluate(run, tuned, tok)}


# run step (not in a scan): loads n Dolly rows, fine-tunes on them like _finetune_step, and also
# saves their line numbers and fingerprint so the control's data can be checked later
def _control_step(run: _Run, n: int) -> dict:
    control = run.control_loader(n, SEED)
    return {
        **_finetune_step(run, control),
        "control_lines": [e.line for e in control],
        "control_fingerprint": fingerprint(control),
    }


# finds the exact Hub commit that was just loaded, so the record pins what was measured;
# used by the target and reference scan steps
def _loaded_commit(model_id: str, revision: str | None) -> str | None:
    """The commit a just-loaded Hub model came from: the HF cache snapshot folder of its
    config.json. None for a local folder or when the cache can't tell.

    (transformers 5 no longer sets `config._commit_hash`; the cache layout is the same
    across versions.)
    """
    try:
        path = try_to_load_from_cache(model_id, "config.json", revision=revision)
    except ValueError:  # not a Hub repo id, e.g. a local folder
        return None
    match = _SNAPSHOT.search(Path(path).as_posix()) if isinstance(path, str) else None
    return match.group(1) if match else None


# fetches the calibration texts for the exposure check, or says why there are none (no
# release date, or the fetch failed); used by the target scan step
def _calibration_texts(run: _Run) -> tuple[CalibrationSet | None, str | None]:
    """(texts, reason); the reason says why there are no calibration texts."""
    if run.req.unseen_after is None:
        return None, NO_RELEASE_DATE
    cfg = run.profile.scan
    try:
        cal = run.calibration_fetcher(
            run.req.unseen_after, cfg.calibration_per_side, run.req.home / "calibration"
        )
    except CalibrationUnavailable as err:
        return None, f"calibration unavailable: {err}"
    return cal, None


# scores each example by its response loss; used by both scan model steps (target and
# reference); a non-finite loss is saved as null
def _losses(run: _Run, model, tok, examples: list[Example]) -> list[float | None]:
    """Response losses; a non-finite one is stored as JSON null (classify excludes it)."""
    losses = response_losses(
        model,
        tok,
        examples,
        max_len=run.profile.train.max_seq_len,
        batch_size=run.profile.scan.batch_size,
    )
    return [v if np.isfinite(v) else None for v in losses]


# min-k% score of each text (a sign the model has seen it); used by the target scan step
# for the data and for both calibration sets
def _min_k_scores(run: _Run, model, tok, texts: list[str]) -> list[float | None]:
    """Min-k% scores. A text too short to score (NaN) is stored as JSON null; numpy
    reads None back as NaN, which assess_exposure drops."""
    cfg = run.profile.scan
    logprobs = token_logprobs(
        model, tok, texts, max_len=cfg.score_max_len, batch_size=cfg.batch_size
    )
    scores = [min_k_score(lp, k=cfg.min_k) for lp in logprobs]
    return [None if np.isnan(s) else s for s in scores]


# runs the multiple-choice benchmarks on a loaded model; used by the base eval step and
# after each fine-tune
def _evaluate(run: _Run, model, tok) -> dict:
    """Per benchmark: each item's predicted letter and correctness, and the number of
    left-truncated prompts."""
    cfg = run.profile.scan
    scores = {
        b.name: score_mcq(
            model,
            tok,
            run.items[b.name],
            run.shots[b.name],
            batch_size=cfg.batch_size,
            max_len=cfg.eval_max_len,
        )
        for b in run.suite.benchmarks
    }
    return {
        "predicted": {name: [LETTERS[p] for p in s.predicted] for name, s in scores.items()},
        "correct": {name: s.correct.tolist() for name, s in scores.items()},
        "n_truncated": {name: s.n_truncated for name, s in scores.items()},
    }


# --- assembly -------------------------------------------------------------------------


# drops the keys starting with "_" (timing, provenance) from a step's output so they are
# not copied into the results
def _public(out: dict) -> dict:
    return {k: v for k, v in out.items() if not k.startswith("_")}


# returns why novelty can't be checked (no reference, or under 2 examples), or None if
# the reference step can run
def _reference_skip(req: RunRequest, scan: list[Example]) -> str | None:
    if req.reference_id is None:
        return NO_REFERENCE
    if len(scan) < 2:
        return TOO_FEW_EXAMPLES
    return None


# compares target and reference losses to sort each example into known, learnable or noise;
# runs in _execute right after the reference step
def _novelty(run: _Run, target: dict, ref: dict) -> NoveltyResult:
    cfg = run.profile.scan
    return classify(
        target["losses"],
        ref["losses"],
        ref["mismatched_losses"],
        [ref["losses"][j] for j in ref["mismatched_true_index"]],
        cfg.known_margin,
        cfg.noise_percentile,
        cfg.novelty_min_reference_below_target,
        cfg.novelty_min_paired_discrimination,
    )


# builds the novelty results shown in the report; also runs when novelty was skipped
def _novelty_summary(run: _Run, novelty: NoveltyResult, scan: list[Example]) -> dict:
    """The novelty record: the result, the reference that produced it, example items."""
    ref = run.req.reference_id
    return {
        **novelty.summary(),
        "reference": None if ref is None else {"id": ref, "revision": run.reference_revision},
        "examples": bucket_examples(novelty.labels, scan),
    }


# judges whether the model has seen text like this before, using the min-k scores from
# the target step; runs in every run after the scan steps
def _exposure(run: _Run, target: dict) -> dict:
    cal = target["calibration"]
    if cal["reason"]:
        result = exposure_inconclusive(cal["reason"])
    else:
        result = assess_exposure(
            target["scores"], cal["seen"], cal["unseen"], min_auc=run.profile.scan.exposure_min_auc
        )
    return {**asdict(result), "calibration_set": cal.get("set")}


# turns saved correct/wrong lists into numpy arrays for the stats code
def _arrays(correct: dict[str, list[bool]], names: list[str]) -> dict[str, np.ndarray]:
    return {n: np.asarray(correct[n], dtype=bool) for n in names}


# checks the untouched model clears chance (by a margin) on the target benchmarks; a run that fails
# stops here (stopped_baseline) rather than spend time training
def _baseline(run: _Run, correct: dict[str, list[bool]]) -> BaselineCheck:
    names = [b.name for b in run.suite.by_group("target")]
    chance = {}
    for name in names:
        items = run.items[name]
        k = Counter(len(item.options) for item in items).most_common(1)[0][0]
        chance[name] = chance_level([item.answer for item in items], k)
    return baseline_check(_arrays(correct, names), chance, run.profile.baseline_margin)


# the last stage of a run, after both fine-tunes (not a cached step): compares base, control and
# tuned accuracy with bootstrap confidence intervals; the main number is tuned versus control
def _impact(run: _Run, base: dict, tuned: dict, control: dict) -> dict:
    n_boot = run.profile.bootstrap_samples
    arms = {"base": base["correct"], "control": control["correct"], "tuned": tuned["correct"]}
    names = {g: [b.name for b in run.suite.by_group(g)] for g in GROUPS}

    # picks one arm's correctness arrays for the benchmarks in one group
    def group(arm: str, g: Group) -> dict[str, np.ndarray]:
        return _arrays(arms[arm], names[g])

    # paired difference in accuracy between two arms, for each group
    def delta(before: str, after: str) -> dict:
        return {
            g: asdict(paired_delta(group(before, g), group(after, g), n_boot, SEED)) for g in GROUPS
        }

    return {
        "accuracy": {
            arm: {g: asdict(group_accuracy(group(arm, g), n_boot, SEED)) for g in GROUPS}
            for arm in arms
        },
        "per_benchmark_accuracy": {
            arm: {n: float(np.mean(c[n]) * 100.0) for n in c} for arm, c in arms.items()
        },
        "delta_data_specific": delta("control", "tuned"),
        "delta_raw": delta("base", "tuned"),
        "delta_control": delta("base", "control"),
        "train": {"tuned": tuned["train"], "control": control["train"]},
    }


# records how the evals were scored (protocol, shots, truncation) for the record;
# None for a scan, which never evaluates
def _evaluation(run: _Run) -> dict | None:
    """How the eval steps scored: protocol, shot item IDs and truncation; None for a scan."""
    base = run.outputs.get("eval_base")
    if base is None:
        return None
    return {
        "protocol": PROTOCOL,
        "n_shots": N_SHOTS,
        "max_len": run.profile.scan.eval_max_len,
        "shots": {
            b.name: {
                "split": b.shot_split or b.split,
                "item_ids": [s.item_id for s in run.shots[b.name]],
            }
            for b in run.suite.benchmarks
        },
        "n_truncated": base["n_truncated"],
    }


# lists the time each step took and where it ran (None for a step saved without that), and
# totals the training tokens and FLOPs, for the record
def _compute(run: _Run) -> dict:
    trained = [out["train"] for out in run.outputs.values() if "train" in out]
    return {
        "steps": {
            name: {
                "wall_seconds": out["_wall_seconds"],
                **{k: out.get("_provenance", {}).get(k) for k in PROVENANCE_KEYS},
            }
            for name, out in run.outputs.items()
        },
        "tokens_trained_total": sum(t["tokens_trained"] for t in trained),
        "est_flops_total": sum(t["est_flops"] for t in trained),
    }


# says which Dolly rows the control arm trained on, for the record; None if the run has no control
# step. The fingerprint is None when an older dvx saved the control step without it.
def _control_record(run: _Run) -> dict | None:
    out = run.outputs.get(f"control_s{run.seed}")
    if out is None:
        return None
    return {
        "id": DOLLY_ID,
        "revision": DOLLY_REVISION,
        "seed": SEED,
        "n": out["train"]["n_examples"],
        "fingerprint": out.get("control_fingerprint"),
    }


# last call of every run: builds the RunRecord, writes the report, adds it to the corpus
# and saves record.json last, so a half-finished run is never counted as done
def _finish(run: _Run, status: str, results: dict, ds: dict, target: dict) -> RunRecord:
    req = run.req
    record = RunRecord(
        schema_version=SCHEMA_VERSION,
        run_id=run.run_id,
        created_at=run.created_at,
        status=status,
        engine_version=dvx.__version__,
        profile=run.profile.name,
        domain=req.domain,
        suite_version=run.suite.version,
        env=env_info(run.device),
        dataset={
            "name": req.data_path.name,  # no absolute path: request.json keeps that
            "fingerprint": ds["fingerprint"],
            "n_total": ds["n_total"],
            "n_scanned": len(ds["scan_lines"]),
            "n_trained": len(ds["train_lines"]) if status == "complete" else None,
            "declared_type": req.declared_type,
            "declared_date_range": _date_range(req),
            "control": _control_record(run),
        },
        model={
            "id": req.model_id,
            "revision": req.revision,
            "params": target["n_params"],
            "family": model_info(req.model_id).family,
            "pretrain_tokens": model_info(req.model_id).pretrain_tokens,
            "reference_id": req.reference_id,
            "reference_revision": run.reference_revision,
            "unseen_after": req.unseen_after.isoformat() if req.unseen_after else None,
        },
        seeds=list(run.profile.seeds),
        config=asdict(run.profile),
        results=results,
        compute=_compute(run),
        evaluation=_evaluation(run),
    )
    (run.dir / "report.md").write_text(render_report(asdict(record)), encoding="utf-8")
    corpus = req.home / "corpus.jsonl"
    # A resumed run may have stopped after this append but before record.json was saved.
    if all(row.get("run_id") != run.run_id for row in read_corpus(corpus)):
        append_to_corpus(record, corpus)
    save_record(record, run.dir)  # last: record.json marks the run finished
    return record
