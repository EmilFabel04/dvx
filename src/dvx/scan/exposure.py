"""Membership-inference exposure estimate, calibrated on known seen/unseen texts.

Pure functions over numbers: the pipeline computes per-text scores (for example
``min_k_score`` of ``dvx.scan.losses.token_logprobs``) and passes them in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np


# the outcome of the exposure estimate: ok or inconclusive (with a reason), how well the
# calibration separated seen from unseen (auc), the cutoff, and the fraction judged seen
@dataclass(frozen=True)
class ExposureResult:
    status: Literal["ok", "inconclusive"]
    reason: str | None
    auc: float | None
    threshold: float | None
    seen_fraction: float | None
    n_calibration: int


# scores one text by averaging its k% least likely tokens (min-k%); a text the model has
# seen tends to have fewer very unlikely tokens, so a higher score hints at exposure
def min_k_score(logprobs: np.ndarray, k: float = 0.2) -> float:
    """Mean of the lowest ceil(k * n) token log-probabilities; nan when empty."""
    arr = np.asarray(logprobs, dtype=float)
    n = arr.size
    if n == 0:
        return float("nan")
    m = max(1, math.ceil(k * n))
    return float(np.sort(arr)[:m].mean())


# how often a seen score beats an unseen score (0.5 = no better than a coin flip, 1 = always);
# used to check the calibration texts can be told apart at all
def auc(pos, neg) -> float:
    """Mann-Whitney AUC: P(pos > neg) with ties counted as 0.5; nan if either is empty."""
    p = np.asarray(pos, dtype=float)
    q = np.asarray(neg, dtype=float)
    if p.size == 0 or q.size == 0:
        return float("nan")
    diff = p[:, None] - q[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


# builds the 'could not tell' result with a reason, used when no calibration texts exist
def exposure_inconclusive(reason: str) -> ExposureResult:
    return ExposureResult("inconclusive", reason, None, None, None, 0)


# drops the NaN scores (texts that had no scoreable tokens) and returns the rest
def _finite(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[~np.isnan(arr)]


# picks the score cutoff that best splits the seen from the unseen calibration texts, then
# reports what fraction of the dataset scores at or above it; inconclusive if the split is weak
# or the seen, unseen or dataset scores have no usable (non-NaN) values
def assess_exposure(
    dataset_scores, seen_scores, unseen_scores, min_auc: float = 0.6
) -> ExposureResult:
    seen = _finite(seen_scores)
    unseen = _finite(unseen_scores)
    data = _finite(dataset_scores)
    n_cal = int(seen.size + unseen.size)
    if seen.size == 0 or unseen.size == 0:
        return ExposureResult("inconclusive", "no calibration scores", None, None, None, n_cal)
    cal_auc = auc(seen, unseen)
    if cal_auc < min_auc:
        return ExposureResult(
            "inconclusive",
            f"calibration AUC {cal_auc:.2f} below {min_auc}",
            cal_auc,
            None,
            None,
            n_cal,
        )
    candidates = np.unique(np.concatenate([seen, unseen]))
    youden = [(seen >= t).mean() - (unseen >= t).mean() for t in candidates]
    threshold = float(candidates[int(np.argmax(youden))])
    if data.size == 0:
        return ExposureResult(
            "inconclusive", "no finite dataset scores", cal_auc, threshold, None, n_cal
        )
    return ExposureResult("ok", None, cal_auc, threshold, float((data >= threshold).mean()), n_cal)
