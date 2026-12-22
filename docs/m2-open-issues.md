# Open issues for Milestone 2

Five known issues in duplicate counting and training-example truncation. Emil found them while reading the Milestone 1 code on 2026-11-03. All five were reproduced again on `main` at `c47de1f` on 2026-12-22.

They were left out of the [pre-M2 cleanup](superpowers/specs/2026-12-08-pre-m2-cleanup-design.md) because fixing them can change the numbers dvx reports. Whether and how to fix each one is for M2's design to decide. The numbers below match the issue numbers used in that spec; #6 to #11 were fixed or dropped there.

| # | Severity | Where | Issue |
|---|---|---|---|
| 1 | Medium | `duplicate_stats` | Near-duplicate matches are never verified |
| 2 | Medium | `encode_sft` | Up to 25% of the token window goes unused |
| 3 | Low | `_minhash` | Texts under 5 words can't be near-duplicates |
| 4 | Low | `duplicate_stats` | The prompt/response boundary is lost |
| 5 | Low | `duplicate_stats` | The system prompt is ignored |

`duplicate_stats` and `_minhash` are in `src/dvx/scan/duplicates.py`. `encode_sft` is in `src/dvx/prompting.py`.

## 1. Near-duplicate matches are never verified

`threshold=0.8` reads like a cutoff, but `MinHashLSH` only returns candidates, and nothing checks their actual similarity afterwards. With the defaults (`num_perm=128`), datasketch uses 9 bands of 13 rows. The chance that a pair is flagged then rises gradually with its true Jaccard similarity `s`, as `1 - (1 - s^13)^9`:

| True similarity | Chance of being flagged |
|---|---|
| 0.70 | 8% |
| 0.75 | 20% |
| 0.80 | 40% |
| 0.85 | 69% |
| 0.875 | 82% |
| 0.90 | 93% |
| 0.95 | ~100% |

**Evidence:** of 500 random 19-word pairs that differ only in the last word (similarity 0.875), 409 were flagged and 91 were missed.

**Impact:** some pairs at or above 0.8 are missed, and some below it are counted. The seed is fixed, so a given pair gets the same result on every run.

**Suggested fix:** use LSH only to find candidates, then compute the exact Jaccard similarity of their shingle sets and count pairs at or above `threshold`. Verification removes false matches but can't recover missed ones, so LSH also needs to favour recall, through `weights=` or a lower candidate threshold.

## 2. Up to 25% of the token window goes unused

When an example is too long, `encode_sft` caps the response at `max_len - max_len // 4`, even if the prompt is short and doesn't need the remaining space.

**Evidence:** with `max_len=512`, a 10-token prompt and a 1,000-token response give 394 tokens: 10 for the prompt and 384 for the response, including EOS. The other 118 slots are unused while response tokens are discarded.

**Impact:** datasets with long responses are trained on less of their content than would fit.

**Suggested fix:** `cap = max(max_len - max_len // 4, max_len - len(prompt))`, so the cap only applies when the prompt competes for space. Add a test with a short prompt and a long response.

## 3. Texts under 5 words can't be near-duplicates

A text shorter than `shingle_words` (5) becomes one shingle holding the whole text. Two such texts match only if they are identical, and the exact-duplicate check has already caught those. Texts just over 5 words have so few shingles that one changed word removes most of the overlap.

**Evidence:** `Capital of France?` / `Paris` and `Capital of France?` / `Paris.` are not counted as near-duplicates.

**Impact:** near-duplicates are undercounted in datasets of short Q&A pairs.

**Suggested fix:** use character n-grams for short texts, or say in the report that near-duplicate detection doesn't cover them.

## 4. The prompt/response boundary is lost

The compared text is `prompt + "\n" + response`, but `normalize_text` collapses all whitespace, so the newline becomes a plain space.

**Evidence:** prompt `a b` with response `c`, and prompt `a` with response `b c`, count as exact duplicates.

**Impact:** unlikely to matter on real data.

**Suggested fix:** compare the normalized prompt and response as a pair.

## 5. The system prompt is ignored

Only the prompt and response are compared, so rows that differ only in their system prompt count as exact duplicates. `fingerprint` does include the system prompt, so the two disagree on what makes rows different.

**Evidence:** two rows with the same prompt and response but system prompts `sys1` and `sys2` count as one exact duplicate, while their fingerprints differ.

**Impact:** this may be the right behaviour, since the content is the same.

**Decision needed:** choose whether the system prompt counts, then document the choice in `duplicate_stats`.
