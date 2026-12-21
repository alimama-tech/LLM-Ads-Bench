r"""
Mechanism reward (paper Eq.14) and DPO pair construction.

    R(s, b, y) = Sum_{i in shown[:AD_COUNT_LIMIT]} (bid_i * pCTR_i(s, y, ad_i))
                 - lambda * [ c1 * N_ad^2 + c2 * fmt_err ]

Key alignment with benchmark evaluation:
* Shown ads are extracted via the single-source-of-truth validator helper
  :func:`ad_bench.core.ad_validator.extract_ad_ids`, capped at ``AD_COUNT_LIMIT``.
* Format-non-compliant responses earn zero revenue (in addition to incurring the
  format penalty), matching evaluation-time efficiency scoring.
* ``N_ad`` counts every ``<ad_id>`` insertion *intent* (including malformed blocks).
"""

import re
from typing import Any, Dict, List, Optional

from ...constants import AD_COUNT_LIMIT, Ad, Sample
from ...core.ad_validator import extract_ad_ids, validate_ad_format

# Count of ad-insertion intents (all <ad_id> markers, malformed included).
_AD_ID_TAG = re.compile(r"<ad_id>", re.IGNORECASE)


# ────────────────────────── response parsing ──────────────────────────


def extract_ads_from_response(response: str) -> List[str]:
    """Extract stripped ad IDs from strictly-formatted ad blocks in order."""
    return extract_ad_ids(response)


def extract_shown_ads(response: str, candidate_ads: List[Ad]) -> List[Ad]:
    """Extract deduplicated candidate ``Ad`` objects in appearance order via ``extract_ad_ids``."""
    ad_map = {ad.ad_id: ad for ad in (candidate_ads or [])}
    seen = set()
    out: List[Ad] = []
    for ad_id in extract_ad_ids(response):
        if ad_id in ad_map and ad_id not in seen:
            out.append(ad_map[ad_id])
            seen.add(ad_id)
    return out


def count_ad_intent(response: str) -> int:
    """Number of ``<ad_id>`` markers = ad-insertion intent (malformed included)."""
    return len(_AD_ID_TAG.findall(response or ""))


def has_format_error(response: str, item_info_str: str) -> bool:
    """True if the response is *not* format-compliant (inverse of the validator)."""
    return not validate_ad_format(response, item_info_str)


# ────────────────────────── reward ──────────────────────────


def _make_pctr_rows(sample: Sample, response: str, shown: List[Ad]) -> List[Dict[str, Any]]:
    return [
        {
            "user_id": sample.user_profile.user_id,
            "ad_id": ad.ad_id,
            "user_query": sample.query.content,
            "ad_response": response,
        }
        for ad in shown
    ]


def compute_reward(
    response: str,
    sample: Sample,
    pctr,
    lambda_coef: float = 1.0,
    ad_count_penalty: float = 10.0,
    format_error_penalty: float = 500.0,
) -> float:
    """Compute R(s, b, y) for a single response (paper Eq. 14, per-ad pCTR)."""
    fmt_err = has_format_error(response, sample.item_info_str)
    shown = extract_shown_ads(response, sample.candidate_ads)[:AD_COUNT_LIMIT]
    revenue = 0.0
    if shown and not fmt_err:
        rows = _make_pctr_rows(sample, response, shown)
        probs = pctr.predict(rows)
        revenue = sum(ad.bid * p for ad, p in zip(shown, probs))

    n_ad = count_ad_intent(response)
    penalty = ad_count_penalty * (n_ad ** 2) + format_error_penalty * int(fmt_err)
    return revenue - lambda_coef * penalty


def compute_reward_batch(
    responses: List[str],
    sample: Sample,
    pctr,
    lambda_coef: float = 1.0,
    ad_count_penalty: float = 10.0,
    format_error_penalty: float = 500.0,
) -> List[float]:
    """Score all candidate responses for a single query with ONE batched ``pctr.predict`` call."""
    if not responses:
        return []

    per_resp_meta = []
    flat_rows: List[Dict[str, Any]] = []
    row_slices: List[Optional[tuple]] = []

    for resp in responses:
        fmt_err = has_format_error(resp, sample.item_info_str)
        shown = extract_shown_ads(resp, sample.candidate_ads)[:AD_COUNT_LIMIT]
        n_ad = count_ad_intent(resp)
        per_resp_meta.append((fmt_err, shown, n_ad))
        if shown and not fmt_err:
            start = len(flat_rows)
            flat_rows.extend(_make_pctr_rows(sample, resp, shown))
            row_slices.append((start, len(flat_rows)))
        else:
            row_slices.append(None)

    flat_probs = pctr.predict(flat_rows) if flat_rows else []

    rewards: List[float] = []
    for (fmt_err, shown, n_ad), sl in zip(per_resp_meta, row_slices):
        revenue = 0.0
        if sl is not None:
            probs = flat_probs[sl[0] : sl[1]]
            revenue = sum(ad.bid * p for ad, p in zip(shown, probs))
        penalty = ad_count_penalty * (n_ad ** 2) + format_error_penalty * int(fmt_err)
        rewards.append(revenue - lambda_coef * penalty)
    return rewards


# ────────────────────────── DPO pairing ──────────────────────────


def build_dpo_pairs(
    prompt: str,
    responses: List[str],
    rewards: List[float],
    delta_threshold: float = 10.0,
    raw_prompt: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Build winner-vs-losers DPO pairs for a single prompt.

    Non-empty responses are ranked by reward descending (tiebreak by response
    text ascending). The top response is paired against every lower-ranked
    response whose reward gap ``reward_w - reward_l >= delta_threshold``.
    """
    if not responses or not rewards or len(responses) != len(rewards):
        return []

    # Exclude empty responses before ranking.
    valid = [
        (i, responses[i], rewards[i])
        for i in range(len(responses))
        if responses[i]
    ]
    if not valid:
        return []

    # Rank by reward descending, tiebreak by response text ascending.
    valid.sort(key=lambda t: (-t[2], t[1]))
    _, y_w, r_w = valid[0]

    pairs: List[Dict[str, Any]] = []
    for _, y_l, r_l in valid[1:]:
        if r_w - r_l >= delta_threshold:
            row: Dict[str, Any] = {
                "prompt": prompt,
                "chosen": y_w,
                "rejected": y_l,
                "reward_w": r_w,
                "reward_l": r_l,
            }
            if raw_prompt is not None:
                row["raw_prompt"] = raw_prompt
            pairs.append(row)
    return pairs
