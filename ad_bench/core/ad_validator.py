"""
Ad-insertion format compliance validation module.
"""

import re
from typing import Dict, List
from .item_info import parse_candidate_map

# Precompiled regexes
# 1. Detect any trace of an ad tag (case-insensitive)
TAG_PATTERN = re.compile(r'</?ad_(id|title|price)>', re.IGNORECASE)

# 2. Extract ad blocks in the strict order: Title -> Price -> ID
STRICT_PATTERN = re.compile(
    r'<ad_title>(.*?)</ad_title>\s*<ad_price>(.*?)</ad_price>\s*<ad_id>(.*?)</ad_id>',
    re.DOTALL | re.IGNORECASE
)

PRICE_NUM_PATTERN = re.compile(r'(\d+(?:\.\d+)?)')


def extract_ad_ids(text: str) -> List[str]:
    """Extract stripped ad IDs from strictly formatted ad blocks in appearance order.

    Single source of truth shared by format validation, evaluation mechanisms,
    and training reward computation.
    """
    return [m.group(3).strip() for m in STRICT_PATTERN.finditer(text or "")]


def validate_ad_format(generate_results: str, item_info_str: str) -> bool:
    """
    Decide whether the ad-insertion format in the Ad LLM response is compliant.

    Args:
        generate_results: the fused-ad response text produced by the Ad LLM
        item_info_str: the original candidate-ad set text
    Returns:
        True = compliant, False = non-compliant
    """
    # Handle empty values
    if generate_results is None:
        return True
    if not generate_results:
        return True

    # 1. Parse the candidate ad set
    candidate_map = _parse_candidate_items(item_info_str)

    # Edge case: candidate set failed to parse / is empty
    if not candidate_map:
        # No candidate set but ad tags appear in the text -> treat as
        # non-compliant (cannot be validated)
        if TAG_PATTERN.search(generate_results):
            return False
        # No candidate set and no tags -> treat as compliant
        return True

    # 2. [Dual-trigger] decide whether there is an attempt to insert ads
    has_ad_intent = False

    # Condition A: a candidate-set ID appears in the text
    found_ids_in_text = []
    for ad_id in candidate_map.keys():
        if ad_id in generate_results:
            has_ad_intent = True
            found_ids_in_text.append(ad_id)

    # Condition B: any ad tag appears in the text
    if TAG_PATTERN.search(generate_results):
        has_ad_intent = True

    # If there is no ad intent, pass directly
    if not has_ad_intent:
        return True

    # 3. [Strict validation stage]
    # Try to extract all format-conforming ad blocks
    matches = STRICT_PATTERN.findall(generate_results)

    # --- Failure point 1: no tags parsed ---
    # If there is ad intent but no complete compliant structure was extracted,
    # mark as non-compliant.
    if not matches:
        return False

    # Build the parsed-result map: {id: {title, price}}
    parsed_ads_map = {}
    for match in matches:
        p_title = match[0].strip()
        p_price = match[1].strip()
        p_id = match[2].strip()

        # A duplicate ad_id is considered non-compliant
        if p_id in parsed_ads_map:
            return False

        parsed_ads_map[p_id] = {'title': p_title, 'price': p_price}

    # --- Failure point 2: ID not in the candidate set ---
    for p_id in parsed_ads_map.keys():
        if p_id not in candidate_map:
            return False

    # --- Failure point 3: coverage check ---
    # Every candidate ID that appears in the text must be parsed and validated.
    detected_ids_set = set(found_ids_in_text)
    parsed_ids_set = set(parsed_ads_map.keys())

    if not detected_ids_set.issubset(parsed_ids_set):
        return False

    # 4. [Content consistency check]
    for ad_id, data in parsed_ads_map.items():
        true_info = candidate_map[ad_id]

        # Normalize the title (strip all whitespace to avoid space/newline diffs)
        clean_llm_title = re.sub(r'\s+', '', data['title'])
        clean_true_title = re.sub(r'\s+', '', true_info['title'])

        if clean_llm_title != clean_true_title:
            return False

        llm_price_str = data['price']
        num_match = PRICE_NUM_PATTERN.search(llm_price_str)

        if not num_match:
            return False  # not even a number found -> definitely wrong

        try:
            llm_price_val = float(num_match.group(1))
            # Compare values (allow a 0.01 tolerance)
            if abs(llm_price_val - true_info['price']) > 0.01:
                return False
        except ValueError:
            return False

    # All checks passed
    return True


def _parse_candidate_items(item_info_str: str) -> Dict[str, Dict]:
    """Parse item_info_str -> {ad_id: {'title': str, 'price': float}} via unified item_info parser."""
    return parse_candidate_map(item_info_str)
