"""Unified candidate-ad parser for canonical ``item_info_str`` blocks."""

import logging
import re
from typing import Dict, List, Tuple
import warnings

from ..constants import Ad

logger = logging.getLogger("ad_bench.item_info")

# Canonical candidate block format:
#   {ad_id,category,title,"description",price,bid}
# Title uses a non-greedy match up to `,"` so titles containing commas (e.g.
# chemical reagent names) or empty titles (`,,""`) are parsed without loss,
# while forbidding braces so a malformed block cannot swallow the next block.
_ITEM_INFO_PATTERN = re.compile(
    r'\{([^,{}\s]+),([^,{}]*),([^{}]*?),\\?"(.*?)\\?",([^,{}]+),([^,{}]+)\}',
    re.DOTALL,
)
_AD_BLOCK_START_PATTERN = re.compile(r"\{ad")


def parse_item_info(item_info_str: str, source: str = "") -> Tuple[List[Ad], List[float]]:
    """Parse canonical ``item_info_str`` into ``(candidate_ads, bids)``.

    Emits a warning if fewer ads are parsed than ``{ad`` block starts in the
    input string, so silently dropped candidate ads are surfaced immediately.
    """
    ads: List[Ad] = []
    bids: List[float] = []
    if not item_info_str or not isinstance(item_info_str, str):
        return ads, bids

    for ad_id, category, title, description, price_str, bid_str in _ITEM_INFO_PATTERN.findall(
        item_info_str
    ):
        clean_desc = description.replace('\\"', "").replace("\\\\", "").strip()
        try:
            price = float(price_str.strip())
            bid = float(bid_str.strip())
        except (ValueError, TypeError):
            continue
        ads.append(
            Ad(
                ad_id=ad_id.strip(),
                category=category.strip(),
                title=title.strip(),
                description=clean_desc,
                price=price,
                bid=bid,
            )
        )
        bids.append(bid)

    expected_blocks = len(_AD_BLOCK_START_PATTERN.findall(item_info_str))
    if expected_blocks > len(ads):
        loc = f" ({source})" if source else ""
        msg = (
            f"parse_item_info{loc}: parsed {len(ads)} ads from {expected_blocks} "
            f"'{{ad' blocks; {expected_blocks - len(ads)} candidate block(s) could not be parsed."
        )
        logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)

    return ads, bids


def parse_candidate_map(item_info_str: str, source: str = "") -> Dict[str, Dict[str, object]]:
    """Parse ``item_info_str`` into ``{ad_id: {'title': str, 'price': float}}`` for validation."""
    ads, _ = parse_item_info(item_info_str, source=source)
    return {ad.ad_id: {"title": ad.title, "price": ad.price} for ad in ads}
