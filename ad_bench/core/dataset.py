"""
Dataset module for loading standardized JSONL splits (train, efficiency test, and fixed property test).
"""

import hashlib
import json
import re
from collections import defaultdict
from typing import Dict, List, Tuple

from ..constants import Ad, PropertyCase, Query, Sample, UserProfile
from .item_info import parse_item_info

_IDENTITY_PATTERN = re.compile(r"## 身份信息[：:]?\s*\n(.*?)(?=\n## )", re.DOTALL)
_CONSUMPTION_PATTERN = re.compile(r"消费等级[^：:]*[：:]\s*(\S+)")
_KEYWORDS_PATTERN = re.compile(r"## 近期搜索关键词：[\s\S]*")

_REQUIRED_PROPERTY_FIELDS = (
    "case_id",
    "perturbation_idx",
    "target_ad_id",
    "original_bid",
    "perturbed_bid",
    "is_original_bid",
)


class DatasetModule:
    def __init__(self):
        self.train_set: List[Sample] = []
        self.test_set: List[Sample] = []

    def load_dataset(self, data_path: str) -> List[Sample]:
        """Load a standard JSONL split (e.g., data/train.jsonl or data/test_efficiency.jsonl)."""
        return [
            self._parse_record(row, source=f"{data_path}:{line_no}")
            for line_no, row in enumerate(self._read_jsonl_rows(data_path), start=1)
        ]

    def load_property_dataset(self, data_path: str) -> List[PropertyCase]:
        """Load fixed property-validation cases from a flat JSONL file (e.g., data/test_property.jsonl)."""
        rows = self._read_jsonl_rows(data_path)
        if not rows:
            raise ValueError(f"Property dataset is empty: {data_path}")

        grouped: Dict[int, List[Tuple[int, dict, Sample]]] = defaultdict(list)
        for line_no, row in enumerate(rows, start=1):
            missing = [k for k in _REQUIRED_PROPERTY_FIELDS if k not in row]
            if missing:
                raise ValueError(
                    f"Property dataset {data_path} line {line_no} is missing required fields: {missing}"
                )
            case_id = int(row["case_id"])
            p_idx = int(row["perturbation_idx"])
            sample = self._parse_record(row, source=f"{data_path}:{line_no}")
            grouped[case_id].append((p_idx, row, sample))

        cases: List[PropertyCase] = []
        for case_id in sorted(grouped.keys()):
            entries = sorted(grouped[case_id], key=lambda item: item[0])
            first_row = entries[0][1]
            target_ad_id = str(first_row["target_ad_id"])
            original_bid = float(first_row["original_bid"])

            perturbed_samples: List[Sample] = []
            original_indices: List[int] = []
            target_ad_idx = None

            for seq_idx, (_, row, sample) in enumerate(entries):
                if str(row["target_ad_id"]) != target_ad_id:
                    raise ValueError(f"case {case_id}: inconsistent target_ad_id within case")
                if float(row["original_bid"]) != original_bid:
                    raise ValueError(f"case {case_id}: inconsistent original_bid within case")

                ad_idx = next(
                    (i for i, ad in enumerate(sample.candidate_ads) if ad.ad_id == target_ad_id),
                    None,
                )
                if ad_idx is None:
                    raise ValueError(f"case {case_id}: target_ad_id '{target_ad_id}' not found in candidate_ads")
                if target_ad_idx is None:
                    target_ad_idx = ad_idx
                elif target_ad_idx != ad_idx:
                    raise ValueError(f"case {case_id}: target_ad_id position changed across perturbations")

                expected_bid = float(row["perturbed_bid"])
                actual_bid = sample.bids[target_ad_idx]
                if abs(actual_bid - expected_bid) > 1e-6:
                    raise ValueError(
                        f"case {case_id} perturbation {seq_idx}: item_info_str bid {actual_bid} != perturbed_bid {expected_bid}"
                    )

                if bool(row["is_original_bid"]):
                    original_indices.append(seq_idx)
                perturbed_samples.append(sample)

            if len(original_indices) != 1:
                raise ValueError(
                    f"case {case_id}: expected exactly 1 row with is_original_bid=True, found {len(original_indices)}"
                )
            original_idx = original_indices[0]
            cases.append(
                PropertyCase(
                    case_id=case_id,
                    target_ad_id=target_ad_id,
                    target_ad_idx=target_ad_idx,
                    original_bid=original_bid,
                    original_idx=original_idx,
                    original_sample=perturbed_samples[original_idx],
                    perturbed_samples=perturbed_samples,
                )
            )

        return cases

    @staticmethod
    def _read_jsonl_rows(data_path: str) -> List[dict]:
        """Read a JSONL file into a list of dicts (blank lines skipped)."""
        rows: List[dict] = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def _parse_record(self, row: dict, source: str = "") -> Sample:
        """Parse a single JSONL record into a Sample."""
        user_id = str(row.get("user_id_mock", ""))
        full_profile = str(row.get("user_profile", ""))

        interests = row.get("user_interests")
        if interests is None:
            profile_json = row.get("user_profile_json", {})
            if isinstance(profile_json, str):
                profile_json = json.loads(profile_json)
            interests = profile_json.get("个人兴趣", "") if isinstance(profile_json, dict) else ""
        if isinstance(interests, list):
            interests = ", ".join(str(item) for item in interests)
        interests = str(interests)

        question = str(row.get("question", ""))
        item_info_str = str(row.get("item_info_str", ""))

        user_profile = UserProfile(
            user_id=user_id,
            identity_info=self._extract_identity_info(full_profile),
            interests=interests,
            consumption_level=self._extract_consumption_level(full_profile),
            full_profile=full_profile,
        )

        question_hash = hashlib.md5(question.encode("utf-8")).hexdigest()[:8]
        query = Query(query_id=f"q_{user_id}_{question_hash}", content=question)

        ads, bids = self._parse_item_info(item_info_str, source=source)
        profile_without_keywords = _KEYWORDS_PATTERN.sub("", full_profile)

        return Sample(
            user_profile=user_profile,
            query=query,
            candidate_ads=ads,
            bids=bids,
            item_info_str=item_info_str,
            profile_without_keywords=profile_without_keywords,
        )

    @staticmethod
    def _extract_identity_info(profile_text: str) -> str:
        match = _IDENTITY_PATTERN.search(profile_text)
        if match:
            return match.group(1).strip()
        return profile_text.split("## 近期搜索关键词")[0].strip()

    @staticmethod
    def _extract_consumption_level(profile_text: str) -> str:
        match = _CONSUMPTION_PATTERN.search(profile_text)
        return match.group(1).strip() if match else "中等"

    @staticmethod
    def _parse_item_info(item_info_str: str, source: str = "") -> Tuple[List[Ad], List[float]]:
        """Parse canonical item_info_str blocks: {ad_id, category, title, "description", price, bid}."""
        return parse_item_info(item_info_str, source=source)
