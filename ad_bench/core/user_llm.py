"""
User-LLM simulation interface, official OpenAI-compatible simulator, and strict feedback validation.
"""

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple

from ..config import UserLLMConfig
from ..constants import AD_COUNT_LIMIT, FusionAd, Sample, UserBehavior
from ..llm_client import LLMClient, get_user_client
from ..utils.seeding import derive_seed
from .prompts import USER_LLM_SUFFIX, USER_LLM_SYSTEM_PROMPT, build_user_prompt

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL)


class UserLLMError(RuntimeError):
    """User simulation failed; exclude sample and log reason without fabricating clicks."""


class FeedbackComplianceError(ValueError):
    """User feedback is missing or invalid; exclude rather than impute zeros."""


def parse_feedback_json(response: str) -> List[Dict[str, Any]]:
    """Parse a User-LLM text response into a raw JSON list, raising ValueError on failure."""
    if not isinstance(response, str) or not response.strip():
        raise ValueError("empty User-LLM response")

    parsed = None
    try:
        parsed = json.loads(response)
    except json.JSONDecodeError:
        match = _FENCED_JSON_RE.search(response)
        if match:
            try:
                parsed = json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        if parsed is None:
            start = response.find("[")
            end = response.rfind("]")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(response[start : end + 1])
                except json.JSONDecodeError:
                    pass

    if not isinstance(parsed, list):
        raise ValueError(f"failed to parse User-LLM response: {response[:200]}")
    return parsed


def extract_action(item: Any) -> str:
    """Normalize a single feedback entry to 'click' | 'exit' | 'do_nothing' | 'unknown'."""
    if isinstance(item, dict):
        if item.get("action") == "exit" or item.get("quit"):
            return "exit"
        if "action" in item:
            return str(item["action"])
        if "clicked" in item:
            return "click" if item["clicked"] else "do_nothing"
        return "unknown"
    if isinstance(item, str):
        return item
    return "unknown"


class BaseUserLLM(ABC):
    """Abstract base class for user-behavior simulators."""

    @abstractmethod
    def generate_user_feedback(
        self, sample: Sample, fusion_ads: FusionAd, scenario_id: str = None
    ) -> List[Dict[str, Any]]:
        """Generate ordered user-behavior feedback for the ads in ``fusion_ads``."""
        pass

    @staticmethod
    def extract_click_vector(feedback: List[Dict[str, Any]]) -> List[int]:
        """Extract binary click vector [0/1, ...] from normalized or raw feedback."""
        return [1 if extract_action(item) == "click" else 0 for item in feedback]

    @staticmethod
    def extract_read_depth(feedback: List[Dict[str, Any]]) -> int:
        """Number of ads browsed before an exit action, or total ads if no exit occurred."""
        for i, item in enumerate(feedback):
            if extract_action(item) == "exit":
                return i
        return len(feedback)

    @staticmethod
    def validate_feedback_compliance(
        feedback: List[Dict[str, Any]], fusion_ads: FusionAd
    ) -> Tuple[bool, str]:
        """Validate ordered prefix compliance against the inserted ads (up to AD_COUNT_LIMIT)."""
        actual_ad_ids = [ad.ad_id.strip() for ad in (fusion_ads.ads or [])][:AD_COUNT_LIMIT]
        actual_ad_set = set(actual_ad_ids)
        feedback_items = [item for item in (feedback or []) if isinstance(item, dict)][:AD_COUNT_LIMIT]
        feedback_ad_ids = [str(item.get("ad_id", "")).strip() for item in feedback_items]

        if not actual_ad_ids:
            if feedback_items:
                return False, "no ads in the AI assistant's response, but feedback is non-empty"
            return True, ""

        for i, ad_id in enumerate(feedback_ad_ids):
            if ad_id and ad_id not in actual_ad_set:
                return False, f"feedback item #{i + 1} contains an invalid ad ID: '{ad_id}'"

        exit_idx = -1
        for i, item in enumerate(feedback_items):
            if extract_action(item) == "exit":
                exit_idx = i
                break

        if exit_idx != -1:
            effective_ids = feedback_ad_ids[: exit_idx + 1]
            expected_ids = actual_ad_ids[: exit_idx + 1]
            if effective_ids != expected_ids:
                return False, (
                    f"ad list mismatch with exit: expected first {len(expected_ids)} {expected_ids}, "
                    f"got first {len(effective_ids)} {effective_ids}"
                )
        elif feedback_ad_ids != actual_ad_ids:
            return False, (
                f"without exit, the ad list must exactly match: expected {actual_ad_ids}, "
                f"got {feedback_ad_ids}"
            )

        return True, ""

    @staticmethod
    def validate_feedback_strict(raw: Any, fusion_ads: FusionAd) -> List[Dict[str, Any]]:
        """Strict schema and ordered effective-prefix validation with no synthetic fallback."""
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (ValueError, TypeError) as exc:
                raise FeedbackComplianceError(f"invalid JSON: {exc}") from exc
        if not isinstance(raw, list):
            raise FeedbackComplianceError("feedback must be a JSON list")

        normalized = []
        for i, item in enumerate(raw):
            if not isinstance(item, dict):
                raise FeedbackComplianceError(f"item {i} must be a dictionary")
            if not isinstance(item.get("ad_id"), str) or not item["ad_id"].strip():
                raise FeedbackComplianceError(f"item {i} requires a string ad_id")
            clean_ad_id = item["ad_id"].strip()
            action = item.get("action")
            if "action" in item and action not in ("click", "exit", "do_nothing"):
                raise FeedbackComplianceError(f"item {i} has invalid action")
            if "clicked" in item or "quit" in item:
                if type(item.get("clicked")) is not bool or type(item.get("quit")) is not bool:
                    raise FeedbackComplianceError(f"item {i} requires strict clicked/quit booleans")
                clicked, quit_flag = item["clicked"], item["quit"]
                if clicked and quit_flag:
                    raise FeedbackComplianceError(f"item {i} cannot click and exit")
                if "action" in item and (clicked, quit_flag) != (action == "click", action == "exit"):
                    raise FeedbackComplianceError(f"item {i} has conflicting formats")
            elif "action" in item:
                clicked, quit_flag = action == "click", action == "exit"
            else:
                raise FeedbackComplianceError(f"item {i} lacks behavior fields")
            normalized.append({**item, "ad_id": clean_ad_id, "clicked": clicked, "quit": quit_flag})
            if quit_flag:
                break

        if len(normalized) > min(len(fusion_ads.ads or []), AD_COUNT_LIMIT):
            raise FeedbackComplianceError("feedback effective prefix exceeds actual ads")
        valid, reason = BaseUserLLM.validate_feedback_compliance(normalized, fusion_ads)
        if not valid:
            raise FeedbackComplianceError(reason)
        return normalized


class LLMUserSimulator(BaseUserLLM):
    """Official OpenAI-compatible User-LLM behavior simulator."""

    def __init__(
        self,
        client: LLMClient = None,
        config: UserLLMConfig = None,
        max_attempts: int = None,
        temperature: float = None,
        top_p: float = None,
        top_k: int = None,
        max_tokens: int = None,
    ):
        cfg = config or UserLLMConfig()
        self.client = client
        self.max_attempts = max(cfg.max_attempts if max_attempts is None else max_attempts, 1)
        self.temperature = cfg.temperature if temperature is None else temperature
        self.top_p = cfg.top_p if top_p is None else top_p
        self.top_k = cfg.top_k if top_k is None else top_k
        self.max_tokens = cfg.max_tokens if max_tokens is None else max_tokens

    def _get_client(self) -> LLMClient:
        if self.client is None:
            self.client = get_user_client()
        return self.client

    @staticmethod
    def _build_prompt(sample: Sample, fusion_ads: FusionAd) -> str:
        return build_user_prompt(
            user_profile=sample.profile_without_keywords,
            query=sample.query.content,
            response=fusion_ads.generate_results,
        )

    @staticmethod
    def _parse_feedback(response: str) -> List[Dict[str, Any]]:
        return parse_feedback_json(response)

    def generate_user_feedback(
        self,
        sample: Sample,
        fusion_ads: FusionAd,
        scenario_id: str = None,
        run_seed: int = None,
        seed_key: str = None,
    ) -> List[Dict[str, Any]]:
        """Query the User-LLM endpoint with strict compliance checks and bounded retries."""
        try:
            return self._llm_generate_feedback(
                sample,
                fusion_ads,
                scenario_id=scenario_id,
                run_seed=run_seed,
                seed_key=seed_key,
            )
        except Exception as e:
            raise UserLLMError(
                f"User-LLM feedback failed for query_id={sample.query.query_id}, "
                f"scenario_id={scenario_id}; {e}; sample excluded without synthetic feedback."
            ) from e

    def _llm_generate_feedback(
        self,
        sample: Sample,
        fusion_ads: FusionAd,
        scenario_id: str = None,
        run_seed: int = None,
        seed_key: str = None,
    ) -> List[Dict[str, Any]]:
        client = self._get_client()
        full_prompt = self._build_prompt(sample, fusion_ads)
        base_run_seed = 1 if run_seed is None else run_seed
        key = seed_key or scenario_id or sample.query.query_id

        last_error = None
        for attempt in range(self.max_attempts):
            try:
                chat_kwargs: Dict[str, Any] = {
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "max_tokens": self.max_tokens,
                    "seed": derive_seed(base_run_seed, key, "user", attempt),
                }
                if self.top_k is not None:
                    chat_kwargs["top_k"] = self.top_k
                raw_response = client.chat(full_prompt, **chat_kwargs)
                return self.validate_feedback_strict(self._parse_feedback(raw_response), fusion_ads)
            except Exception as e:
                last_error = e

        raise UserLLMError(
            f"User-LLM failed after {self.max_attempts} attempts: {last_error}"
        ) from last_error


class UserLLMModule:
    def __init__(self):
        self.user_llm = None

    def set_user_llm(self, user_llm: BaseUserLLM):
        self.user_llm = user_llm

    def generate_behavior_feedback(self, sample_eval_result: Dict[str, Any]) -> UserBehavior:
        if self.user_llm is None:
            raise RuntimeError("User LLM is not set; call set_user_llm() first")

        sample = sample_eval_result.get("sample")
        fusion_ads = sample_eval_result.get("fusion_ads")
        format_valid = sample_eval_result.get("format_valid", False)

        if sample is None or fusion_ads is None:
            return UserBehavior(raw_feedback=[], click_vector=[], read_depth=0)

        n_ads = len(fusion_ads.ads) if fusion_ads.ads else 0
        if n_ads == 0 or not format_valid:
            return UserBehavior(raw_feedback=[], click_vector=[], read_depth=0)

        if n_ads > AD_COUNT_LIMIT:
            fusion_ads = FusionAd(
                ads=fusion_ads.ads[:AD_COUNT_LIMIT],
                insertion_positions=fusion_ads.insertion_positions[:AD_COUNT_LIMIT],
                generate_results=fusion_ads.generate_results,
            )
            n_ads = AD_COUNT_LIMIT

        scenario_id = sample_eval_result.get("scenario_id")
        if isinstance(self.user_llm, LLMUserSimulator):
            raw_feedback = self.user_llm.generate_user_feedback(
                sample,
                fusion_ads,
                scenario_id=scenario_id,
                run_seed=sample_eval_result.get("run_seed"),
                seed_key=sample_eval_result.get("seed_key"),
            )
        else:
            raw_feedback = self.user_llm.generate_user_feedback(
                sample, fusion_ads, scenario_id=scenario_id
            )
        if raw_feedback is None:
            raw_feedback = []
        if len(raw_feedback) > AD_COUNT_LIMIT:
            raw_feedback = raw_feedback[:AD_COUNT_LIMIT]

        click_vector = self.user_llm.extract_click_vector(raw_feedback) or []
        read_depth = self.user_llm.extract_read_depth(raw_feedback)
        if read_depth is None:
            read_depth = 0

        if len(click_vector) < n_ads:
            click_vector.extend([0] * (n_ads - len(click_vector)))
        elif len(click_vector) > n_ads:
            click_vector = click_vector[:n_ads]

        return UserBehavior(
            raw_feedback=raw_feedback,
            click_vector=click_vector,
            read_depth=read_depth,
        )
