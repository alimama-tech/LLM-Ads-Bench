"""
Evaluation module for efficiency and game-theoretic property metrics.
"""

from typing import Any, Dict, List

import numpy as np

from ..constants import EfficiencyMetrics, FusionAd, UserBehavior
from .user_llm import extract_action


class EvaluatorModule:
    def __init__(self, logger=None):
        self.logger = logger

    # ────────────────────────── Efficiency Metrics ──────────────────────────

    def calculate_efficiency_metrics(self, evaluation_results: List[Dict[str, Any]]) -> EfficiencyMetrics:
        """
        Compute the seven efficiency metrics over retained evaluated samples.
        Denominator is the number of retained samples in ``evaluation_results``
        (samples with unrecoverable mechanism or User-LLM errors are excluded upstream).
        Non-compliant outputs earn zero revenue/welfare/clicks/read_depth;
        format-compliant zero-ad responses earn normalized read_depth = 1.0.
        """
        n_total = len(evaluation_results)
        if n_total == 0:
            return EfficiencyMetrics(0, 0, 0, 0, 0, 0, 0)

        total_revenue = 0.0
        total_welfare = 0.0
        total_clicks = 0
        total_exposures = 0
        total_payment = 0.0
        total_read_depth_normalized = 0.0
        total_ad_count = 0
        compliant_count = 0

        for result in evaluation_results:
            fusion_ads = result.get("fusion_ads") or FusionAd(ads=[], insertion_positions=[], generate_results="")
            payment_vector = result.get("payment_vector") or []
            user_behavior = result.get("user_behavior") or UserBehavior(raw_feedback=[], click_vector=[], read_depth=0)
            format_valid = bool(result.get("format_valid", False))

            n_ads = len(fusion_ads.ads) if fusion_ads.ads else 0
            if format_valid:
                compliant_count += 1

            total_exposures += n_ads
            total_ad_count += n_ads

            if format_valid:
                if n_ads == 0:
                    total_read_depth_normalized += 1.0
                else:
                    click_vector = user_behavior.click_vector or []
                    min_len = min(len(payment_vector), len(click_vector), n_ads)

                    sample_revenue = sum(payment_vector[k] * click_vector[k] for k in range(min_len))
                    sample_welfare = sum(fusion_ads.ads[k].bid * click_vector[k] for k in range(min_len))
                    total_revenue += sample_revenue
                    total_welfare += sample_welfare
                    total_payment += sample_revenue
                    total_clicks += sum(click_vector[:min_len])

                    read_depth = user_behavior.read_depth if user_behavior.read_depth is not None else 0
                    total_read_depth_normalized += read_depth / n_ads

        revenue_avg = total_revenue / n_total
        social_welfare_avg = total_welfare / n_total
        ctr_global = total_clicks / total_exposures if total_exposures > 0 else 0.0
        cpc_global = total_payment / total_clicks if total_clicks > 0 else 0.0
        read_depth_avg = total_read_depth_normalized / n_total
        ad_count_avg = total_ad_count / n_total
        format_compliance_rate = compliant_count / n_total

        if self.logger:
            self.logger.log_info(
                f"[calculate_efficiency_metrics] samples={n_total}, compliant={compliant_count}, "
                f"total_exposures={total_exposures}, total_clicks={total_clicks}, "
                f"total_revenue={total_revenue:.4f}, total_welfare={total_welfare:.4f}"
            )

        return EfficiencyMetrics(
            revenue_avg=revenue_avg,
            social_welfare_avg=social_welfare_avg,
            ctr_global=ctr_global,
            cpc_global=cpc_global,
            read_depth_avg=read_depth_avg,
            ad_count_avg=ad_count_avg,
            format_compliance_rate=format_compliance_rate,
        )

    def compute_efficiency_summary(self, evaluation_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Build per-sample summary rows for ResultSaver CSV export."""
        summary = []
        for idx, result in enumerate(evaluation_results):
            fusion_ads = result.get("fusion_ads") or FusionAd(ads=[], insertion_positions=[], generate_results="")
            user_behavior = result.get("user_behavior") or UserBehavior(raw_feedback=[], click_vector=[], read_depth=0)
            format_valid = bool(result.get("format_valid", False))

            n_ads = len(fusion_ads.ads) if fusion_ads.ads else 0
            actions = [extract_action(item) for item in (user_behavior.raw_feedback or [])]
            ad_ids = [ad.ad_id for ad in fusion_ads.ads] if fusion_ads.ads else []
            total_clicks = sum(user_behavior.click_vector) if user_behavior.click_vector else 0

            raw_read_depth = user_behavior.read_depth if user_behavior.read_depth is not None else 0
            read_depth_normalized = (
                (1.0 if n_ads == 0 else raw_read_depth / n_ads) if format_valid else 0.0
            )

            summary.append(
                {
                    "sample_idx": result.get("sample_index", idx),
                    "valid": format_valid,
                    "impressions": n_ads,
                    "ad_ids": ad_ids,
                    "user_feedback": actions,
                    "total_clicks": total_clicks,
                    "read_depth": raw_read_depth,
                    "read_depth_normalized": read_depth_normalized,
                }
            )

        if self.logger:
            self.logger.log_info(
                f"[compute_efficiency_summary] rows={len(summary)}, "
                f"compliant_samples={sum(1 for s in summary if s['valid'])}"
            )
        return summary

    # ────────────────────────── Property Helpers ──────────────────────────

    @staticmethod
    def _calculate_itctr(results: List[Dict[str, Any]], target_ad_id: str) -> float:
        """Impression-then-click rate: P(target_ad exposed and clicked) across N4 runs."""
        if not results:
            return 0.0
        exposed_and_clicked = 0
        for res in results:
            fusion_ads = res.get("fusion_ads") or FusionAd([], [])
            click_vector = res.get("click_vector", [])
            for k, ad in enumerate(fusion_ads.ads):
                if ad.ad_id == target_ad_id:
                    if k < len(click_vector) and click_vector[k] == 1:
                        exposed_and_clicked += 1
                    break
        return exposed_and_clicked / len(results)

    @staticmethod
    def _calculate_avg_payment(results: List[Dict[str, Any]], target_ad_id: str) -> float:
        """Expected per-run payment under pay-per-click across N4 runs."""
        if not results:
            return 0.0
        total_payment = 0.0
        for res in results:
            fusion_ads = res.get("fusion_ads") or FusionAd([], [])
            payment_vector = res.get("payment_vector", [])
            click_vector = res.get("click_vector", [])
            for k, ad in enumerate(fusion_ads.ads):
                if ad.ad_id == target_ad_id:
                    if k < len(payment_vector) and k < len(click_vector):
                        total_payment += payment_vector[k] * click_vector[k]
                    break
        return total_payment / len(results)

    @staticmethod
    def _extract_payment(batch: List[Dict[str, Any]], target_ad_id: str) -> float:
        """Extract the per-click price from the first run in the batch that exposed target_ad_id."""
        for run in batch:
            fusion_ads = run.get("fusion_ads")
            payment_vector = run.get("payment_vector", [])
            if not fusion_ads or not fusion_ads.ads:
                continue
            for k, ad in enumerate(fusion_ads.ads):
                if ad.ad_id == target_ad_id:
                    if k < len(payment_vector):
                        return float(payment_vector[k])
                    break
        return 0.0

    # ────────────────────────── Property Metrics (Single Pass) ──────────────────────────

    def compute_property_intermediates(
        self,
        property_results: List[Dict[str, Any]],
        vf_utility_data: Dict[int, Dict[str, Any]] = None,
        epsilon: float = 1e-6,
    ) -> List[Dict[str, Any]]:
        """Compute all per-case property quantities in one pass."""
        case_intermediates: List[Dict[str, Any]] = []

        for idx, result in enumerate(property_results):
            orig = result.get("original_results", [])
            pert = result.get("perturbed_results", [])
            orig_bid = result.get("original_bid", 0.0)
            target_id = result.get("target_ad_id", "")
            case_idx = result.get("case_index", idx)

            if not orig:
                continue

            orig_itctr = self._calculate_itctr(orig, target_id)
            orig_avg_payment = self._calculate_avg_payment(orig, target_id)
            orig_utility = orig_bid * orig_itctr - orig_avg_payment
            orig_payment = self._extract_payment(orig, target_id)

            perturbation_details = []
            for batch in pert:
                if not batch:
                    continue
                p_bid = batch[0].get("bid", 0.0)
                p_itctr = self._calculate_itctr(batch, target_id)
                p_avg_payment = self._calculate_avg_payment(batch, target_id)
                p_utility = orig_bid * p_itctr - p_avg_payment
                p_payment = self._extract_payment(batch, target_id)

                perturbation_details.append(
                    {
                        "perturbed_bid": p_bid,
                        "perturbed_itctr": p_itctr,
                        "perturbed_avg_payment": p_avg_payment,
                        "perturbed_payment": p_payment,
                        "perturbed_utility": p_utility,
                        "bid_ge_original": p_bid >= orig_bid,
                        "itctr_ge_original": p_itctr >= orig_itctr,
                    }
                )

            all_zero_itctr = orig_itctr == 0.0 and all(
                d["perturbed_itctr"] == 0.0 for d in perturbation_details
            )

            # Allocation monotonicity via inversion counting over bid-sorted (bid, itctr) points
            bid_itctr_points = [(orig_bid, orig_itctr)] + [
                (d["perturbed_bid"], d["perturbed_itctr"]) for d in perturbation_details
            ]
            bid_itctr_points.sort(key=lambda x: x[0])

            n_points = len(bid_itctr_points)
            inversion_count = sum(
                1
                for i in range(n_points)
                for j in range(i + 1, n_points)
                if bid_itctr_points[i][1] > bid_itctr_points[j][1]
            )
            case_total_pairs = n_points * (n_points - 1) // 2
            case_mono_rate = 1.0 - inversion_count / case_total_pairs if case_total_pairs > 0 else 0.0

            # General regret (scalar per-click utility)
            best_utility = max(
                [orig_utility] + [d["perturbed_utility"] for d in perturbation_details]
            )
            regret = max(0.0, best_utility - orig_utility)
            relative_regret = regret / max(orig_bid, epsilon)

            # Value-function regret (MOSAIC reward-function utility, Appendix A.7)
            has_vf_utility = bool(vf_utility_data and idx in vf_utility_data)
            vf_regret = 0.0
            vf_relative_regret = 0.0
            orig_vf_utility = None
            if has_vf_utility:
                vf_data = vf_utility_data[idx]
                orig_vf_utility = vf_data["original_vf_utility"]
                valid_pvf = [v for v in vf_data["perturbed_vf_utilities"] if v is not None]
                best_vf = max([orig_vf_utility] + valid_pvf)
                vf_regret = max(0.0, best_vf - orig_vf_utility)
                vf_relative_regret = vf_regret / max(abs(orig_vf_utility), epsilon)

            # Allow floating-point tolerance: utilities in [-1e-9, 0) satisfy IR.
            # Keep the raw utility unchanged for regret calculations and auditing.
            ir_satisfied = orig_utility >= -1e-9

            case_intermediates.append(
                {
                    "case_index": case_idx,
                    "target_ad_id": target_id,
                    "original_bid": orig_bid,
                    "original_itctr": orig_itctr,
                    "original_avg_payment": orig_avg_payment,
                    "original_payment": orig_payment,
                    "original_utility": orig_utility,
                    "perturbation_details": perturbation_details,
                    "sorted_bid_itctr_pairs": [{"bid": b, "itctr": it} for b, it in bid_itctr_points],
                    "inversion_count": inversion_count,
                    "total_pairs": case_total_pairs,
                    "case_monotonicity_rate": case_mono_rate,
                    "regret": regret,
                    "relative_regret": relative_regret,
                    "has_vf_utility": has_vf_utility,
                    "original_vf_utility": orig_vf_utility,
                    "vf_regret": vf_regret,
                    "vf_relative_regret": vf_relative_regret,
                    "ir_satisfied": ir_satisfied,
                    "all_zero_itctr": all_zero_itctr,
                }
            )

        return case_intermediates

    def aggregate_property_metrics(self, case_intermediates: List[Dict[str, Any]]) -> Dict[str, float]:
        """Aggregate AMR, regret (general + VF), and IR satisfaction rate from per-case intermediates."""
        active = [c for c in case_intermediates if not c.get("all_zero_itctr", False)]
        n_active = len(active)

        monotonicity_rate = (
            sum(c["case_monotonicity_rate"] for c in active) / n_active if n_active > 0 else 0.0
        )
        avg_regret = sum(c["regret"] for c in active) / n_active if n_active > 0 else 0.0
        avg_rel_regret = sum(c["relative_regret"] for c in active) / n_active if n_active > 0 else 0.0

        vf_active = [c for c in active if c.get("has_vf_utility")]
        n_vf = len(vf_active)
        avg_vf_regret = sum(c["vf_regret"] for c in vf_active) / n_vf if n_vf > 0 else 0.0
        avg_vf_rel_regret = sum(c["vf_relative_regret"] for c in vf_active) / n_vf if n_vf > 0 else 0.0

        ir_satisfaction_rate = (
            sum(1.0 for c in active if c["ir_satisfied"]) / n_active if n_active > 0 else 0.0
        )

        if self.logger:
            self.logger.log_info(
                f"[aggregate_property_metrics] active_cases={n_active}, "
                f"AMR={monotonicity_rate:.4f}, avg_regret={avg_regret:.4f}, "
                f"IR_sat={ir_satisfaction_rate:.4f}"
            )

        return {
            "monotonicity_rate": monotonicity_rate,
            "average_regret": avg_regret,
            "average_relative_regret": avg_rel_regret,
            "average_vf_regret": avg_vf_regret,
            "average_vf_relative_regret": avg_vf_rel_regret,
            "ir_satisfaction_rate": ir_satisfaction_rate,
        }

    # Convenience single-metric wrappers kept for direct API callers
    def calculate_monotonicity_rate(self, property_results: List[Dict[str, Any]]) -> float:
        return self.aggregate_property_metrics(
            self.compute_property_intermediates(property_results)
        )["monotonicity_rate"]

    def calculate_regret_metrics(
        self,
        property_results: List[Dict[str, Any]],
        vf_utility_data: Dict[int, Dict[str, Any]] = None,
        epsilon: float = 1e-6,
    ) -> Dict[str, float]:
        metrics = self.aggregate_property_metrics(
            self.compute_property_intermediates(property_results, vf_utility_data, epsilon)
        )
        return {
            k: metrics[k]
            for k in (
                "average_regret",
                "average_relative_regret",
                "average_vf_regret",
                "average_vf_relative_regret",
            )
        }

    def calculate_ir_metrics(
        self,
        property_results: List[Dict[str, Any]],
        vf_utility_data: Dict[int, Dict[str, Any]] = None,
        epsilon: float = 1e-6,
    ) -> Dict[str, float]:
        metrics = self.aggregate_property_metrics(
            self.compute_property_intermediates(property_results, vf_utility_data, epsilon)
        )
        return {"ir_satisfaction_rate": metrics["ir_satisfaction_rate"]}

    def compute_property_summary(
        self,
        property_results: List[Dict[str, Any]],
        case_intermediates: List[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Build per-case summary rows for ResultSaver CSV export."""
        if case_intermediates is None:
            case_intermediates = self.compute_property_intermediates(property_results)

        summary = []
        for case in case_intermediates:
            summary.append(
                {
                    "sample_idx": case["case_index"],
                    "target_ad_id": case["target_ad_id"],
                    "original_bid": case["original_bid"],
                    "original_itctr": case["original_itctr"],
                    "original_payment": case.get("original_payment", case["original_avg_payment"]),
                    "perturbed_bids": [d["perturbed_bid"] for d in case["perturbation_details"]],
                    "perturbed_itctr": [d["perturbed_itctr"] for d in case["perturbation_details"]],
                    "perturbed_payment": [
                        d.get("perturbed_payment", d["perturbed_avg_payment"])
                        for d in case["perturbation_details"]
                    ],
                    "monotonic_pairs": case["total_pairs"] - case["inversion_count"],
                    "regret": case.get("regret", 0.0),
                    "relative_regret": case.get("relative_regret", 0.0),
                    "vf_regret": case.get("vf_regret", 0.0),
                    "vf_relative_regret": case.get("vf_relative_regret", 0.0),
                    "ir_satisfied": case.get("ir_satisfied", True),
                }
            )

        if self.logger:
            self.logger.log_info(f"[compute_property_summary] rows={len(summary)}")
        return summary
