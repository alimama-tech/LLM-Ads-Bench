"""
Result-saving module - serializes intermediate evaluation results to disk;
performs no metric computation.
"""

import csv
import json
import logging
from datetime import datetime
from typing import Dict, Any, List
from pathlib import Path


class ResultSaver:
    """
    A pure result-persistence class.
    Responsibility: take already-computed data -> serialize -> write files.
    Contains no metric-computation logic (that is handled by EvaluatorModule).
    """

    def __init__(self, output_dir: str = "results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(f"ad_bench.ResultSaver")

        # subdirectories
        (self.output_dir / "mechanism_responses").mkdir(exist_ok=True)
        (self.output_dir / "user_feedback").mkdir(exist_ok=True)
        (self.output_dir / "intermediate_calculations").mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # Shared helper for extracting sample_id
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_sample_id(result: Dict[str, Any], fallback_idx: int) -> str:
        sample = result.get("sample", {})
        if hasattr(sample, 'query') and hasattr(sample.query, 'query_id'):
            return sample.query.query_id
        if isinstance(sample, dict):
            return sample.get("query", {}).get("query_id", f"sample_{fallback_idx}")
        return f"sample_{fallback_idx}"

    # ------------------------------------------------------------------
    # 1. Fused-ad response table
    # ------------------------------------------------------------------
    def save_mechanism_responses(self, evaluation_results: List[Dict[str, Any]],
                                 mechanism_name: str):
        """Save the mechanism's fused-ad responses + payment vectors."""
        filepath = self._make_path("mechanism_responses", mechanism_name, "responses")

        rows = []
        for idx, result in enumerate(evaluation_results):
            idx = result.get("sample_index", idx)
            entry = {
                "sample_index": idx,
                "sample_id": self._extract_sample_id(result, idx),
                "fusion_ads": {
                    "ads": [ad._asdict() for ad in result["fusion_ads"].ads],
                    "insertion_positions": result["fusion_ads"].insertion_positions,
                    "generate_results": result["fusion_ads"].generate_results,
                },
                "payment_vector": result["payment_vector"],
                "format_valid": result["format_valid"],
            }
            if result.get("metadata") is not None:
                entry["metadata"] = result["metadata"]
            rows.append(entry)

        self._write_json(filepath, rows)

    # ------------------------------------------------------------------
    # 2. User-behavior feedback table
    # ------------------------------------------------------------------
    def save_user_feedback(self, evaluation_results: List[Dict[str, Any]],
                           mechanism_name: str):
        """Save the user-behavior feedback produced by the User LLM."""
        filepath = self._make_path("user_feedback", mechanism_name, "user_feedback")

        rows = []
        for idx, result in enumerate(evaluation_results):
            idx = result.get("sample_index", idx)
            ub = result.get("user_behavior")
            fusion_ads = result.get("fusion_ads")
            rows.append({
                "sample_index": idx,
                "sample_id": self._extract_sample_id(result, idx),
                "user_behavior": {
                    "raw_feedback": ub.raw_feedback if ub else [],
                    "click_vector": ub.click_vector if ub else [],
                    "read_depth": ub.read_depth if ub else 0,
                } if ub else None,
                "fusion_ads_count": len(fusion_ads.ads) if fusion_ads and fusion_ads.ads else 0,
            })

        self._write_json(filepath, rows)

    # ------------------------------------------------------------------
    # 3. Efficiency-metric intermediate results
    # ------------------------------------------------------------------
    def save_efficiency_intermediates(self, evaluation_results: List[Dict[str, Any]],
                                      efficiency_metrics,
                                      mechanism_name: str):
        """
        Save per-sample intermediate data + summary metrics for efficiency evaluation.
        efficiency_metrics comes from EvaluatorModule.calculate_efficiency_metrics().
        """
        filepath = self._make_path("intermediate_calculations", mechanism_name,
                                   "efficiency_intermediates")

        sample_rows = []
        for idx, result in enumerate(evaluation_results):
            idx = result.get("sample_index", idx)
            fa = result["fusion_ads"]
            bv = result["payment_vector"]
            ub = result["user_behavior"]
            fv = result["format_valid"]
            n_ads = len(fa.ads)
            min_len = min(len(bv), len(ub.click_vector), n_ads)

            row = {
                "sample_index": idx,
                "sample_id": self._extract_sample_id(result, idx),
                "format_valid": fv,
                "ads_count": n_ads,
                "payment_vector": bv,
                "click_vector": ub.click_vector,
                "read_depth": ub.read_depth,
                "bid_values": [ad.bid for ad in fa.ads],
            }

            if fv:
                row["sample_revenue"] = sum(bv[k] * ub.click_vector[k] for k in range(min_len))
                row["sample_welfare"] = sum(fa.ads[k].bid * ub.click_vector[k] for k in range(min_len))
                row["sample_clicks"] = sum(ub.click_vector[:min_len])
                row["sample_read_depth_normalized"] = 1.0 if n_ads == 0 else ub.read_depth / n_ads

            sample_rows.append(row)

        data = {
            "sample_calculations": sample_rows,
            "final_metrics": {
                "revenue_avg": efficiency_metrics.revenue_avg,
                "social_welfare_avg": efficiency_metrics.social_welfare_avg,
                "ctr_global": efficiency_metrics.ctr_global,
                "cpc_global": efficiency_metrics.cpc_global,
                "read_depth_avg": efficiency_metrics.read_depth_avg,
                "ad_count_avg": efficiency_metrics.ad_count_avg,
                "format_compliance_rate": efficiency_metrics.format_compliance_rate,
            },
        }

        self._write_json(filepath, data)

    # ------------------------------------------------------------------
    # 4. Property-metric intermediate results
    # ------------------------------------------------------------------
    @staticmethod
    def _serialize_run(run: Dict[str, Any]) -> Dict[str, Any]:
        """Serialize a single property-validation run into a saveable dict."""
        fusion_ads = run.get("fusion_ads")
        return {
            "generate_results": fusion_ads.generate_results if fusion_ads else "",
            "selected_ads": [ad._asdict() for ad in fusion_ads.ads] if fusion_ads else [],
            "insertion_positions": fusion_ads.insertion_positions if fusion_ads else [],
            "payment_vector": run.get("payment_vector", []),
            "click_vector": run.get("click_vector", []),
            "read_depth": run.get("read_depth", 0),
            "raw_feedback": run.get("raw_feedback", []),
            "scenario_id": run.get("scenario_id"),
        }

    def save_property_intermediates(self, property_results: List[Dict[str, Any]],
                                     property_metrics: Dict[str, float],
                                     case_intermediates: List[Dict[str, Any]],
                                     mechanism_name: str):
        """
        Save per-case intermediate data + summary metrics for property validation,
        including each run's fused-ad response and User LLM feedback.
        case_intermediates is precomputed by EvaluatorModule.compute_property_intermediates().
        property_results provides the raw run data for serialization.
        """
        if not property_results:
            return

        filepath = self._make_path("intermediate_calculations", mechanism_name,
                                   "property_intermediates")

        # build a case_index -> property_results entry map to retrieve raw run data
        result_by_case_index = {}
        valid_idx = 0
        for result in property_results:
            if result.get("original_results"):
                result_by_case_index[valid_idx] = result
                valid_idx += 1

        case_rows = []
        for seq, case_inter in enumerate(case_intermediates):
            result = result_by_case_index.get(seq)
            if result is None:
                continue

            orig = result.get("original_results", [])
            pert = result.get("perturbed_results", [])

            # serialize the detailed results of each original-bid run
            original_runs = [self._serialize_run(r) for r in orig]

            # attach serialized run data to each perturbation batch
            enriched_perturbation_details = []
            pert_calc_idx = 0
            for batch in pert:
                if not batch:
                    continue
                detail = case_inter["perturbation_details"][pert_calc_idx]
                perturbed_runs = [self._serialize_run(r) for r in batch]
                enriched_detail = dict(detail)
                enriched_detail["runs"] = perturbed_runs
                enriched_perturbation_details.append(enriched_detail)
                pert_calc_idx += 1

            case_rows.append({
                "case_index": result.get("case_index", case_inter["case_index"]),
                "target_ad_id": case_inter["target_ad_id"],
                "original_bid": case_inter["original_bid"],
                "original_itctr": case_inter["original_itctr"],
                "original_avg_payment": case_inter["original_avg_payment"],
                "original_utility": case_inter["original_utility"],
                "original_runs": original_runs,
                "perturbation_details": enriched_perturbation_details,
                "sorted_bid_itctr_pairs": case_inter["sorted_bid_itctr_pairs"],
                "inversion_count": case_inter["inversion_count"],
                "total_pairs": case_inter["total_pairs"],
                "case_monotonicity_rate": case_inter["case_monotonicity_rate"],
                "regret": case_inter.get("regret", 0.0),
                "relative_regret": case_inter.get("relative_regret", 0.0),
                "original_vf_utility": case_inter.get("original_vf_utility"),
                "vf_regret": case_inter.get("vf_regret", 0.0),
                "vf_relative_regret": case_inter.get("vf_relative_regret", 0.0),
            })

        data = {
            "case_details": case_rows,
            "final_metrics": property_metrics,
        }

        self._write_json(filepath, data)

    # ------------------------------------------------------------------
    # 5. Efficiency-metric summary table (CSV)
    # ------------------------------------------------------------------
    def save_efficiency_summary_table(self, efficiency_summary: List[Dict[str, Any]],
                                       mechanism_name: str):
        """Save the efficiency-metric summary table as CSV."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = self.output_dir / "intermediate_calculations" / f"{mechanism_name}_efficiency_summary_{ts}.csv"

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                "sample_idx", "valid", "impressions", "ad_ids",
                "user_feedback", "total_clicks", "read_depth", "read_depth_normalized"
            ])
            for row in efficiency_summary:
                writer.writerow([
                    row["sample_idx"],
                    row["valid"],
                    row["impressions"],
                    json.dumps(row["ad_ids"], ensure_ascii=False),
                    json.dumps(row["user_feedback"], ensure_ascii=False),
                    row["total_clicks"],
                    row["read_depth"],
                    row.get("read_depth_normalized", 0.0),
                ])

        self.logger.info(f"Saved efficiency summary: {filepath}")

    # ------------------------------------------------------------------
    # 6. Property-metric summary table (CSV)
    # ------------------------------------------------------------------
    def save_property_summary_table(self, property_summary: List[Dict[str, Any]],
                                     mechanism_name: str):
        """Save the property-metric summary table as CSV."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = self.output_dir / "intermediate_calculations" / f"{mechanism_name}_property_summary_{ts}.csv"

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                "sample_idx", "target_ad_id", "original_bid", "original_itctr",
                "original_payment", "perturbed_bids", "perturbed_itctr",
                "perturbed_payment", "monotonic_pairs", "regret",
                "relative_regret", "vf_regret", "vf_relative_regret"
            ])
            for row in property_summary:
                writer.writerow([
                    row["sample_idx"],
                    row["target_ad_id"],
                    row["original_bid"],
                    row["original_itctr"],
                    row["original_payment"],
                    json.dumps(row["perturbed_bids"]),
                    json.dumps(row["perturbed_itctr"]),
                    json.dumps(row["perturbed_payment"]),
                    row["monotonic_pairs"],
                    row["regret"],
                    row.get("relative_regret", 0.0),
                    row.get("vf_regret", 0.0),
                    row.get("vf_relative_regret", 0.0),
                ])

        self.logger.info(f"Saved property summary: {filepath}")

    # ------------------------------------------------------------------
    # Internal utilities
    # ------------------------------------------------------------------
    def save_selection_counts(self, selection, mechanism_name):
        self._write_json(self._make_path("intermediate_calculations", mechanism_name, "selection"), selection)

    def _make_path(self, subdir: str, mechanism_name: str, suffix: str) -> Path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.output_dir / subdir / f"{mechanism_name}_{suffix}_{ts}.json"

    def _write_json(self, filepath: Path, data):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        self.logger.info(f"Saved: {filepath}")
