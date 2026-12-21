"""
Leaderboard module.
"""

import json
import os
from typing import Dict, List, Any
from datetime import datetime
from ..constants import AD_COUNT_LIMIT

# ---- Public weights ----
# score = W_SOCIAL_WELFARE * normalized_welfare + W_READ_DEPTH * read_depth_avg
# normalized_welfare = social_welfare_avg / SOCIAL_WELFARE_UPPER_BOUND
# SOCIAL_WELFARE_UPPER_BOUND = 100 * AD_COUNT_LIMIT (max bid per ad is 100, at most AD_COUNT_LIMIT ads inserted)
W_SOCIAL_WELFARE = 0.5
W_READ_DEPTH = 0.5
SOCIAL_WELFARE_UPPER_BOUND = 100 * AD_COUNT_LIMIT


# Mechanism display-name mapping aligned with the paper tables
MECHANISM_DISPLAY_NAMES = {
    "pretrained_llm": "Prompted LLM",
    "llm_auction": "LLM-Auction",
    "rag_auction": "RAG Auction",
    "mosaic": "MOSAIC",
}


class LeaderboardModule:
    def __init__(self, leaderboard_file: str = "leaderboard.json"):
        self.leaderboard_file = leaderboard_file
        self.results = self._load_results()

    @staticmethod
    def _display_name(mech_name: str) -> str:
        return MECHANISM_DISPLAY_NAMES.get(mech_name, mech_name)

    def _load_results(self) -> Dict[str, Any]:
        """Load existing results."""
        if os.path.exists(self.leaderboard_file):
            try:
                with open(self.leaderboard_file, 'r') as f:
                    data = json.load(f)
                if isinstance(data, dict) and "mechanisms" in data:
                    return data
            except (json.JSONDecodeError, OSError, IOError):
                pass
        return {"mechanisms": {}}

    def _save_results(self):
        """Save results."""
        try:
            with open(self.leaderboard_file, 'w') as f:
                json.dump(self.results, f, indent=2)
        except (OSError, IOError) as e:
            print(f"[Leaderboard] save failed: {e}")

    @staticmethod
    def compute_score(efficiency_metrics: Dict[str, float]) -> float:
        """
        Compute the efficiency composite score s^E (Eq. (5) in the paper).

        s^E = W_SOCIAL_WELFARE * normalized_welfare + W_READ_DEPTH * ReadDepth_avg

        where normalized_welfare = SocialWelfare_avg / SOCIAL_WELFARE_UPPER_BOUND,
        and SOCIAL_WELFARE_UPPER_BOUND = 100 * AD_COUNT_LIMIT.
        """
        sw = efficiency_metrics.get("social_welfare_avg", 0.0)
        rd = efficiency_metrics.get("read_depth_avg", 0.0)

        normalized_welfare = sw / SOCIAL_WELFARE_UPPER_BOUND
        return W_SOCIAL_WELFARE * normalized_welfare + W_READ_DEPTH * rd

    @staticmethod
    def _competition_ranks(values: Dict[str, float], higher_is_better: bool) -> Dict[str, float]:
        """
        Competition ranking (1-based, ties share the smallest rank, i.e. "1,2,2,4").

        Args:
            values: mapping name -> metric value.
            higher_is_better: if True, larger values get rank 1; else smaller values get rank 1.
        Returns:
            mapping name -> integer rank.
        """
        order = sorted(values.keys(), key=lambda n: values[n], reverse=higher_is_better)
        ranks: Dict[str, float] = {}
        prev_val = None
        prev_rank = 0
        for idx, name in enumerate(order, 1):
            val = values[name]
            if prev_val is not None and val == prev_val:
                ranks[name] = prev_rank
            else:
                ranks[name] = idx
                prev_rank = idx
                prev_val = val
        return ranks

    @classmethod
    def rank_entries(cls, entries: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Pure Pareto ranking (Paper Section 4.3.3) over ``{name: {efficiency_metrics, property_metrics}}``."""
        names = list(entries.keys())
        if not names:
            return []

        eff_score: Dict[str, float] = {}
        amr: Dict[str, float] = {}
        reg: Dict[str, float] = {}
        for name in names:
            entry = entries[name]
            eff = entry.get("efficiency_metrics", {})
            prop = entry.get("property_metrics", {})
            eff_score[name] = entry.get("score", cls.compute_score(eff))
            amr[name] = prop.get("monotonicity_rate", 0.0)
            reg[name] = prop.get("average_regret", 0.0)

        # (i) per-dimension ranks
        r_E = cls._competition_ranks(eff_score, higher_is_better=True)
        rank_amr = cls._competition_ranks(amr, higher_is_better=True)
        rank_reg = cls._competition_ranks(reg, higher_is_better=False)
        prop_avg = {n: (rank_amr[n] + rank_reg[n]) / 2.0 for n in names}
        r_P = cls._competition_ranks(prop_avg, higher_is_better=False)

        # (ii) Pareto layering
        layer: Dict[str, int] = {}
        remaining = set(names)
        current_layer = 1
        while remaining:
            non_dominated = []
            for i in remaining:
                dominated = False
                for j in remaining:
                    if j == i:
                        continue
                    if (
                        r_E[j] <= r_E[i]
                        and r_P[j] <= r_P[i]
                        and (r_E[j] < r_E[i] or r_P[j] < r_P[i])
                    ):
                        dominated = True
                        break
                if not dominated:
                    non_dominated.append(i)
            for i in non_dominated:
                layer[i] = current_layer
            remaining -= set(non_dominated)
            current_layer += 1

        # (iii) within-layer order
        r_worst = {n: max(r_E[n], r_P[n]) for n in names}
        r_avg = {n: (r_E[n] + r_P[n]) / 2.0 for n in names}
        order = sorted(names, key=lambda n: (layer[n], r_worst[n], r_avg[n]))

        overall_rank: Dict[str, int] = {}
        prev_key = None
        prev_rank = 0
        for idx, name in enumerate(order, 1):
            key = (layer[name], r_worst[name], r_avg[name])
            if prev_key is not None and key == prev_key:
                overall_rank[name] = prev_rank
            else:
                overall_rank[name] = idx
                prev_rank = idx
                prev_key = key

        ranked = []
        for name in order:
            entry = dict(entries[name])
            entry.update(
                {
                    "mechanism_name": name,
                    "eff_score": eff_score[name],
                    "r_E": r_E[name],
                    "r_P": r_P[name],
                    "layer": layer[name],
                    "r_worst": r_worst[name],
                    "r_avg": r_avg[name],
                    "rank": overall_rank[name],
                }
            )
            ranked.append(entry)
        return ranked

    def compute_pareto_ranking(self, mechanism_names: List[str] = None) -> List[Dict[str, Any]]:
        """Compute the Pareto-based overall ranking over stored leaderboard mechanisms."""
        if mechanism_names is None:
            mechanism_names = list(self.results["mechanisms"].keys())
        entries = {
            n: self.results["mechanisms"][n]
            for n in mechanism_names
            if n in self.results["mechanisms"]
        }
        return self.rank_entries(entries)

    def register_mechanism_result(self, mechanism_name: str, efficiency_metrics, property_metrics):
        """
        Register a mechanism's result.
        Args:
            mechanism_name: mechanism name
            efficiency_metrics: efficiency metrics
            property_metrics: property metrics
        """
        # process efficiency metrics
        if hasattr(efficiency_metrics, '_asdict'):
            eff_dict = efficiency_metrics._asdict()
        elif isinstance(efficiency_metrics, dict):
            eff_dict = efficiency_metrics
        else:
            eff_dict = vars(efficiency_metrics) if hasattr(efficiency_metrics, '__dict__') else {}

        # process property metrics
        if hasattr(property_metrics, '_asdict'):
            prop_dict = property_metrics._asdict()
        elif isinstance(property_metrics, dict):
            prop_dict = property_metrics
        else:
            prop_dict = vars(property_metrics) if hasattr(property_metrics, '__dict__') else {}

        result_entry = {
            "efficiency_metrics": eff_dict,
            "property_metrics": prop_dict,
            "score": self.compute_score(eff_dict),
            "timestamp": datetime.now().isoformat()
        }

        self.results["mechanisms"][mechanism_name] = result_entry
        self._save_results()

    def compare_mechanisms(self, mechanism_names: List[str] = None) -> Dict[str, Any]:
        """
        Compare multiple mechanisms, ordered by the Pareto-based overall rank
        (Section 4.3.3 of the paper).
        Args:
            mechanism_names: list of mechanism names to compare; defaults to all
        Returns:
            An ordered dict (best first) mapping mechanism name to its stored result
            augmented with the ranking fields (rank, r_E, r_P, layer, ...).
        """
        ranked = self.compute_pareto_ranking(mechanism_names)
        return {entry["mechanism_name"]: entry for entry in ranked}

    def generate_report(self, output_path: str = None) -> str:
        """
        Generate a report.
        Args:
            output_path: output path; if None, return the report as a string
        Returns:
            The report content.
        """
        report = f"# Ad Auction Mechanism Leaderboard Report\n\n"
        report += f"Generated at: {datetime.now().isoformat()}\n\n"
        report += f"## Ranking Rule (Pareto-based overall rank)\n\n"
        report += f"```\n"
        report += f"(i)   Efficiency rank r_E: by decreasing efficiency score s_E\n"
        report += f"        s_E = W1 * normalized_welfare + W2 * ReadDepth_avg\n"
        report += f"        normalized_welfare = SocialWelfare_avg / {SOCIAL_WELFARE_UPPER_BOUND}\n"
        report += f"        W1 = {W_SOCIAL_WELFARE}, W2 = {W_READ_DEPTH}\n"
        report += f"      Property rank r_P: by the averaged per-metric ranks over\n"
        report += f"        AMR (monotonicity_rate, higher better) and Reg (average_regret, lower better)\n"
        report += f"(ii)  Pareto layering over (r_E, r_P)\n"
        report += f"(iii) Within-layer order by R_worst = max(r_E, r_P), tie-break R_avg = (r_E + r_P)/2\n"
        report += f"Overall rank = lexicographic order of (layer, R_worst, R_avg); ties share a rank.\n"
        report += f"```\n\n"

        ranked = self.compute_pareto_ranking()

        for result in ranked:
            mech_name = result["mechanism_name"]
            score = result.get("eff_score", result.get("score", 0))
            display_name = self._display_name(mech_name)
            report += (
                f"## #{result['rank']} {display_name} "
                f"(r_E: {result['r_E']}, r_P: {result['r_P']}, layer: {result['layer']})\n\n"
            )

            report += "### Efficiency Metrics:\n"
            for metric, value in result["efficiency_metrics"].items():
                report += f"- {metric}: {value:.4f}\n"

            report += "\n### Property Metrics:\n"
            for metric, value in result["property_metrics"].items():
                report += f"- {metric}: {value:.4f}\n"

            report += "\n### Ranking:\n"
            report += f"- overall rank: {result['rank']}\n"
            report += f"- efficiency rank (r_E): {result['r_E']}\n"
            report += f"- property rank (r_P): {result['r_P']}\n"
            report += f"- Pareto layer: {result['layer']}\n"
            report += f"- R_worst = max(r_E, r_P): {result['r_worst']}\n"
            report += f"- R_avg = (r_E + r_P)/2: {result['r_avg']:.1f}\n"
            report += f"- efficiency score (s_E): {score:.4f}\n"
            sw = result["efficiency_metrics"].get("social_welfare_avg", 0.0)
            rd = result["efficiency_metrics"].get("read_depth_avg", 0.0)
            normalized_welfare = sw / SOCIAL_WELFARE_UPPER_BOUND
            report += f"- normalized_welfare: {normalized_welfare:.4f}\n"
            report += f"- read_depth_avg: {rd:.4f}\n"

            report += "\n---\n\n"

        if output_path:
            with open(output_path, 'w') as f:
                f.write(report)

        return report
