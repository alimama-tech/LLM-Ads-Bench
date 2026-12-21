"""
Benchmark runner orchestrating efficiency evaluation and property validation.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from .constants import FusionAd, PropertyCase, Sample, UserBehavior
from .core.dataset import DatasetModule
from .core.evaluator import EvaluatorModule
from .core.mechanism import BaseMechanism, MechanismModule
from .core.user_llm import BaseUserLLM, FeedbackComplianceError, UserLLMError, UserLLMModule
from .utils.leaderboard import LeaderboardModule
from .utils.logger import LoggerModule
from .utils.result_saver import ResultSaver
from .utils.seeding import derive_seed


class FormatRetryExhausted(ValueError):
    """Raised when a property-validation auction exhausts its inner format retries."""


class BenchmarkRunner:
    def __init__(self, run_seed: Optional[int] = None):
        self.dataset_module = DatasetModule()
        self.mechanism_module = MechanismModule()
        self.user_llm_module = UserLLMModule()
        self.logger_module = LoggerModule()
        self.evaluator_module = EvaluatorModule(logger=self.logger_module)
        self.leaderboard_module = LeaderboardModule()
        self.run_seed: int = derive_seed(1, 0) if run_seed is None else int(run_seed)

    def _get_run_seed(self) -> int:
        return getattr(self, "run_seed", derive_seed(1, 0))

    def _save_empty_selection(self, phase: str, mechanism_name: str, selection: Dict[str, Any]) -> None:
        """Persist rejection diagnostics even when no metrics can be produced."""
        output_dir = f"results/{mechanism_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        ResultSaver(output_dir).save_selection_counts({phase: selection}, mechanism_name)

    def register_mechanism(self, name: str, mechanism: BaseMechanism) -> None:
        self.mechanism_module.register_mechanism(name, mechanism)

    def register_user_llm(self, user_llm: BaseUserLLM) -> None:
        self.user_llm_module.set_user_llm(user_llm)

    # ────────────────────────── Efficiency Evaluation ──────────────────────────

    def _process_single_eval_sample(self, idx: int, sample: Sample, mechanism_name: str):
        """Process a single efficiency-evaluation sample (no Ad-LLM retry; errors excluded)."""
        scenario_id = f"eff_{idx}"
        run_seed = self._get_run_seed()
        params = {
            "scenario_id": scenario_id,
            "seed_key": scenario_id,
            "run_seed": run_seed,
            "attempt": 0,
            "seed": derive_seed(run_seed, scenario_id, "ad", 0),
        }
        try:
            sample_result = self.mechanism_module.evaluate_sample(sample, mechanism_name, params)
            sample_result["scenario_id"] = scenario_id
            sample_result["seed_key"] = scenario_id
            sample_result["run_seed"] = run_seed
            sample_result["sample_index"] = idx
            sample_result["user_behavior"] = self.user_llm_module.generate_behavior_feedback(sample_result)
            return idx, sample_result, None
        except (FeedbackComplianceError, UserLLMError) as e:
            self.logger_module.log_warning(f"Skipping {scenario_id} (user_llm_error): {e}")
            return idx, None, ("user_llm_error", e)
        except Exception as e:
            self.logger_module.log_error(
                f"[run_evaluation] sample {idx} (query_id={sample.query.query_id}) mechanism_error: {e}"
            )
            return idx, None, ("mechanism_error", e)

    def run_evaluation(
        self,
        mechanism_name: str,
        test_set: List[Sample],
        max_eval_samples: int = None,
        max_workers: int = 1,
    ) -> Dict[str, Any]:
        """Run efficiency evaluation over ``test_set`` (optionally capped by ``max_eval_samples``)."""
        eval_set = test_set[:max_eval_samples] if max_eval_samples is not None else test_set
        total = len(eval_set)
        self.logger_module.log_info(
            f"[run_evaluation] mechanism={mechanism_name}, samples={total}, max_workers={max_workers}"
        )

        evaluation_results: List[Any] = [None] * total
        failure_count = 0
        skipped: List[Dict[str, Any]] = []
        completed = 0

        def _record(idx: int, result: Any, error: Any) -> None:
            nonlocal failure_count, completed
            evaluation_results[idx] = result
            if result is None:
                if isinstance(error, tuple) and len(error) == 2:
                    category, exc = error
                    skipped.append(
                        {
                            "sample_index": idx,
                            "scenario_id": f"eff_{idx}",
                            "category": category,
                            "reason": f"{category}: {exc}",
                        }
                    )
                else:
                    skipped.append(
                        {"sample_index": idx, "scenario_id": f"eff_{idx}", "reason": str(error)}
                    )
            if error is not None:
                failure_count += 1
            completed += 1
            if completed % 5 == 0 or completed == total:
                self.logger_module.log_info(
                    f"[run_evaluation] progress {completed}/{total} ({100 * completed // total}%)"
                )

        if max_workers <= 1:
            for idx, sample in enumerate(eval_set):
                _record(*self._process_single_eval_sample(idx, sample, mechanism_name))
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(self._process_single_eval_sample, i, s, mechanism_name)
                    for i, s in enumerate(eval_set)
                ]
                for future in as_completed(futures):
                    _record(*future.result())

        if failure_count > 0:
            self.logger_module.log_error(
                f"[run_evaluation] {failure_count}/{total} samples failed during processing"
            )

        retained = [r for r in evaluation_results if r is not None]
        self.efficiency_selection = {
            "requested": total,
            "retained": len(retained),
            "skipped": len(skipped),
            "reasons": sorted(skipped, key=lambda r: r["sample_index"]),
        }
        if not retained:
            self._save_empty_selection("efficiency", mechanism_name, self.efficiency_selection)
            raise ValueError(f"No valid efficiency samples: {self.efficiency_selection}")

        efficiency_metrics = self.evaluator_module.calculate_efficiency_metrics(retained)
        self.logger_module.log_evaluation_result(
            {"mechanism": mechanism_name, "efficiency_metrics": efficiency_metrics}
        )

        return {
            "selection": self.efficiency_selection,
            "evaluation_results": retained,
            "efficiency_metrics": efficiency_metrics,
            "complete": failure_count == 0,
        }

    # ────────────────────────── Property Validation ──────────────────────────

    def _run_property_batch(
        self,
        sample: Sample,
        mechanism_name: str,
        target_ad_id: str,
        perturbed_bid: float,
        scenario_id: str,
        max_format_retries: int = 0,
        seed_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        run_result = self._run_single_property_auction(
            sample,
            mechanism_name,
            target_ad_id,
            max_format_retries=max_format_retries,
            scenario_id=scenario_id,
            seed_key=seed_key,
        )
        run_result["bid"] = perturbed_bid
        return run_result

    def _collect_case_runs(
        self,
        case: PropertyCase,
        mechanism_name: str,
        N4: int,
        n4_gen: int,
        max_workers: int,
        max_format_retries: int,
        case_feedback_failures: List[Dict[str, Any]],
        skipped_runs: List[Dict[str, Any]],
    ) -> List[List[Dict[str, Any]]]:
        """Collect up to N4 compliant runs per perturbation using wave-based scheduling."""
        n_perts = len(case.perturbed_samples)
        need = {p: N4 for p in range(n_perts)}
        issued = {p: 0 for p in range(n_perts)}
        ok: Dict[int, Dict[int, Dict[str, Any]]] = {p: {} for p in range(n_perts)}

        def _record_failure(
            p_idx: int, run_idx: int, scenario_id: str, exc: Exception, category: str
        ) -> None:
            failure = {
                "case_index": case.case_id,
                "p_idx": p_idx,
                "run_index": run_idx,
                "scenario_id": scenario_id,
                "category": category,
                "reason": f"{category}: {exc}",
            }
            case_feedback_failures.append(failure)
            skipped_runs.append(failure)
            self.logger_module.log_warning(str(failure))

        def _build_wave_specs() -> List[tuple]:
            specs = []
            for p_idx in range(n_perts):
                deficit = min(need[p_idx], n4_gen - issued[p_idx])
                if deficit <= 0:
                    continue
                p_sample = case.perturbed_samples[p_idx]
                p_bid = p_sample.bids[case.target_ad_idx]
                for _ in range(deficit):
                    r = issued[p_idx]
                    issued[p_idx] += 1
                    scenario_id = f"prop_{case.case_id}_{p_idx}_{r}"
                    # Common random numbers across perturbed bids of the same case/run.
                    seed_key = f"prop_{case.case_id}_{r}"
                    specs.append((p_idx, r, p_sample, p_bid, scenario_id, seed_key))
            return specs

        if max_workers <= 1:
            while True:
                specs = _build_wave_specs()
                if not specs:
                    break
                for p_idx, r, p_sample, p_bid, scenario_id, seed_key in specs:
                    try:
                        ok[p_idx][r] = self._run_property_batch(
                            p_sample,
                            mechanism_name,
                            case.target_ad_id,
                            p_bid,
                            scenario_id,
                            max_format_retries=max_format_retries,
                            seed_key=seed_key,
                        )
                        need[p_idx] -= 1
                    except FormatRetryExhausted:
                        pass
                    except (FeedbackComplianceError, UserLLMError) as exc:
                        _record_failure(p_idx, r, scenario_id, exc, "user_llm_error")
                    except Exception as exc:
                        _record_failure(p_idx, r, scenario_id, exc, "mechanism_error")
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                while True:
                    specs = _build_wave_specs()
                    if not specs:
                        break
                    wave = [
                        (
                            p_idx,
                            r,
                            scenario_id,
                            pool.submit(
                                self._run_property_batch,
                                p_sample,
                                mechanism_name,
                                case.target_ad_id,
                                p_bid,
                                scenario_id,
                                max_format_retries,
                                seed_key,
                            ),
                        )
                        for p_idx, r, p_sample, p_bid, scenario_id, seed_key in specs
                    ]
                    for p_idx, r, scenario_id, fut in wave:
                        try:
                            ok[p_idx][r] = fut.result()
                            need[p_idx] -= 1
                        except FormatRetryExhausted:
                            pass
                        except (FeedbackComplianceError, UserLLMError) as exc:
                            _record_failure(p_idx, r, scenario_id, exc, "user_llm_error")
                        except Exception as exc:
                            _record_failure(p_idx, r, scenario_id, exc, "mechanism_error")

        batches: List[List[Dict[str, Any]]] = []
        for p_idx in range(n_perts):
            batch = [ok[p_idx][r] for r in sorted(ok[p_idx])][:N4]
            if len(batch) < N4:
                self.logger_module.log_debug(
                    f"[run_property_validation] case {case.case_id} p_idx={p_idx}: "
                    f"collected {len(batch)}/{N4} compliant results"
                )
            batches.append(batch)
        return batches

    def run_property_validation(
        self,
        mechanism_name: str,
        property_cases: List[PropertyCase],
        N4: int = 20,
        max_workers: int = 1,
        n4_generate: int = None,
        max_format_retries: int = 0,
    ) -> Dict[str, Any]:
        """Run game-theoretic property validation over fixed ``PropertyCase`` instances."""
        if not property_cases:
            raise ValueError("property_cases must be non-empty")

        total_cases = len(property_cases)
        n4_gen = n4_generate if n4_generate and n4_generate > N4 else N4
        self.logger_module.log_info(
            f"[run_property_validation] mechanism={mechanism_name}, "
            f"cases={total_cases}, N4={N4}, n4_generate={n4_gen}, "
            f"max_format_retries={max_format_retries}, max_workers={max_workers}"
        )

        property_results: List[Dict[str, Any]] = []
        prop_failure_count = 0
        skipped_runs: List[Dict[str, Any]] = []
        skipped_cases: List[Dict[str, Any]] = []

        for seq_idx, case in enumerate(property_cases):
            if (seq_idx + 1) % 10 == 0 or seq_idx == 0 or seq_idx + 1 == total_cases:
                self.logger_module.log_info(
                    f"[run_property_validation] progress {seq_idx + 1}/{total_cases} "
                    f"({100 * (seq_idx + 1) // total_cases}%)"
                )

            case_feedback_failures: List[Dict[str, Any]] = []
            try:
                all_batches = self._collect_case_runs(
                    case=case,
                    mechanism_name=mechanism_name,
                    N4=N4,
                    n4_gen=n4_gen,
                    max_workers=max_workers,
                    max_format_retries=max_format_retries,
                    case_feedback_failures=case_feedback_failures,
                    skipped_runs=skipped_runs,
                )

                if case_feedback_failures and any(len(b) < N4 for b in all_batches):
                    raise FeedbackComplianceError("feedback discarded and a required batch has fewer than N4 runs")

                original_batch = all_batches[case.original_idx]
                remaining_perturbed = [b for i, b in enumerate(all_batches) if i != case.original_idx]

                if case_feedback_failures and not original_batch:
                    raise FeedbackComplianceError("feedback discarded and original-bid batch is missing")

                property_results.append(
                    {
                        "case_index": case.case_id,
                        "original_results": original_batch,
                        "perturbed_results": remaining_perturbed,
                        "original_bid": case.original_bid,
                        "selected_ad_idx": case.target_ad_idx,
                        "target_ad_id": case.target_ad_id,
                    }
                )
            except Exception as e:
                skipped_cases.append({"case_index": case.case_id, "reason": str(e)})
                prop_failure_count += 1
                self.logger_module.log_error(
                    f"[run_property_validation] case {case.case_id} failed: {e}"
                )

        if prop_failure_count > 0:
            self.logger_module.log_error(
                f"[run_property_validation] {prop_failure_count}/{total_cases} cases failed"
            )

        self.property_selection = {
            "requested": total_cases,
            "retained": len(property_results),
            "skipped": total_cases - len(property_results),
            "reasons": skipped_cases,
            "skipped_runs": skipped_runs,
        }
        if not property_results:
            self._save_empty_selection("property", mechanism_name, self.property_selection)
            raise ValueError(f"No valid property cases: {self.property_selection}")

        vf_utility_data = self._compute_vf_utility_data(
            mechanism_name, property_results, property_cases
        )
        property_case_intermediates = self.evaluator_module.compute_property_intermediates(
            property_results, vf_utility_data=vf_utility_data
        )
        property_metrics = self.evaluator_module.aggregate_property_metrics(property_case_intermediates)

        self.logger_module.log_evaluation_result(
            {"mechanism": mechanism_name, "property_metrics": property_metrics}
        )

        return {
            "selection": self.property_selection,
            "property_results": property_results,
            "property_metrics": property_metrics,
            "property_case_intermediates": property_case_intermediates,
            "complete": len(property_results) == total_cases
            and all(
                len(r["original_results"]) >= N4
                and all(len(batch) >= N4 for batch in r["perturbed_results"])
                for r in property_results
            ),
        }

    def _run_single_property_auction(
        self,
        sample: Sample,
        mechanism_name: str,
        target_ad_id: str,
        max_format_retries: int = 0,
        scenario_id: str = None,
        seed_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run one auction + User-LLM feedback call with bounded format retries."""
        mechanism = self.mechanism_module.get_mechanism(mechanism_name)
        run_seed = self._get_run_seed()
        eff_seed_key = seed_key or scenario_id or sample.query.query_id

        last_format_error = None
        for attempt in range(max_format_retries + 1):
            params = {
                "scenario_id": scenario_id,
                "seed_key": eff_seed_key,
                "run_seed": run_seed,
                "attempt": attempt,
                "seed": derive_seed(run_seed, eff_seed_key, "ad", attempt),
            }
            auction_result = self.mechanism_module.run_single_auction(sample, mechanism_name, params)
            fusion_ads = auction_result["fusion_ads"]
            payment_vector = auction_result["payment_vector"]
            if mechanism.validate_format(fusion_ads, sample):
                break
            last_format_error = f"format non-compliant (attempt {attempt + 1}/{max_format_retries + 1})"
        else:
            raise FormatRetryExhausted(
                f"format validation failed after {max_format_retries} retries: {last_format_error}"
            )

        eval_result = {
            "sample": sample,
            "fusion_ads": fusion_ads,
            "payment_vector": payment_vector,
            "format_valid": True,
            "scenario_id": scenario_id,
            "seed_key": eff_seed_key,
            "run_seed": run_seed,
        }
        user_behavior = self.user_llm_module.generate_behavior_feedback(eval_result)

        return {
            "fusion_ads": fusion_ads,
            "payment_vector": payment_vector,
            "target_ad_id": target_ad_id,
            "click_vector": user_behavior.click_vector,
            "read_depth": user_behavior.read_depth,
            "raw_feedback": user_behavior.raw_feedback,
            "scenario_id": scenario_id,
        }

    def _compute_vf_utility_data(
        self,
        mechanism_name: str,
        property_results: List[Dict[str, Any]],
        property_cases: List[PropertyCase],
    ) -> Dict[int, Dict[str, Any]]:
        """Compute reward-function utility per case for mechanisms supporting VF analysis (e.g., MOSAIC)."""
        mechanism = self.mechanism_module.get_mechanism(mechanism_name)
        if not hasattr(mechanism, "compute_vf_utilities"):
            return {}

        case_map = {case.case_id: case for case in property_cases}
        vf_data: Dict[int, Dict[str, Any]] = {}

        for ridx, result in enumerate(property_results):
            case = case_map.get(result.get("case_index"))
            if case is None:
                continue
            orig_vf = mechanism.compute_vf_utilities(case.original_sample)
            if orig_vf is None or case.target_ad_idx >= len(orig_vf):
                continue

            true_bids = {case.target_ad_idx: case.original_bid}
            perturbed_vf_utilities = []
            for p_idx, p_sample in enumerate(case.perturbed_samples):
                if p_idx == case.original_idx:
                    continue
                pvf = mechanism.compute_vf_utilities(p_sample, true_bids=true_bids)
                if pvf is not None and case.target_ad_idx < len(pvf):
                    perturbed_vf_utilities.append(pvf[case.target_ad_idx])
                else:
                    perturbed_vf_utilities.append(None)

            vf_data[ridx] = {
                "original_vf_utility": orig_vf[case.target_ad_idx],
                "perturbed_vf_utilities": perturbed_vf_utilities,
            }

        if vf_data:
            self.logger_module.log_info(
                f"[_compute_vf_utility_data] computed VF utility for {len(vf_data)} cases"
            )
        return vf_data

    # ────────────────────────── Full Benchmark Orchestration ──────────────────────────

    def run_full_benchmark(
        self,
        mechanism_name: str,
        efficiency_data_path: str = None,
        property_data_path: str = None,
        N4: int = 20,
        max_eval_samples: int = None,
        save_results: bool = True,
        max_workers: int = 1,
        n4_generate: int = None,
        max_format_retries: int = 0,
        eval_mode: str = "both",
        test_set: List[Sample] = None,
        property_cases: List[PropertyCase] = None,
        output_dir: str = None,
    ) -> Dict[str, Any]:
        """Run efficiency evaluation, property validation, or both."""
        if eval_mode not in ("efficiency", "property", "both"):
            raise ValueError(f"eval_mode must be 'efficiency', 'property' or 'both', got: {eval_mode}")

        run_efficiency = eval_mode in ("efficiency", "both")
        run_property = eval_mode in ("property", "both")

        if run_efficiency and test_set is None:
            if not efficiency_data_path:
                raise ValueError("efficiency_data_path or test_set is required for efficiency evaluation")
            test_set = self.dataset_module.load_dataset(efficiency_data_path)

        if run_property and property_cases is None:
            if not property_data_path:
                raise ValueError("property_data_path or property_cases is required for property validation")
            property_cases = self.dataset_module.load_property_dataset(property_data_path)

        efficiency_result = None
        property_result = None

        if run_efficiency:
            self.logger_module.log_info("[run_full_benchmark] ===== Phase 1: efficiency evaluation =====")
            efficiency_result = self.run_evaluation(
                mechanism_name, test_set, max_eval_samples, max_workers=max_workers
            )
            self.logger_module.log_info("[run_full_benchmark] efficiency evaluation completed")

        if run_property:
            self.logger_module.log_info("[run_full_benchmark] ===== Phase 2: property validation =====")
            property_result = self.run_property_validation(
                mechanism_name,
                property_cases,
                N4=N4,
                max_workers=max_workers,
                n4_generate=n4_generate,
                max_format_retries=max_format_retries,
            )
            self.logger_module.log_info("[run_full_benchmark] property validation completed")

        if save_results:
            output_dir = output_dir or f"results/{mechanism_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            saver = ResultSaver(output_dir)
            saver.save_selection_counts(
                {
                    "efficiency": efficiency_result.get("selection") if efficiency_result else None,
                    "property": property_result.get("selection") if property_result else None,
                },
                mechanism_name,
            )

            if efficiency_result:
                saver.save_mechanism_responses(efficiency_result["evaluation_results"], mechanism_name)
                saver.save_user_feedback(efficiency_result["evaluation_results"], mechanism_name)
                saver.save_efficiency_intermediates(
                    efficiency_result["evaluation_results"],
                    efficiency_result["efficiency_metrics"],
                    mechanism_name,
                )
                efficiency_summary = self.evaluator_module.compute_efficiency_summary(
                    efficiency_result["evaluation_results"]
                )
                saver.save_efficiency_summary_table(efficiency_summary, mechanism_name)

            if property_result:
                saver.save_property_intermediates(
                    property_result["property_results"],
                    property_result["property_metrics"],
                    property_result["property_case_intermediates"],
                    mechanism_name,
                )
                property_summary = self.evaluator_module.compute_property_summary(
                    property_result["property_results"],
                    property_result.get("property_case_intermediates"),
                )
                saver.save_property_summary_table(property_summary, mechanism_name)

        if (
            efficiency_result
            and property_result
            and efficiency_result.get("complete")
            and property_result.get("complete")
        ):
            self.leaderboard_module.register_mechanism_result(
                mechanism_name,
                efficiency_result["efficiency_metrics"],
                property_result["property_metrics"],
            )

        return {"efficiency": efficiency_result, "property": property_result}
