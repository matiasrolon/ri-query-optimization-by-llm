# -*- coding: utf-8 -*-
"""
Analyzer module for benchmark CSV results.

Processes per-query retrieval metrics and timing breakdowns for PRF vs LLM,
extracting gain/loss profiles, time distributions, and lexicon filtering metrics.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from typing import Any
import pandas as pd
import numpy as np


@dataclass
class GainLossMetrics:
    """Summary of per-query reciprocal rank gains and losses."""
    total_queries: int
    improved_count: int
    improved_pct: float
    degraded_count: int
    degraded_pct: float
    neutral_count: int
    neutral_pct: float
    mean_delta: float
    median_delta: float
    std_delta: float
    max_gain: float
    max_loss: float
    net_wins: int
    positive_area: float
    negative_area: float
    net_area: float


@dataclass
class TimingBreakdown:
    """Mean and breakdown of execution times for a retrieval method."""
    method: str
    first_pass_mean: float
    first_pass_std: float
    text_fetch_mean: float
    text_fetch_std: float
    llm_inference_mean: float
    llm_inference_std: float
    second_pass_mean: float
    second_pass_std: float
    total_time_mean: float
    total_time_std: float
    # Relative percentages
    first_pass_pct: float
    text_fetch_pct: float
    llm_inference_pct: float
    second_pass_pct: float
    total_time_sum: float = 0.0


@dataclass
class LexiconFilterMetrics:
    """Statistics on LLM candidate terms proposed vs kept (lexicon filter)."""
    has_term_data: bool
    q_terms_original_mean: float
    q_terms_expanded_mean: float
    n_terms_proposed_mean: float
    n_terms_kept_mean: float
    n_terms_discarded_mean: float
    total_proposed: int
    total_kept: int
    total_discarded: int
    survival_rate_pct: float
    hallucination_rate_pct: float
    # Breakdown by rejection reason
    has_breakdown: bool = False
    total_rejected_stopword: int = 0
    total_rejected_duplicate: int = 0
    total_rejected_lexicon: int = 0
    total_rejected_truncated: int = 0
    rejected_stopword_pct: float = 0.0
    rejected_duplicate_pct: float = 0.0
    rejected_lexicon_pct: float = 0.0
    rejected_truncated_pct: float = 0.0


@dataclass
class AttemptsMetrics:
    """Statistics on LLM expansion attempts and timeouts."""
    total_queries: int
    attempts_1_count: int
    attempts_2_count: int
    attempts_3_count: int
    attempts_3_success_count: int = 0
    attempts_3_failed_count: int = 0
    attempts_0_count: int = 0
    attempts_1_pct: float = 0.0
    attempts_2_pct: float = 0.0
    attempts_3_pct: float = 0.0
    attempts_3_success_pct: float = 0.0
    attempts_3_failed_pct: float = 0.0
    timeouts_count: int = 0
    timeouts_pct: float = 0.0
    mean_time_attempt_1: float = 0.0
    mean_time_attempt_2: float = 0.0
    mean_time_attempt_3: float = 0.0


@dataclass
class AnalysisMetrics:
    """Aggregated analysis results from a benchmark CSV file."""
    source_file: str
    file_stem: str
    total_rows: int
    llm_query_count: int
    prf_query_count: int
    common_query_count: int
    
    # Core highlights
    mean_inference_time_seconds: float
    mrr_llm_mean: float
    mrr_prf_mean: float
    mrr_diff: float
    mrr_relative_gain_pct: float
    
    # Sub-metrics
    gain_loss: GainLossMetrics
    timings_llm: TimingBreakdown
    timings_prf: TimingBreakdown
    lexicon: LexiconFilterMetrics
    attempts: AttemptsMetrics | None = None

    # MRR breakdown: all queries (including unexpanded) vs expanded queries only
    mrr_bm25_mean: float = 0.0
    mrr_llm_all_mean: float = 0.0
    mrr_llm_expanded_mean: float = 0.0
    mrr_prf_all_mean: float = 0.0
    mrr_prf_expanded_mean: float = 0.0
    mrr_diff_all: float = 0.0
    mrr_relative_gain_all_pct: float = 0.0
    mrr_diff_expanded: float = 0.0
    mrr_relative_gain_expanded_pct: float = 0.0
    llm_expanded_count: int = 0
    llm_unexpanded_count: int = 0
    prf_expanded_count: int = 0
    prf_unexpanded_count: int = 0
    timings_bm25: TimingBreakdown | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert metrics to a serializable dictionary."""
        return asdict(self)


class BenchmarkAnalyzer:
    """
    Parses and analyzes a benchmark results CSV file.
    """

    def __init__(self, file_path: str):
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"El archivo especificado no existe: {file_path}")
        self.file_path = os.path.abspath(file_path)
        self.file_stem = os.path.splitext(os.path.basename(file_path))[0]
        self._df: pd.DataFrame | None = None
        self._bm25_df: pd.DataFrame | None = None
        self._llm_df: pd.DataFrame | None = None
        self._prf_df: pd.DataFrame | None = None
        self._merged_df: pd.DataFrame | None = None

    def load_and_preprocess(self) -> pd.DataFrame:
        """Load CSV and normalize column and method names."""
        df = pd.read_csv(self.file_path)

        # Standardize column names (lowercase and strip)
        df.columns = [c.lower().strip() for c in df.columns]

        # Handle alias columns for query id
        if "queryid" not in df.columns and "qid" in df.columns:
            df["queryid"] = df["qid"]

        # Handle alias columns for proposed and kept terms
        if "n_terms_proposed" not in df.columns:
            for alt in ["q_terms_proposed", "terms_proposed", "n_proposed"]:
                if alt in df.columns:
                    df["n_terms_proposed"] = df[alt]
                    break

        if "n_terms_kept" not in df.columns:
            for alt in ["q_terms_kept", "terms_kept", "n_kept"]:
                if alt in df.columns:
                    df["n_terms_kept"] = df[alt]
                    break

        # Standardize method string
        if "method" in df.columns:
            df["method_norm"] = df["method"].astype(str).str.lower().str.strip()
        else:
            raise ValueError("El archivo CSV no contiene la columna requerida 'method'.")

        # Ensure mrr is numeric (empty strings or NaNs become np.nan)
        if "mrr" in df.columns:
            df["mrr"] = pd.to_numeric(df["mrr"], errors="coerce")

        self._df = df

        # Filter BM25, LLM and PRF
        self._bm25_df = df[df["method_norm"] == "bm25"].copy()
        self._llm_df = df[df["method_norm"] == "llm"].copy()
        self._prf_df = df[df["method_norm"].isin(["prf", "prfc", "prf_classic"])].copy()

        if self._llm_df.empty:
            raise ValueError("No se encontraron registros para el método 'llm' en el archivo.")
        if self._prf_df.empty:
            raise ValueError("No se encontraron registros para el método 'prf'/'prfc' en el archivo.")

        # Ensure queryid is string
        if not self._bm25_df.empty:
            self._bm25_df["queryid"] = self._bm25_df["queryid"].astype(str)
        self._llm_df["queryid"] = self._llm_df["queryid"].astype(str)
        self._prf_df["queryid"] = self._prf_df["queryid"].astype(str)

        # Build BM25 lookup for queries where mrr was left empty because query stayed unchanged
        bm25_mrr_map: dict[str, float] = {}
        if not self._bm25_df.empty and "mrr" in self._bm25_df.columns:
            bm25_mrr_map = dict(zip(self._bm25_df["queryid"], self._bm25_df["mrr"]))

        # Compute mrr_all (including unexpanded queries) and mrr_expanded (only n_terms_kept > 0)
        self._llm_df["mrr_all"] = self._llm_df["mrr"].copy()
        if bm25_mrr_map:
            missing_llm = self._llm_df["mrr_all"].isna()
            self._llm_df.loc[missing_llm, "mrr_all"] = (
                self._llm_df.loc[missing_llm, "queryid"].map(bm25_mrr_map)
            )
        self._llm_df["mrr_expanded"] = self._llm_df["mrr_all"].copy()
        if "n_terms_kept" in self._llm_df.columns:
            self._llm_df.loc[self._llm_df["n_terms_kept"].fillna(0) <= 0, "mrr_expanded"] = np.nan

        self._prf_df["mrr_all"] = self._prf_df["mrr"].copy()
        if bm25_mrr_map:
            missing_prf = self._prf_df["mrr_all"].isna()
            self._prf_df.loc[missing_prf, "mrr_all"] = (
                self._prf_df.loc[missing_prf, "queryid"].map(bm25_mrr_map)
            )
        # Filter PRF expanded MRR to the exact same queryids that LLM expanded
        # so both methods are compared over the identical query subset.
        llm_expanded_qids = set(
            self._llm_df.loc[self._llm_df["mrr_expanded"].notna(), "queryid"]
        )
        self._prf_df["mrr_expanded"] = self._prf_df["mrr_all"].copy()
        self._prf_df.loc[~self._prf_df["queryid"].isin(llm_expanded_qids), "mrr_expanded"] = np.nan

        # In LLM, queries where n_terms_kept == 0 stayed as the original query
        # and should be excluded from expanded-only gain/loss evaluation
        if "n_terms_kept" in self._llm_df.columns:
            self._llm_df.loc[self._llm_df["n_terms_kept"] == 0, "mrr"] = np.nan

        # Merge on queryid to compare query by query
        merged = pd.merge(
            self._llm_df,
            self._prf_df,
            on="queryid",
            suffixes=("_llm", "_prf")
        )
        merged["delta_rr"] = merged["mrr_llm"] - merged["mrr_prf"]
        self._merged_df = merged

        return df

    def compute_gain_loss_metrics(self) -> GainLossMetrics:
        """Compute query-by-query Reciprocal Rank gain/loss statistics."""
        if self._merged_df is None:
            self.load_and_preprocess()

        merged = self._merged_df
        # Drop rows where delta_rr is NaN (queries excluded from MRR)
        valid_merged = merged.dropna(subset=["delta_rr"])
        delta = valid_merged["delta_rr"]
        total = len(delta)
        if total == 0:
            raise ValueError("No hay consultas coincidentes entre LLM y PRF con delta_rr válido.")

        eps = 1e-7
        improved = delta > eps
        degraded = delta < -eps
        neutral = delta.abs() <= eps

        imp_count = int(improved.sum())
        deg_count = int(degraded.sum())
        neu_count = int(neutral.sum())

        pos_area = float(delta[improved].sum())
        neg_area = float(delta[degraded].abs().sum())

        return GainLossMetrics(
            total_queries=total,
            improved_count=imp_count,
            improved_pct=round((imp_count / total) * 100, 2),
            degraded_count=deg_count,
            degraded_pct=round((deg_count / total) * 100, 2),
            neutral_count=neu_count,
            neutral_pct=round((neu_count / total) * 100, 2),
            mean_delta=float(delta.mean()),
            median_delta=float(delta.median()),
            std_delta=float(delta.std()),
            max_gain=float(delta.max()),
            max_loss=float(delta.min()),
            net_wins=imp_count - deg_count,
            positive_area=round(pos_area, 4),
            negative_area=round(neg_area, 4),
            net_area=round(pos_area - neg_area, 4),
        )

    def _compute_timing_breakdown(self, df_sub: pd.DataFrame, method_name: str) -> TimingBreakdown:
        """Compute execution time component statistics."""
        t_first = df_sub.get("time_first_pass", pd.Series(0.0, index=df_sub.index))
        t_fetch = df_sub.get("time_text_fetch", pd.Series(0.0, index=df_sub.index))
        t_llm = df_sub.get("time_llm", pd.Series(0.0, index=df_sub.index))
        t_second = df_sub.get("time_second_pass", pd.Series(0.0, index=df_sub.index))
        t_total = df_sub.get("time_seconds", t_first + t_fetch + t_llm + t_second)

        total_mean = float(t_total.mean()) if not t_total.empty else 0.0
        total_sum = float(t_total.sum()) if not t_total.empty else 0.0
        first_mean = float(t_first.mean()) if not t_first.empty else 0.0
        fetch_mean = float(t_fetch.mean()) if not t_fetch.empty else 0.0
        llm_mean = float(t_llm.mean()) if not t_llm.empty else 0.0
        second_mean = float(t_second.mean()) if not t_second.empty else 0.0

        denom = total_mean if total_mean > 0 else 1.0

        return TimingBreakdown(
            method=method_name,
            first_pass_mean=round(first_mean, 5),
            first_pass_std=round(float(t_first.std()), 5) if len(t_first) > 1 else 0.0,
            text_fetch_mean=round(fetch_mean, 5),
            text_fetch_std=round(float(t_fetch.std()), 5) if len(t_fetch) > 1 else 0.0,
            llm_inference_mean=round(llm_mean, 5),
            llm_inference_std=round(float(t_llm.std()), 5) if len(t_llm) > 1 else 0.0,
            second_pass_mean=round(second_mean, 5),
            second_pass_std=round(float(t_second.std()), 5) if len(t_second) > 1 else 0.0,
            total_time_mean=round(total_mean, 5),
            total_time_std=round(float(t_total.std()), 5) if len(t_total) > 1 else 0.0,
            first_pass_pct=round((first_mean / denom) * 100, 2),
            text_fetch_pct=round((fetch_mean / denom) * 100, 2),
            llm_inference_pct=round((llm_mean / denom) * 100, 2),
            second_pass_pct=round((second_mean / denom) * 100, 2),
            total_time_sum=round(total_sum, 4),
        )

    def compute_lexicon_filter_metrics(self) -> LexiconFilterMetrics:
        """Compute term filtering, survival, and hallucination metrics for LLM."""
        if self._llm_df is None:
            self.load_and_preprocess()

        llm = self._llm_df
        has_data = ("n_terms_proposed" in llm.columns and "n_terms_kept" in llm.columns)

        if not has_data:
            return LexiconFilterMetrics(
                has_term_data=False,
                q_terms_original_mean=float(llm.get("q_terms_original", pd.Series(0.0)).mean()),
                q_terms_expanded_mean=float(llm.get("q_terms_expanded", pd.Series(0.0)).mean()),
                n_terms_proposed_mean=0.0,
                n_terms_kept_mean=0.0,
                n_terms_discarded_mean=0.0,
                total_proposed=0,
                total_kept=0,
                total_discarded=0,
                survival_rate_pct=0.0,
                hallucination_rate_pct=0.0,
            )

        orig_mean = float(llm.get("q_terms_original", pd.Series(0.0)).mean())
        exp_mean = float(llm.get("q_terms_expanded", pd.Series(0.0)).mean())

        prop_sum = int(llm["n_terms_proposed"].sum())
        kept_sum = int(llm["n_terms_kept"].sum())
        disc_sum = max(0, prop_sum - kept_sum)

        prop_mean = float(llm["n_terms_proposed"].mean())
        kept_mean = float(llm["n_terms_kept"].mean())
        disc_mean = max(0.0, prop_mean - kept_mean)

        survival_rate = (kept_sum / prop_sum * 100.0) if prop_sum > 0 else 0.0
        hallucination_rate = (disc_sum / prop_sum * 100.0) if prop_sum > 0 else 0.0

        has_breakdown = any(
            c in llm.columns
            for c in ["n_rejected_stopword", "n_rejected_duplicate", "n_rejected_lexicon", "n_rejected_truncated"]
        )
        tot_stop = int(llm["n_rejected_stopword"].sum()) if "n_rejected_stopword" in llm.columns else 0
        tot_dup = int(llm["n_rejected_duplicate"].sum()) if "n_rejected_duplicate" in llm.columns else 0
        tot_lex = int(llm["n_rejected_lexicon"].sum()) if "n_rejected_lexicon" in llm.columns else 0
        tot_trunc = int(llm["n_rejected_truncated"].sum()) if "n_rejected_truncated" in llm.columns else 0

        stop_pct = (tot_stop / prop_sum * 100.0) if prop_sum > 0 else 0.0
        dup_pct = (tot_dup / prop_sum * 100.0) if prop_sum > 0 else 0.0
        lex_pct = (tot_lex / prop_sum * 100.0) if prop_sum > 0 else 0.0
        trunc_pct = (tot_trunc / prop_sum * 100.0) if prop_sum > 0 else 0.0

        return LexiconFilterMetrics(
            has_term_data=True,
            q_terms_original_mean=round(orig_mean, 2),
            q_terms_expanded_mean=round(exp_mean, 2),
            n_terms_proposed_mean=round(prop_mean, 2),
            n_terms_kept_mean=round(kept_mean, 2),
            n_terms_discarded_mean=round(disc_mean, 2),
            total_proposed=prop_sum,
            total_kept=kept_sum,
            total_discarded=disc_sum,
            survival_rate_pct=round(survival_rate, 2),
            hallucination_rate_pct=round(hallucination_rate, 2),
            has_breakdown=has_breakdown,
            total_rejected_stopword=tot_stop,
            total_rejected_duplicate=tot_dup,
            total_rejected_lexicon=tot_lex,
            total_rejected_truncated=tot_trunc,
            rejected_stopword_pct=round(stop_pct, 2),
            rejected_duplicate_pct=round(dup_pct, 2),
            rejected_lexicon_pct=round(lex_pct, 2),
            rejected_truncated_pct=round(trunc_pct, 2),
        )

    def analyze(self) -> AnalysisMetrics:
        """Run complete analysis and return aggregated metrics."""
        self.load_and_preprocess()

        gain_loss = self.compute_gain_loss_metrics()
        timings_llm = self._compute_timing_breakdown(self._llm_df, "LLM")
        timings_prf = self._compute_timing_breakdown(self._prf_df, "PRF")
        timings_bm25 = (
            self._compute_timing_breakdown(self._bm25_df, "BM25")
            if self._bm25_df is not None and not self._bm25_df.empty
            else None
        )
        lexicon = self.compute_lexicon_filter_metrics()
        attempts = self.compute_attempts_metrics()

        mrr_bm25 = (
            float(self._bm25_df["mrr"].dropna().mean())
            if self._bm25_df is not None and not self._bm25_df.empty and self._bm25_df["mrr"].notna().any()
            else 0.0
        )

        llm_all_s = self._llm_df["mrr_all"].dropna()
        llm_exp_s = self._llm_df["mrr_expanded"].dropna()
        prf_all_s = self._prf_df["mrr_all"].dropna()
        prf_exp_s = self._prf_df["mrr_expanded"].dropna()

        mrr_llm_all = float(llm_all_s.mean()) if not llm_all_s.empty else 0.0
        mrr_llm_exp = float(llm_exp_s.mean()) if not llm_exp_s.empty else 0.0
        mrr_prf_all = float(prf_all_s.mean()) if not prf_all_s.empty else 0.0
        mrr_prf_exp = float(prf_exp_s.mean()) if not prf_exp_s.empty else 0.0

        llm_exp_count = int(len(llm_exp_s))
        llm_unexp_count = int(len(self._llm_df) - llm_exp_count)
        if "n_terms_kept" in self._prf_df.columns:
            prf_exp_count = int((self._prf_df["n_terms_kept"].fillna(0) > 0).sum())
        else:
            prf_exp_count = int(len(prf_exp_s))
        prf_unexp_count = int(len(self._prf_df) - prf_exp_count)

        mrr_diff_all = mrr_llm_all - mrr_prf_all
        mrr_gain_all_pct = (mrr_diff_all / mrr_prf_all * 100.0) if mrr_prf_all > 0 else 0.0

        mrr_diff_exp = mrr_llm_exp - mrr_prf_exp
        mrr_gain_exp_pct = (mrr_diff_exp / mrr_prf_exp * 100.0) if mrr_prf_exp > 0 else 0.0

        mrr_llm = mrr_llm_exp
        mrr_prf = mrr_prf_exp
        mrr_diff = mrr_llm - mrr_prf
        mrr_gain_pct = ((mrr_diff) / mrr_prf * 100.0) if mrr_prf > 0 else 0.0

        valid_common = len(self._merged_df.dropna(subset=["delta_rr"])) if self._merged_df is not None else 0

        return AnalysisMetrics(
            source_file=self.file_path,
            file_stem=self.file_stem,
            total_rows=len(self._df),
            llm_query_count=len(self._llm_df),
            prf_query_count=len(self._prf_df),
            common_query_count=valid_common,
            mean_inference_time_seconds=timings_llm.llm_inference_mean,
            mrr_llm_mean=round(mrr_llm, 4),
            mrr_prf_mean=round(mrr_prf, 4),
            mrr_diff=round(mrr_diff, 4),
            mrr_relative_gain_pct=round(mrr_gain_pct, 2),
            gain_loss=gain_loss,
            timings_llm=timings_llm,
            timings_prf=timings_prf,
            lexicon=lexicon,
            attempts=attempts,
            mrr_bm25_mean=round(mrr_bm25, 4),
            mrr_llm_all_mean=round(mrr_llm_all, 4),
            mrr_llm_expanded_mean=round(mrr_llm_exp, 4),
            mrr_prf_all_mean=round(mrr_prf_all, 4),
            mrr_prf_expanded_mean=round(mrr_prf_exp, 4),
            mrr_diff_all=round(mrr_diff_all, 4),
            mrr_relative_gain_all_pct=round(mrr_gain_all_pct, 2),
            mrr_diff_expanded=round(mrr_diff_exp, 4),
            mrr_relative_gain_expanded_pct=round(mrr_gain_exp_pct, 2),
            llm_expanded_count=llm_exp_count,
            llm_unexpanded_count=llm_unexp_count,
            prf_expanded_count=prf_exp_count,
            prf_unexpanded_count=prf_unexp_count,
            timings_bm25=timings_bm25,
        )

    def compute_attempts_metrics(self) -> AttemptsMetrics:
        """Compute distribution of LLM attempts and timeouts."""
        llm = self._llm_df
        if llm is None or llm.empty:
            return AttemptsMetrics(0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0)

        # Determine attempts per query
        if "llm_attempts" in llm.columns and llm["llm_attempts"].notna().any() and (llm["llm_attempts"] > 0).any():
            attempts_series = llm["llm_attempts"].fillna(1).astype(int)
        else:
            # Infer for benchmark datasets that did not record llm_attempts explicitly
            def _infer(row: pd.Series) -> int:
                if row.get("time_llm", 0.0) == 0.0:
                    return 0
                if row.get("n_terms_kept", 0) == 0:
                    return 3
                rej = (
                    row.get("n_rejected_stopword", 0)
                    + row.get("n_rejected_duplicate", 0)
                    + row.get("n_rejected_lexicon", 0)
                )
                if rej == 0:
                    return 1
                elif rej == 1:
                    return 2
                else:
                    return 3

            attempts_series = llm.apply(_infer, axis=1)

        total = len(llm)
        c0 = int((attempts_series == 0).sum())
        c1 = int((attempts_series == 1).sum())
        c2 = int((attempts_series == 2).sum())

        mask_3 = attempts_series >= 3
        kept_col = llm["n_terms_kept"] if "n_terms_kept" in llm.columns else pd.Series(1, index=llm.index)
        c3_succ = int((mask_3 & (kept_col > 0)).sum())
        c3_fail = int((mask_3 & (kept_col == 0)).sum())
        c3 = c3_succ + c3_fail

        p1 = (c1 / total * 100.0) if total > 0 else 0.0
        p2 = (c2 / total * 100.0) if total > 0 else 0.0
        p3 = (c3 / total * 100.0) if total > 0 else 0.0
        p3_succ = (c3_succ / total * 100.0) if total > 0 else 0.0
        p3_fail = (c3_fail / total * 100.0) if total > 0 else 0.0

        # Timeouts: requests exceeding 120s
        timeout_threshold = 120.0
        timeouts = int((llm["time_seconds"] >= timeout_threshold).sum()) if "time_seconds" in llm.columns else 0
        timeout_pct = (timeouts / total * 100.0) if total > 0 else 0.0

        time_col = "time_llm" if "time_llm" in llm.columns else "time_seconds"
        t1 = float(llm[attempts_series == 1][time_col].mean()) if c1 > 0 else 0.0
        t2 = float(llm[attempts_series == 2][time_col].mean()) if c2 > 0 else 0.0
        t3 = float(llm[attempts_series >= 3][time_col].mean()) if c3 > 0 else 0.0

        return AttemptsMetrics(
            total_queries=total,
            attempts_1_count=c1,
            attempts_2_count=c2,
            attempts_3_count=c3,
            attempts_3_success_count=c3_succ,
            attempts_3_failed_count=c3_fail,
            attempts_0_count=c0,
            attempts_1_pct=round(p1, 2),
            attempts_2_pct=round(p2, 2),
            attempts_3_pct=round(p3, 2),
            attempts_3_success_pct=round(p3_succ, 2),
            attempts_3_failed_pct=round(p3_fail, 2),
            timeouts_count=timeouts,
            timeouts_pct=round(timeout_pct, 2),
            mean_time_attempt_1=round(t1, 4),
            mean_time_attempt_2=round(t2, 4),
            mean_time_attempt_3=round(t3, 4),
        )

    @property
    def merged_df(self) -> pd.DataFrame:
        if self._merged_df is None:
            self.load_and_preprocess()
        return self._merged_df

    @property
    def llm_df(self) -> pd.DataFrame:
        if self._llm_df is None:
            self.load_and_preprocess()
        return self._llm_df

    @property
    def prf_df(self) -> pd.DataFrame:
        if self._prf_df is None:
            self.load_and_preprocess()
        return self._prf_df
