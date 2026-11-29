#!/usr/bin/env python3
"""Regenerate the paper's numbers, tables and figures from the released data (`make figures`).

  python3 tools/make_figures.py [--manifest data/manifest.csv] [--out runs/figures]

Each entry below is one result of the paper: an id, a kind (number, table or figure), a manifest
query and the generator in latmpc.analysis that computes it. The query selects manifest rows
(`column=value` conditions joined by `;`, a value may list alternatives with `|`), and the
generator is called with those rows:
  number -> fn(rows, id) returns (value, [run_id, ...])
  table  -> fn(rows, id, out/<id>.tex) returns [run_id, ...]
  figure -> fn(rows, id, out/<id>.pdf) returns [run_id, ...]
Writes out/results.tex with one `\\defresult{id}{value}{run ids}` line per entry (the macro format
the paper reads), plus the tables and figures. An entry whose generator fails or finds no rows is
written as `\\tbd{id}` and reported; the exit status is 1 if any entry is TBD. Standard library
plus this package (matplotlib for the figures). docs/REPRODUCE.md explains what the data holds.
"""
from __future__ import annotations
import argparse, csv, importlib, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# id: (kind, query, generator). The paper's text cites a subset; every entry is regenerated.
ENTRIES = {
    'tab_openloop': ('table', 'kind=eval', 'latmpc.analysis.paper:openloop_table'),
    'openloop_jepa_pos_k60': ('number', 'kind=eval;model=jepa_p2', 'latmpc.analysis.paper:openloop_pos_k60'),
    'openloop_pred_pos_k60': ('number', 'kind=eval;model=pred', 'latmpc.analysis.paper:openloop_pos_k60'),
    'openloop_jepa_p4_pos_k60': ('number', 'kind=eval;model=jepa_p4', 'latmpc.analysis.paper:openloop_pos_k60'),
    'openloop_nominal_mhat_pos_k60': ('number', 'kind=eval;model=nominal_mhat', 'latmpc.analysis.paper:openloop_pos_k60'),
    'openloop_nominal_pos_k60': ('number', 'kind=eval;model=nominal', 'latmpc.analysis.paper:openloop_pos_k60'),
    'plant_rt_orin_v1': ('number', 'kind=episode;clock=LIVE', 'latmpc.analysis.paper_prereg:plant_rt_orin_v1'),
    'plant_rt_other_v1': ('number', 'kind=episode;clock=LIVE', 'latmpc.analysis.paper_prereg:plant_rt_other_v1'),
    'plant_rt_orin_a4': ('number', 'kind=episode;clock=LIVE', 'latmpc.analysis.paper_prereg:plant_rt_orin_a4'),
    'tab_esc2_scorecard': ('table', 'kind=episode', 'latmpc.analysis.paper_prereg:esc2_scorecard_table'),
    'sim_s64_zero_delay': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:sim_s64_zero_delay'),
    'sim_small_s_zero_delay': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:sim_small_s_zero_delay'),
    'sim_large_s_zero_delay': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:sim_large_s_zero_delay'),
    'sim_cliff_no_crash_lambda': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:sim_cliff_no_crash_lambda'),
    'sim_cliff_all_crash_lambda': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:sim_cliff_all_crash_lambda'),
    'sim_cliff_large_s_rows': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:sim_cliff_large_s_rows'),
    'plan_age_safe_ms': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_safe_ms'),
    'plan_age_safe_rows': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_safe_rows'),
    'plan_age_100ms': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_100ms'),
    'plan_age_150_160ms': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_150_160ms'),
    'plan_age_all_crash_ms': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_all_crash_ms'),
    'plan_age_first_full_ms': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_first_full_ms'),
    'plan_age_late_rows': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_late_rows'),
    'plan_age_100ms_from_latency': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_100ms_from_latency'),
    'replan100_zero_delay': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replan100_zero_delay'),
    'replan150_zero_delay': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replan150_zero_delay'),
    'replan_same_schedule': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replan_same_schedule'),
    'plan_age_hold_160ms': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_hold_160ms'),
    'plan_age_hold_safe_ms': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_hold_safe_ms'),
    'plan_age_v1_160ms': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_v1_160ms'),
    'plan_age_v1_safe_ms': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_v1_safe_ms'),
    'plan_age_esc_zero_delay': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_esc_zero_delay'),
    'plan_age_esc_100ms': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_esc_100ms'),
    'plan_age_exact_safe_ms': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_exact_safe_ms'),
    'plan_age_exact_150_160ms': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_exact_150_160ms'),
    'plan_age_exact_all_crash_ms': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:plan_age_exact_all_crash_ms'),
    'fig_plan_age': ('figure', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:fig_plan_age'),
    'replay_cells_esc2': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_cells_esc2'),
    'replay_cells_esc2_same_count': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_cells_esc2_same_count'),
    'replay_cells_esc2_fisher': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_cells_esc2_fisher'),
    'replay_skill_esc2': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_skill_esc2'),
    'replay_skill_esc2_per_s': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_skill_esc2_per_s'),
    'replay_5080_s64': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_5080_s64'),
    'replay_5080_large_s': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_5080_large_s'),
    'replay_5080_live_s64': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_5080_live_s64'),
    'replay_5080_live_large_s': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_5080_live_large_s'),
    'replay_5080_surv_ratio': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_5080_surv_ratio'),
    'replay_orin_cliff_live': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_orin_cliff_live'),
    'replay_orin_cliff_pred': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_orin_cliff_pred'),
    'replay_orin_cliff_lambda': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_orin_cliff_lambda'),
    'replay_orin_cliff_control_live': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_orin_cliff_control_live'),
    'replay_orin_cliff_control_pred': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_orin_cliff_control_pred'),
    'replay_orin_straddle_live_768': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_orin_straddle_live_768'),
    'replay_orin_straddle_pred_768': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_orin_straddle_pred_768'),
    'replay_orin_straddle_live_1024': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_orin_straddle_live_1024'),
    'replay_orin_straddle_pred_1024': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_orin_straddle_pred_1024'),
    'replay_orin_straddle_const_1024': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_orin_straddle_const_1024'),
    'replay_orin_straddle_lambda_1024': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_orin_straddle_lambda_1024'),
    'r1_inloop_live_768': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r1_inloop_live_768'),
    'r1_inloop_pred_768': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r1_inloop_pred_768'),
    'r1_inloop_live_1024': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r1_inloop_live_1024'),
    'r1_inloop_pred_1024': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r1_inloop_pred_1024'),
    'r1_inloop_const_1024': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r1_inloop_const_1024'),
    'r1_control_live': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r1_control_live'),
    'r1_cells_fisher': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r1_cells_fisher'),
    'r2_eager_live': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r2_eager_live'),
    'r2_eager_pred': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r2_eager_pred'),
    'r2_control_live': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r2_control_live'),
    'r2_control_pred': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r2_control_pred'),
    'replan_age_safe_rows': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replan_age_safe_rows'),
    'replan_rt5_lam5_crashes': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replan_rt5_lam5_crashes'),
    'replan_rt10_lam0_crashes': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replan_rt10_lam0_crashes'),
    'replan_rt10_lam1_crashes': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replan_rt10_lam1_crashes'),
    'replan_age_150_crashes': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replan_age_150_crashes'),
    'replan_age_fail_rows': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replan_age_fail_rows'),
    'replan_same_schedule_pairs': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replan_same_schedule_pairs'),
    'replan_age_safe_ms': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replan_age_safe_ms'),
    'replan_age_fail_ms': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replan_age_fail_ms'),
    'r1_const_cells_fisher': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r1_const_cells_fisher'),
    'r1_skill_replay': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r1_skill_replay'),
    'r1_skill_const': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r1_skill_const'),
    'r3_live_by_s': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r3_live_by_s'),
    'r3_pred_by_s': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r3_pred_by_s'),
    'r3_const_by_s': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r3_const_by_s'),
    'r3_cells_fisher': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r3_cells_fisher'),
    'r3_const_cells_fisher': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r3_const_cells_fisher'),
    'r3_brier_replay': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r3_brier_replay'),
    'r3_brier_constant': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r3_brier_constant'),
    'r3_drift_median': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r3_drift_median'),
    'r3_drift_range': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r3_drift_range'),
    'r3_drift_pairs': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r3_drift_pairs'),
    'r3_same_outcome': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r3_same_outcome'),
    'r1_brier_replay': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r1_brier_replay'),
    'r1_brier_constant': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r1_brier_constant'),
    'card_brier_replay': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:card_brier_replay'),
    'card_brier_constant': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:card_brier_constant'),
    'r10_live_by_s': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r10_live_by_s'),
    'r10_pred_by_s': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r10_pred_by_s'),
    'r10_const_by_s': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r10_const_by_s'),
    'r10_cells_fisher': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r10_cells_fisher'),
    'r10_lambda_range': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r10_lambda_range'),
    'r10_n_pairs': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:r10_n_pairs'),
    'tab_cliff_cells': ('table', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:cliff_cells_table'),
    'tab_replay_predictions': ('table', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:replay_predictions_table'),
    'cliff_pos_share_at_cliff': ('number', 'kind=episode;clock=CONSTANT', 'latmpc.analysis.paper_prereg:cliff_pos_share_at_cliff'),
    'cliff_tilt_share_past': ('number', 'kind=episode;clock=CONSTANT', 'latmpc.analysis.paper_prereg:cliff_tilt_share_past'),
    'cliff_surv_rmse_inside': ('number', 'kind=episode;clock=CONSTANT', 'latmpc.analysis.paper_prereg:cliff_surv_rmse_inside'),
    'cliff_surv_rmse_max_inside': ('number', 'kind=episode;clock=CONSTANT', 'latmpc.analysis.paper_prereg:cliff_surv_rmse_max_inside'),
    'cliff_surv_rmse_at_cliff': ('number', 'kind=episode;clock=CONSTANT', 'latmpc.analysis.paper_prereg:cliff_surv_rmse_at_cliff'),
    'cliff_surv_rmse_max_at_cliff': ('number', 'kind=episode;clock=CONSTANT', 'latmpc.analysis.paper_prereg:cliff_surv_rmse_max_at_cliff'),
    'cliff_surv_rmse_max_last_safe': ('number', 'kind=episode;clock=CONSTANT', 'latmpc.analysis.paper_prereg:cliff_surv_rmse_max_last_safe'),
    'fig_two_cliffs': ('figure', 'kind=episode', 'latmpc.analysis.paper_prereg:fig_two_cliffs'),
    'fig_replay_cells': ('figure', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:fig_replay_cells'),
    'fig_tracks': ('figure', 'kind=episode', 'latmpc.analysis.paper_prereg:fig_tracks'),
    'tab_plan_age': ('table', 'kind=episode', 'latmpc.analysis.paper_prereg:tab_plan_age'),
    'cliff_brier_replay': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:cliff_brier_replay'),
    'cliff_brier_mean': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:cliff_brier_mean'),
    'orin_cliff_brier_replay': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:orin_cliff_brier_replay'),
    'orin_cliff_brier_mean': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:orin_cliff_brier_mean'),
    'orin_cliff_brier_floor': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:orin_cliff_brier_floor'),
    'orin_cliff_brier_gap_lo': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:orin_cliff_brier_gap_lo'),
    'orin_cliff_brier_gap_hi': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:orin_cliff_brier_gap_hi'),
    'orin_cliff_pairs': ('number', 'kind=episode|timing', 'latmpc.analysis.paper_prereg:orin_cliff_pairs'),
    'esc2_bets_killed': ('number', 'kind=episode', 'latmpc.analysis.paper_prereg:esc2_bets_killed'),
    'esc2_bets_total': ('number', 'kind=episode', 'latmpc.analysis.paper_prereg:esc2_bets_total'),
    'fig4_runs_per_age_point': ('number', 'kind=episode', 'latmpc.analysis.paper_prereg:fig4_runs_per_age_point'),
}


def filter_rows(rows, query):
    conds = [(k.strip(), {a.strip() for a in v.split("|")})
             for k, v in (c.split("=", 1) for c in query.split(";") if c.strip())]
    return [r for r in rows if all(r.get(k) in vs for k, vs in conds)]


def run_entry(rid, kind, query, generator, rows, out: Path):
    """(value or None, run ids, why) for one entry; its earlier outputs are removed first."""
    for p in out.glob(f"{rid}.*"):
        if p.is_file():
            p.unlink()
    sel = filter_rows(rows, query)
    if not sel:
        return None, [], "no manifest rows match"
    try:
        mod, fn = generator.split(":")
        f = getattr(importlib.import_module(mod), fn)
        if kind == "number":
            value, runs = f(sel, rid)
        else:
            runs = f(sel, rid, out / f"{rid}.{'pdf' if kind == 'figure' else 'tex'}")
            value = "see " + kind
    except (ImportError, AttributeError) as exc:
        return None, [], f"generator missing ({exc.__class__.__name__})"
    except Exception as exc:  # report, never invent a value
        return None, [], f"generator failed: {exc!r}"
    return value, list(runs), ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "figures")
    a = ap.parse_args(argv)
    if not a.manifest.is_file():
        ap.error(f"manifest not found: {a.manifest}")
    sys.path.insert(0, str(ROOT))
    rows = list(csv.DictReader(a.manifest.open(newline="")))
    a.out.mkdir(parents=True, exist_ok=True)
    src = a.manifest.resolve()
    src = src.relative_to(ROOT).as_posix() if ROOT in src.parents else src.name
    lines = [f"% GENERATED by tools/make_figures.py from {src}. Do not edit."]
    tbd = 0
    for rid, (kind, query, generator) in ENTRIES.items():
        value, runs, why = run_entry(rid, kind, query, generator, rows, a.out)
        if value is None:
            tbd += 1
            lines.append(f"\\defresult{{{rid}}}{{\\tbd{{{rid}}}}}{{}}")
            print(f"TBD  {rid:28s} {why}")
        else:
            lines.append(f"\\defresult{{{rid}}}{{{value}}}{{{','.join(runs)}}}")
            print(f"OK   {rid:28s} {len(runs)} runs")
    (a.out / "results.tex").write_text("\n".join(lines) + "\n")
    print(f"{len(ENTRIES) - tbd}/{len(ENTRIES)} results filled from {a.manifest} ({len(rows)} rows); "
          f"written to {a.out}")
    return 1 if tbd else 0


if __name__ == "__main__":
    sys.exit(main())
