#!/usr/bin/env python
"""
Aggregates the outputs of pipeline_tab_corrected.py over several seeds and writes ONE
file (analysis_out/final_summary.md) + CSV tables that contain every number needed to
rewrite the paper.

It also adds three diagnostics the reviewer will care about:
  * paired per-zone tests (MLP vs baselines) on the leave-one-zone-out (LOZO) results
  * "year-mean-of-other-zones" baseline: how much skill comes from year shocks shared by regions
  * data diagnostics: variance share of year / zone effects, and how well climate columns
    alone explain the yield (a very high R2 suggests simulated yields)
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def zone_of(s):
    m = re.findall(r"'([^']*)'", str(s))
    return m[0] if len(m) == 1 else str(s)


def seed_of(d: Path) -> int:
    m = re.findall(r"(\d+)$", d.name)
    return int(m[0]) if m else 0


def read_all(seed_dirs, rel):
    frames = []
    for d in seed_dirs:
        p = d / 'reports_tab' / rel
        if p.exists():
            df = pd.read_csv(p)
            df['seed'] = seed_of(d)
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def mean_sd(df, by, cols):
    cols = [c for c in cols if c in df.columns]
    g = df.groupby(by)[cols].agg(['mean', 'std'])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    sd = d.std(ddof=1)
    se = sd / np.sqrt(n)
    crit = stats.t.ppf(0.975, n - 1)
    t, p = stats.ttest_rel(a, b)
    try:
        pw = stats.wilcoxon(a, b).pvalue
    except ValueError:
        pw = np.nan
    return {'n_units': n, 'mean_MAE_diff(A-B)': d.mean(), 'ci95_low': d.mean() - crit * se,
            'ci95_high': d.mean() + crit * se, 't': t, 'p_ttest': p, 'p_wilcoxon': pw,
            'cohen_dz': d.mean() / sd if sd > 0 else np.nan, 'n_units_A_better': int((d < 0).sum())}


def pooled_metrics(y, p):
    return {'MAE': mean_absolute_error(y, p), 'RMSE': float(np.sqrt(mean_squared_error(y, p))),
            'R2': r2_score(y, p), 'n': len(y)}


def load_yield_table(path):
    df = pd.read_csv(path)
    zc = next(c for c in ['zone', 'region', 'region_id', 'region_name', 'Zone', 'Region'] if c in df.columns)
    df['zone'] = df[zc].astype(str).str.strip()
    if 'date' in df.columns:
        df['year'] = pd.to_datetime(df['date'], errors='coerce').dt.year
    else:
        yc = next(c for c in ['year', 'Year', 'YEAR'] if c in df.columns)
        df['year'] = df[yc].astype(int)
    if 'yield' in df.columns:
        df['y'] = pd.to_numeric(df['yield'], errors='coerce')
    else:
        for cand in ['yield_kg_ha', 'yield_t_ha', 'rendement', 'Yield', 'Rendement']:
            if cand in df.columns:
                v = pd.to_numeric(df[cand], errors='coerce')
                df['y'] = v / 1000.0 if cand == 'yield_kg_ha' else v
                break
    return df


def eta2(df, col):
    tot = ((df['y'] - df['y'].mean()) ** 2).sum()
    grp = df.groupby(col)['y'].transform('mean')
    return float(((grp - df['y'].mean()) ** 2).sum() / tot)


def lozo_reference_baselines(df, T, stride):
    """Baselines on exactly the 70 window-end observations used by the models."""
    piv = df.pivot(index='year', columns='zone', values='y')
    rows = []
    for z, g in df.groupby('zone'):
        yrs = sorted(g['year'].unique())
        for s in range(0, max(0, len(yrs) - T + 1), stride):
            ey = yrs[s + T - 1]
            rows.append({'zone': z, 'year': ey, 'truth': piv.loc[ey, z],
                         'year_mean_others': piv.loc[ey].drop(z).mean()})
    r = pd.DataFrame(rows)
    # mean of all window-end yields of the OTHER zones (what the pipeline baseline does in LOZO)
    r['global_mean_others'] = [r.loc[r['zone'] != z, 'truth'].mean() for z in r['zone']]
    return r


def block(df, nd=4):
    return "```\n" + df.round(nd).to_string(index=False) + "\n```\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--pattern', default='outputs_seed*')
    ap.add_argument('--data', default='processed/complete_dataset.csv')
    ap.add_argument('--seq-len', type=int, default=4)
    ap.add_argument('--out', default='analysis_out')
    args = ap.parse_args()

    root = Path(args.root)
    seed_dirs = sorted(root.glob(args.pattern))
    if not seed_dirs and (root / 'outputs').exists():
        seed_dirs = [root / 'outputs']
    if not seed_dirs:
        raise SystemExit("No output directories found.")
    out = Path(args.out)
    (out / 'tables').mkdir(parents=True, exist_ok=True)
    md = [f"# Final summary\n\nSeeds / directories: {[d.name for d in seed_dirs]}\n"]

    # ── 1. LOZO pooled metrics across seeds ──────────────────────────────────────
    pooled = read_all(seed_dirs, 'zone_cv_pooled.csv')
    if not pooled.empty:
        s = mean_sd(pooled, 'model', ['MAE', 'RMSE', 'R2'])
        s.to_csv(out / 'tables' / 'lozo_pooled_mean_sd.csv', index=False)
        pooled.to_csv(out / 'tables' / 'lozo_pooled_per_seed.csv', index=False)
        md.append("## 1. Leave-one-zone-out CV, pooled over the 70 predictions (mean and SD over seeds)\n")
        md.append(block(s))
        md.append("Per seed:\n" + block(pooled.sort_values(['model', 'seed'])))
        base = pooled[pooled['model'] == 'ZoneMean_Baseline'].set_index('seed')['MAE']
        rel = []
        for m in pooled['model'].unique():
            if m == 'ZoneMean_Baseline':
                continue
            mm = pooled[pooled['model'] == m].set_index('seed')['MAE']
            red = (1 - mm / base) * 100
            rel.append({'model': m, 'MAE_reduction_vs_baseline_%_mean': red.mean(),
                        'sd': red.std()})
        md.append("Relative MAE reduction vs the global-training-mean baseline (in LOZO this baseline "
                  "is the mean of the other zones, not a zone mean):\n" + block(pd.DataFrame(rel), 2))

    # ── 2. Paired per-zone tests ─────────────────────────────────────────────────
    folds = read_all(seed_dirs, 'zone_cv_results.csv')
    if not folds.empty:
        folds['unit'] = folds['val_zones'].map(zone_of)
        per_unit = folds.groupby(['unit', 'model'])['MAE'].mean().unstack()
        per_unit.to_csv(out / 'tables' / 'lozo_mae_per_zone_mean_over_seeds.csv')
        rows = []
        for a, b in [('MLP_Stacking', 'ZoneMean_Baseline'), ('PCA_LogReg_Stacking', 'ZoneMean_Baseline'),
                     ('MLP_Stacking', 'PCA_LogReg_Stacking')]:
            if a in per_unit and b in per_unit:
                r = paired(per_unit[a], per_unit[b])
                r.update({'A': a, 'B': b, 'level': 'per-zone MAE averaged over seeds'})
                rows.append(r)
        pt = pd.DataFrame(rows)
        pt.to_csv(out / 'tables' / 'lozo_paired_tests.csv', index=False)
        md.append("## 2. Paired tests on per-zone MAE (unit = zone, A - B < 0 means A has lower error)\n")
        md.append(block(pt))
        sp = []
        for sd_, g in folds.groupby('seed'):
            pu = g.groupby(['unit', 'model'])['MAE'].mean().unstack()
            if {'MLP_Stacking', 'ZoneMean_Baseline'} <= set(pu.columns):
                sp.append({'seed': sd_, **paired(pu['MLP_Stacking'], pu['ZoneMean_Baseline'])})
        if sp:
            md.append("MLP vs baseline, per seed:\n" + block(pd.DataFrame(sp)))
        md.append("Per-zone MAE (mean over seeds):\n" + block(per_unit.reset_index()))
        md.append("NOTE: per-fold R2 (5 points per fold) is meaningless and must not be reported.\n")

    # ── 3. Temporal hold-out (latest window per zone) ────────────────────────────
    tmp = read_all(seed_dirs, 'model_comparison_metrics_all.csv')
    if not tmp.empty:
        s = mean_sd(tmp, 'model', ['MAE', 'RMSE', 'R2'])
        s.to_csv(out / 'tables' / 'temporal_holdout_mean_sd.csv', index=False)
        md.append("## 3. Temporal hold-out (latest window per zone, 14 points), mean/SD over seeds\n")
        md.append("The tuned model is selected on this set, so its score is optimistic.\n" + block(s))

    bm = read_all(seed_dirs, 'metrics_base_models.csv')
    if not bm.empty:
        s = mean_sd(bm, ['model', 'split'], ['MAE', 'RMSE', 'R2'])
        s.to_csv(out / 'tables' / 'base_models_mean_sd.csv', index=False)
        md.append("## 4. Base models: train vs validation (overfitting diagnostic)\n" + block(s))

    ab = read_all(seed_dirs, 'ablation_metrics.csv')
    if not ab.empty:
        s = mean_sd(ab, 'model', ['MAE', 'RMSE', 'R2'])
        s.to_csv(out / 'tables' / 'ablation_mean_sd.csv', index=False)
        md.append("## 5. Ablation (temporal validation set), mean/SD over seeds\n" + block(s))

    # ── 6. Sample-size report ────────────────────────────────────────────────────
    sr = seed_dirs[0] / 'reports_tab' / 'sample_size_report.json'
    if sr.exists():
        rep = json.loads(sr.read_text())
        md.append("## 6. Sample-size report (for Section 3.1)\n```\n" +
                  json.dumps({k: v for k, v in rep.items() if k != 'input_features'}, indent=2) +
                  "\n```\nInput features (" + str(len(rep.get('input_features', []))) + "):\n```\n" +
                  ", ".join(rep.get('input_features', [])) + "\n```\n")
    au = seed_dirs[0] / 'reports_tab' / 'supplementary_yield_audit.json'
    if au.exists():
        md.append("## 7. Supplementary yield series audit\n```\n" + au.read_text() + "\n```\n")

    # ── 8. Data diagnostics and extra baselines ──────────────────────────────────
    dp = Path(args.data)
    if dp.exists():
        df = load_yield_table(dp)
        dd = df.dropna(subset=['y'])
        e_year, e_zone = eta2(dd, 'year'), eta2(dd, 'zone')
        yr = dd.groupby('year')['y'].mean()
        rho, p_rho = stats.spearmanr(yr.index, yr.values)
        md.append("## 8. Data diagnostics\n")
        md.append(f"- Share of yield variance explained by the year alone (shared shocks): {e_year:.3f}\n"
                  f"- Share explained by the zone alone: {e_zone:.3f}\n"
                  f"- Additive zone+year share (balanced panel): {e_year + e_zone:.3f}\n"
                  f"- Trend of the national mean yield over years: Spearman rho = {rho:.3f} (p = {p_rho:.3g})\n")
        clim = [c for c in ['rainfall_mm', 'temp_celsius', 'drought_indicator'] if c in df.columns]
        if clim:
            Xc = df.dropna(subset=['y'] + clim)
            A = np.column_stack([np.ones(len(Xc))] + [Xc[c].astype(float).values for c in clim])
            coef, *_ = np.linalg.lstsq(A, Xc['y'].values, rcond=None)
            r2 = r2_score(Xc['y'].values, A @ coef)
            md.append(f"- R2 of a plain linear regression of yield on {clim}: {r2:.3f} "
                      f"(a value close to 1 suggests the yields were generated from these variables)\n")
        else:
            md.append("- Climate columns (rainfall_mm, temp_celsius, drought_indicator) not found in the CSV.\n")
        ref = lozo_reference_baselines(dd, args.seq_len, args.seq_len)
        rows = []
        for name, col in [('GlobalMeanOfOtherZones (pipeline LOZO baseline, check)', 'global_mean_others'),
                          ('YearMeanOfOtherZones (uses same-year info of other regions)', 'year_mean_others')]:
            rows.append({'baseline': name, **pooled_metrics(ref['truth'], ref[col])})
        rb = pd.DataFrame(rows)
        rb.to_csv(out / 'tables' / 'reference_baselines_lozo.csv', index=False)
        md.append("\nReference baselines on the same 70 window-end observations (LOZO logic):\n" + block(rb))
        md.append("If YearMeanOfOtherZones is close to the MLP error, most of the MLP skill is explained by "
                  "year shocks shared across regions (spatial interpolation, not forecasting).\n")
    else:
        md.append(f"## 8. Data diagnostics skipped: {dp} not found\n")

    (out / 'final_summary.md').write_text("\n".join(md), encoding='utf-8')
    print(f"Written: {out / 'final_summary.md'}")
    print(f"Tables: {out / 'tables'}")


if __name__ == '__main__':
    main()
