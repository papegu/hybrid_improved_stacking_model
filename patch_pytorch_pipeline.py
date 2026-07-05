from pathlib import Path

path = Path("millet_pipeline_miel_corrected.py")
txt = path.read_text(encoding="utf-8")

old1 = """def tune_stacking_mlp(X_tr_s: np.ndarray, y_tr: np.ndarray,
                       X_va_s: np.ndarray, y_va: np.ndarray,
                       X_all_s: np.ndarray, y_meta: np.ndarray,
                       feature_names: List[str],
                       out_dir: Path,
                       device: torch.device,
                       trials: int = 10) -> Dict:
"""
new1 = """def tune_stacking_mlp(X_tr_s: np.ndarray, y_tr: np.ndarray,
                       X_va_s: np.ndarray, y_va: np.ndarray,
                       X_all_s: np.ndarray, y_meta: np.ndarray,
                       feature_names: List[str],
                       out_dir: Path,
                       device: torch.device,
                       trials: int = 10) -> Dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
"""
txt = txt.replace(old1, new1)

old2 = """    synth_nat = load_national_total(Path(args.synthetic_total_csv))
    synth_reg = load_synth_by_region(Path(args.synthetic_by_region_dir))
    if not synth_nat.empty:
        tab_df = tab_df.merge(synth_nat, on='year', how='left')
    if not synth_reg.empty:
        tab_df = tab_df.merge(
            synth_reg.rename(columns={'yield': 'region_yield_synth'}),
            on=['zone', 'year'], how='left')
    for c in ['region_yield_synth', 'national_yield']:
        if c in tab_df.columns:
            tab_df[c] = pd.to_numeric(tab_df[c], errors='coerce').ffill().bfill()
"""
new2 = """    synth_nat = load_national_total(Path(args.synthetic_total_csv))
    synth_reg = load_synth_by_region(Path(args.synthetic_by_region_dir))
    if not synth_nat.empty:
        synth_nat = synth_nat.copy()
        synth_nat = synth_nat.groupby('year', as_index=False)['national_yield'].mean()
        tab_df = tab_df.merge(synth_nat, on='year', how='left', validate='many_to_one')
    if not synth_reg.empty:
        synth_reg = synth_reg.copy()
        synth_reg = synth_reg.rename(columns={'yield': 'region_yield_synth'})
        synth_reg = synth_reg.groupby(['zone', 'year'], as_index=False)['region_yield_synth'].mean()
        tab_df = tab_df.merge(
            synth_reg,
            on=['zone', 'year'],
            how='left',
            validate='many_to_one')
    for c in ['region_yield_synth', 'national_yield']:
        if c in tab_df.columns:
            tab_df[c] = pd.to_numeric(tab_df[c], errors='coerce')

    print(f"  After synthetic merges: {len(tab_df)} rows")
    dup_check = tab_df.groupby(['zone', 'year']).size().reset_index(name='n')
    n_dup = int((dup_check['n'] > 1).sum())
    print(f"  Duplicate zone-year groups after merge: {n_dup}")

    if 'region_yield_synth' in tab_df.columns:
        print("  WARNING: dropping region_yield_synth due to leakage suspicion")
        tab_df = tab_df.drop(columns=['region_yield_synth'])
"""
txt = txt.replace(old2, new2)

path.write_text(txt, encoding="utf-8")
print(f"Patched: {path}")