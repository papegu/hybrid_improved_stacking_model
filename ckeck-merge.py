from pathlib import Path
import pandas as pd

YIELDS_CSV = "processed/complete_dataset.csv"
SYN_REG_DIR = "synthetic/by_region"
SYN_TOT_CSV = "synthetic/senegal_mil_yields_2000_2020.csv"


def hr(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def std_yield(df):
    if "yield" in df.columns:
        return df
    for c in ["yield_kg_ha", "yield_t_ha", "rendement", "Yield", "Rendement"]:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            df["yield"] = v / 1000.0 if c == "yield_kg_ha" else v
            return df
    df["yield"] = float("nan")
    return df


# ── 1. Dataset principal ─────────────────────────────────────────────
hr("1. Dataset principal (complete_dataset.csv)")
tab = pd.read_csv(YIELDS_CSV)
zone_col = next((c for c in ["zone", "region", "region_id", "region_name", "Zone", "Region"]
                 if c in tab.columns), None)
tab["zone"] = tab[zone_col]
if "date" in tab.columns:
    tab["date"] = pd.to_datetime(tab["date"], errors="coerce")
else:
    ycol = next(c for c in ["year", "Year", "YEAR"] if c in tab.columns)
    tab["date"] = pd.to_datetime(tab[ycol].astype(int).astype(str) + "-12-31", errors="coerce")
tab["year"] = tab["date"].dt.year
n0 = len(tab)
print("Colonne de zone utilisée :", zone_col)
print("Lignes :", n0)
print("Zones  :", tab["zone"].nunique(), "| Années :", tab["year"].nunique())
print("Doublons (zone, year) :", tab.duplicated(["zone", "year"]).sum())
print("Zones :", sorted(tab["zone"].astype(str).unique()))

# ── 2. Fichier "national" ────────────────────────────────────────────
hr("2. Fichier synthetic_total (senegal_mil_yields_2000_2020.csv)")
raw_nat = pd.read_csv(SYN_TOT_CSV)
print("Colonnes :", list(raw_nat.columns))
print("Lignes   :", len(raw_nat))
nat = raw_nat.copy()
if "year" not in nat.columns and "date" in nat.columns:
    nat["year"] = pd.to_datetime(nat["date"], errors="coerce").dt.year
nat = std_yield(nat)
nat = nat[["year", "yield"]].rename(columns={"yield": "national_yield"})
per_year = nat.groupby("year").size()
print("Lignes par année (min / max) :", per_year.min(), "/", per_year.max())
print("=> Doit valoir 1 / 1 pour un merge sur 'year' seul.")
if "region" in raw_nat.columns:
    print("Régions dans ce fichier :", raw_nat["region"].nunique())
    print("Doublons (region, year) :", raw_nat.duplicated(["region", "year"]).sum())

m1 = tab.merge(nat, on="year", how="left")
print(f"\nMerge 1 (sur 'year') : {n0} -> {len(m1)} lignes (x{len(m1)/n0:.2f})")

# ── 3. Fichiers by_region ────────────────────────────────────────────
hr("3. Dossier synthetic/by_region")
rows, files = [], []
d = Path(SYN_REG_DIR)
if d.exists():
    for p in d.rglob("*.csv"):
        try:
            df = pd.read_csv(p)
        except Exception as e:
            print("Illisible :", p, e)
            continue
        zc = next((c for c in ["zone", "region", "region_id", "region_name", "Zone", "Region"]
                   if c in df.columns), None)
        zname = str(df[zc].iloc[0]) if zc and len(df) else p.stem
        yc = next((c for c in ["year", "Year", "YEAR"] if c in df.columns), None)
        if yc is None and "date" in df.columns:
            df["year"] = pd.to_datetime(df["date"], errors="coerce").dt.year
            yc = "year"
        if yc is None:
            continue
        df = std_yield(df)
        dd = df[[yc, "yield"]].copy()
        dd.columns = ["year", "yield"]
        dd["zone"] = zname
        rows.append(dd)
        files.append((p.as_posix(), zname, len(df)))
    print("Fichiers CSV trouvés :", len(files))
    for f in files:
        print("  ", f)
else:
    print("Dossier introuvable :", d)

syn_reg = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
if not syn_reg.empty:
    dup = syn_reg.duplicated(["zone", "year"]).sum()
    print("Lignes totales :", len(syn_reg), "| Doublons (zone, year) :", dup)
    m2 = m1.merge(syn_reg.rename(columns={"yield": "region_yield_synth"}),
                  on=["zone", "year"], how="left")
    print(f"Merge 2 (sur zone, year) : {len(m1)} -> {len(m2)} lignes")
    z_tab = set(tab["zone"].astype(str))
    z_syn = set(syn_reg["zone"].astype(str))
    print("Zones dans le dataset mais pas dans by_region :", sorted(z_tab - z_syn))
    print("Zones dans by_region mais pas dans le dataset :", sorted(z_syn - z_tab))
else:
    m2 = m1

# ── 4. Verdict ───────────────────────────────────────────────────────
hr("4. Verdict")
print(f"Départ {n0} -> après merge 1 : {len(m1)} -> après merge 2 : {len(m2)}")
if len(m1) != n0:
    print(f"Le merge sur 'year' avec le fichier national multiplie les lignes par {len(m1)//n0}.")
if len(m2) != len(m1):
    print("Le merge sur (zone, year) avec by_region duplique aussi des lignes.")
if len(m2) == n0:
    print("Aucun doublonnage : l'augmentation vient d'ailleurs.")

# ── 5. Test de la correction ─────────────────────────────────────────
hr("5. Test de la correction")
nat_fix = nat.groupby("year", as_index=False)["national_yield"].mean()
fix1 = tab.merge(nat_fix, on="year", how="left", validate="m:1")
print("Merge 1 corrigé :", n0, "->", len(fix1))
if not syn_reg.empty:
    reg_fix = (syn_reg.groupby(["zone", "year"], as_index=False)["yield"].mean()
               .rename(columns={"yield": "region_yield_synth"}))
    fix2 = fix1.merge(reg_fix, on=["zone", "year"], how="left", validate="m:1")
    print("Merge 2 corrigé :", len(fix1), "->", len(fix2))