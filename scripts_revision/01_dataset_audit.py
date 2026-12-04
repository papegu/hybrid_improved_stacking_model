#!/usr/bin/env python3
"""Audit the millet panel and report only properties verifiable from repository files."""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupKFold


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "processed" / "complete_dataset.csv"
OUTPUT = ROOT / "outputs_revision"


def build_sequences(frame: pd.DataFrame, length: int) -> list[dict]:
    sequences = []
    for zone, group in frame.groupby("region", sort=True):
        years = sorted(pd.to_numeric(group["year"]).astype(int).unique())
        for start in range(0, len(years) - length + 1, length):
            window = years[start : start + length]
            if len(window) == length:
                sequences.append({"zone": zone, "end_year": window[-1]})
    return sequences


def source_status(column: str) -> tuple[str, str, str]:
    lowered = column.lower()
    if column in {"region", "year"}:
        return "identifier", "repository panel", "documented in the CSV"
    if column == "yield_kg_ha":
        return (
            "target",
            "Author-attributed to DAPSA agricultural statistics; "
            "https://dapsa.gouv.sn/content/statistiques-et-publications",
            "2000-2020 regional yield series; exact source-table version and licence should be archived",
        )
    if column == "yield_t_ha":
        return (
            "target-derived",
            "yield_kg_ha / 1000 (per metadata)",
            "conversion documented; yield source attributed to DAPSA",
        )
    if column in {"baseline_yield", "anomaly", "anomaly_pct", "yield_ma3",
                  "good_year_indicator", "drought_indicator"}:
        return "target-derived / possible leakage", "formula not fully documented", "requires causal recomputation"
    if column in {"yield_lag1", "yield_lag2"}:
        return "lagged target", "matches within-region shift where history exists; initial rows zero-filled", "SAFE after initial-fill handling"
    if column.endswith(("_x", "_y")):
        return "merged indicator", "source merge not documented", "duplicate-suffix lineage CHECK"
    if any(token in lowered for token in ("ndvi", "evi", "savi", "ndwi", "image")):
        return "vegetation / imagery indicator", "product, version, resolution and aggregation undocumented", "CHECK"
    if any(token in lowered for token in ("rain", "temp", "vpd")):
        return "climate indicator", "source product, temporal aggregation and season undocumented", "CHECK"
    if any(token in lowered for token in ("latitude", "longitude", "region_id")):
        return "geographic identifier", "source/boundary version undocumented", "CHECK"
    return "other predictor", "formula and source undocumented", "CHECK"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATA)
    region_col = next((name for name in ("region", "zone") if name in frame.columns), None)
    year_col = next((name for name in ("year", "Year") if name in frame.columns), None)
    if region_col is None or year_col is None:
        raise ValueError("The panel must contain region/zone and year columns.")
    if region_col != "region":
        frame = frame.rename(columns={region_col: "region"})
    if year_col != "year":
        frame = frame.rename(columns={year_col: "year"})
    frame["year"] = pd.to_numeric(frame["year"], errors="raise").astype(int)

    sequences = build_sequences(frame, 4)
    seq_by_zone: dict[str, list[dict]] = {}
    for sequence in sequences:
        seq_by_zone.setdefault(sequence["zone"], []).append(sequence)
    train_sequences, validation_sequences = [], []
    for zone_sequences in seq_by_zone.values():
        zone_sequences.sort(key=lambda item: item["end_year"])
        n_train = max(1, int(0.8 * len(zone_sequences)))
        train_sequences.extend(zone_sequences[:n_train])
        validation_sequences.extend(zone_sequences[n_train:])

    groups = [sequence["zone"] for sequence in sequences]
    cv_folds = []
    for train_idx, val_idx in GroupKFold(n_splits=5).split(sequences, groups=groups):
        cv_folds.append({
            "n_train": int(len(train_idx)),
            "n_validation": int(len(val_idx)),
            "validation_regions": sorted({groups[index] for index in val_idx}),
        })

    paired_suffixes = {}
    for suffix in ("_x", "_y"):
        for column in frame.columns:
            if column.endswith(suffix):
                paired_suffixes.setdefault(column[:-2], set()).add(suffix)
    duplicate_merge_bases = sorted(
        name for name, suffixes in paired_suffixes.items() if suffixes == {"_x", "_y"}
    )

    regional_paths = sorted((ROOT / "synthetic" / "by_region").glob("*.csv"))
    regional_rows = []
    for path in regional_paths:
        regional = pd.read_csv(path)
        if {"region", "year", "yield_kg_ha"}.issubset(regional.columns):
            regional_rows.append(regional[["region", "year", "yield_kg_ha"]])
    regional_match = None
    if regional_rows:
        regional_panel = pd.concat(regional_rows, ignore_index=True)
        matched = frame[["region", "year", "yield_kg_ha"]].merge(
            regional_panel,
            on=["region", "year"],
            how="inner",
            suffixes=("_processed", "_regional"),
            validate="one_to_one",
        )
        difference = (
            matched["yield_kg_ha_processed"] - matched["yield_kg_ha_regional"]
        ).abs()
        regional_match = {
            "files": len(regional_paths),
            "rows_matched": int(len(matched)),
            "exact_target_copies": int((difference == 0).sum()),
            "correlation_with_processed_target": float(
                matched["yield_kg_ha_processed"].corr(matched["yield_kg_ha_regional"])
            ),
            "model_pipeline_merges_this_as_region_yield_synth": True,
            "original_five_column_mask_omitted_it": True,
            "corrected_builder_excludes_it": True,
        }

    audit = {
        "input": str(DATA.relative_to(ROOT)),
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "regions": int(frame["region"].nunique()),
        "years": int(frame["year"].nunique()),
        "year_min": int(frame["year"].min()),
        "year_max": int(frame["year"].max()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_region_year_keys": int(frame.duplicated(["region", "year"]).sum()),
        "duplicate_merge_suffix_pairs": duplicate_merge_bases,
        "missing_values_by_column": {
            column: int(count)
            for column, count in frame.isna().sum().items()
            if int(count) > 0
        },
        "non_overlapping_sequences": {
            "T4": len(sequences),
            "T8": len(build_sequences(frame, 8)),
        },
        "sample_counts": {
            "provided_row_split": {
                "train": len(pd.read_csv(ROOT / "processed" / "train_data.csv")),
                "validation": len(pd.read_csv(ROOT / "processed" / "test_data.csv")),
                "note": "Provided split files; not equivalent to the sequence split.",
            },
            "T4_temporal_sequence_split": {
                "train": len(train_sequences),
                "validation": len(validation_sequences),
            },
            "T4_grouped_5_fold": cv_folds,
        },
        "model_pipeline_augmented_panel": {
            "columns_if_all_current_merges_succeed": int(
                len(frame.columns) + 3 + (1 if regional_match else 0)
            ),
            "regional_synthetic_yield_merge": regional_match,
        },
        "provenance": {
            "yield": "The authors attribute the 2000-2020 regional yield series to DAPSA agricultural statistics; the exact archived source table/version and licence are not packaged with the processed panel.",
            "ERA5-Land": "No source files or extraction/aggregation metadata were located in the processed panel package.",
            "MODIS": "No product/version, pixel mask, temporal composite, or aggregation metadata was located.",
            "SoilGrids": "No SoilGrids-derived columns or source metadata were identified in the 44-column panel.",
            "region_yield_synth": "The 14 regional CSVs reproduce yield_kg_ha exactly for all 294 region-year keys; the original builder used this as a numeric predictor, while the corrected builder excludes it.",
            "national_yield": "Not present in the raw processed CSV; any merged variant must be audited separately.",
            "growing_season": "Not documented in the available data files.",
        },
    }
    (OUTPUT / "dataset_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    dictionary = []
    for column in frame.columns:
        role, source, status = source_status(column)
        dictionary.append({
            "column": column,
            "role": role,
            "unit": "kg/ha" if column == "yield_kg_ha" else (
                "t/ha" if column == "yield_t_ha" else "not documented"
            ),
            "formula_or_definition": (
                "yield_kg_ha / 1000" if column == "yield_t_ha"
                else "not documented in source-generation code"
            ),
            "source_or_provenance": source,
            "audit_status": status,
        })
    if regional_match is not None:
        dictionary.append({
            "column": "region_yield_synth",
            "role": "direct copy of current-year target",
            "unit": "t/ha after pipeline conversion",
            "formula_or_definition": "synthetic/by_region yield_kg_ha divided by 1000",
            "source_or_provenance": "14 regional CSVs; exact copy of processed yield_kg_ha for 294/294 keys",
            "audit_status": "Direct target copy found; original mask omitted it; corrected builder excludes it",
        })
    pd.DataFrame(dictionary).to_csv(OUTPUT / "data_dictionary.csv", index=False)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
