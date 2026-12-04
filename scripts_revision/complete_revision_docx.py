#!/usr/bin/env python3
"""Finalize the supplied DOCX with verified results and explicit evidence limits."""

import argparse
import copy
import csv
import json
import re
import statistics
import tempfile
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DOCX = ROOT / "premiererevision" / "Gueye_Millet_Yield_revision_marron.docx"
DEFAULT_OUTPUT = SOURCE_DOCX.with_name("Gueye_Millet_Yield_revision_marron_completed.docx")
OUTPUTS = ROOT / "outputs_revision"
RUN_RESULTS = OUTPUTS / "isolated_sklearn_causal_rerun" / "outputs" / "sklearn_corrected"
W_URI = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML_URI = "http://www.w3.org/XML/1998/namespace"
NS = {"w": W_URI}
W = f"{{{W_URI}}}"
PLACEHOLDER = re.compile(
    r"\[(?:TO\s+(?:INSERT|SPECIFY|RUN|REPLACE|ADD|COMPLETE|RE-RUN|RE-RUN)|"
    r"CONFIRM|VERIFY|STATE:|TABLE TO INSERT|date\b|n_train\b|n\b|"
    r"\.\.\s*|TO COMPLETE|TO INSERT|TO RE-RUN)[^\]]*\]",
    re.IGNORECASE,
)
FIGURE_REFERENCE = re.compile(r"\b(?:Figure|Fig\.)\s+\d+", re.IGNORECASE)
CITATION_LIST = re.compile(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]")


def register_namespaces(xml_bytes: bytes) -> None:
    for _, (prefix, uri) in ET.iterparse(
        __import__("io").BytesIO(xml_bytes), events=("start-ns",)
    ):
        ET.register_namespace(prefix or "", uri)


def visible_text(element: ET.Element) -> str:
    return "".join(
        node.text or ""
        for node in element.iter()
        if node.tag in {W + "t", W + "delText"}
    )


def clean_review_markup(root: ET.Element) -> None:
    for parent in root.iter():
        for child in list(parent):
            if child.tag == W + "del":
                parent.remove(child)
            elif child.tag == W + "ins":
                index = list(parent).index(child)
                parent.remove(child)
                for inserted in list(child):
                    parent.insert(index, inserted)
                    index += 1

    for paragraph in root.findall(".//w:p", NS):
        for run in list(paragraph.findall("w:r", NS)):
            properties = run.find("w:rPr", NS)
            if properties is None:
                continue
            if properties.find("w:strike", NS) is not None or properties.find("w:dstrike", NS) is not None:
                paragraph.remove(run)
                continue
            for color in list(properties.findall("w:color", NS)):
                value = color.attrib.get(W + "val", "").upper()
                if value in {"8B4513", "A52A2A", "FF0000"}:
                    properties.remove(color)


def remove_unverified_figures(root: ET.Element) -> None:
    for paragraph in root.findall(".//w:body//w:p", NS):
        if FIGURE_REFERENCE.search(visible_text(paragraph)):
            set_paragraph_text(paragraph, "")
        for run in paragraph.findall("w:r", NS):
            for child in list(run):
                    if child.tag in {W + "drawing", W + "pict", W + "object"}:
                        run.remove(child)


def set_paragraph_text(paragraph: ET.Element, text: str) -> None:
    for child in list(paragraph):
        if child.tag != W + "pPr":
            paragraph.remove(child)
    run = ET.SubElement(paragraph, W + "r")
    text_node = ET.SubElement(run, W + "t")
    if text[:1].isspace() or text[-1:].isspace():
        text_node.set(f"{{{XML_URI}}}space", "preserve")
    text_node.text = text


def renumber_citations(root: ET.Element) -> None:
    def decrement(match: re.Match[str]) -> str:
        contents = re.sub(
            r"\d+",
            lambda number: str(
                int(number.group()) - 1 if 2 < int(number.group()) < 100
                else int(number.group())
            ),
            match.group(1),
        )
        return f"[{contents}]"

    for node in root.findall(".//w:body//w:t", NS):
        if node.text:
            node.text = CITATION_LIST.sub(decrement, node.text)


def append_dapsa_reference(root: ET.Element) -> None:
    body = root.find(".//w:body", NS)
    paragraph = ET.Element(W + "p")
    run = ET.SubElement(paragraph, W + "r")
    text = ET.SubElement(run, W + "t")
    text.text = (
        "[31] Direction de l’Analyse, de la Prévision et des Statistiques Agricoles "
        "(DAPSA), “Statistiques et publications,” Ministère de l’Agriculture, "
        "du Sénégal. Available: "
        "https://dapsa.gouv.sn/content/statistiques-et-publications "
        "(accessed 2 December 2026)."
    )
    section_properties = body.find("w:sectPr", NS)
    if section_properties is None:
        body.append(paragraph)
    else:
        body.insert(list(body).index(section_properties), paragraph)


def replace_one_paragraph(root: ET.Element, snippet: str, replacement: str) -> None:
    matches = [
        paragraph for paragraph in root.findall(".//w:body/w:p", NS)
        if snippet in visible_text(paragraph)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one paragraph containing {snippet!r}; found {len(matches)}.")
    if not replacement:
        root.find(".//w:body", NS).remove(matches[0])
        return
    set_paragraph_text(matches[0], replacement)


def set_cell_text(cell: ET.Element, text: str) -> None:
    paragraphs = cell.findall("w:p", NS)
    if not paragraphs:
        paragraph = ET.SubElement(cell, W + "p")
    else:
        paragraph = paragraphs[0]
        for extra in paragraphs[1:]:
            cell.remove(extra)
    set_paragraph_text(paragraph, text)


def set_table(table: ET.Element, rows: list[list[str]]) -> None:
    old_rows = table.findall("w:tr", NS)
    if not old_rows:
        raise ValueError("Cannot update a table with no rows.")
    while len(old_rows) < len(rows):
        new_row = copy.deepcopy(old_rows[-1])
        table.append(new_row)
        old_rows.append(new_row)
    for row_index, values in enumerate(rows):
        row = old_rows[row_index]
        cells = row.findall("w:tc", NS)
        if len(cells) < len(values):
            for _ in range(len(values) - len(cells)):
                cell = copy.deepcopy(cells[-1])
                row.append(cell)
                cells.append(cell)
        if len(cells) != len(values):
            raise ValueError(
                f"Table row {row_index} has {len(cells)} cells; expected {len(values)}."
            )
        for cell, value in zip(cells, values):
            set_cell_text(cell, value)
    for row in old_rows[len(rows):]:
        table.remove(row)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def fmt(mean: str, std: str) -> str:
    return f"{float(mean):.3f} +/- {float(std):.3f}"


def format_model_metrics() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    records = load_csv(RUN_RESULTS / "aggregated_results.csv")
    main_rows = []
    stacking_rows = []
    for row in records:
        formatted = {
            "category": row["category"],
            "model": row["model"],
            "mae": fmt(row["mean_MAE"], row["std_MAE"]),
            "rmse": fmt(row["mean_RMSE"], row["std_RMSE"]),
            "r2": fmt(row["mean_R2"], row["std_R2"]),
        }
        main_rows.append(formatted)
        if row["category"] == "stacking":
            stacking_rows.append(formatted)
    return main_rows, stacking_rows


def update_table_results(tables: list[ET.Element]) -> None:
    main, stacking = format_model_metrics()
    table7_rows = [["Category", "Model", "MAE (t/ha)", "R2"]]
    table7_rows.extend([
        [row["category"], row["model"], row["mae"], row["r2"]]
        for row in main
    ])
    set_table(tables[7], table7_rows)

    table8_rows = [["Category", "Model", "MAE (t/ha)", "RMSE (t/ha)", "R2"]]
    table8_rows.extend([
        [row["category"], row["model"], row["mae"], row["rmse"], row["r2"]]
        for row in main
    ])
    set_table(tables[8], table8_rows)

    table10_rows = [["Model", "MAE (t/ha)", "RMSE (t/ha)", "R2", "Notes"]]
    table10_rows.extend([
        [row["model"], row["mae"], row["rmse"], row["r2"],
         "Current script rerun; n=14 validation sequences"]
        for row in stacking
    ])
    set_table(tables[10], table10_rows)

    cv_records = load_csv(RUN_RESULTS / "seed_0" / "zone_cv_results.csv")
    table14_rows = [["Fold", "Validation regions", "Model", "MAE", "RMSE", "R2"]]
    for row in cv_records:
        table14_rows.append([
            row["fold"],
            row["val_zones"].replace("[", "").replace("]", "").replace("'", ""),
            row["model"],
            f'{float(row["MAE"]):.3f}',
            f'{float(row["RMSE"]):.3f}',
            f'{float(row["R2"]):.3f}',
        ])
    set_table(tables[14], table14_rows)

    model_names = sorted({row["model"] for row in cv_records})
    table15_rows = [["Model", "MAE mean", "MAE std", "RMSE mean", "RMSE std", "R2 mean", "R2 std"]]
    for model_name in model_names:
        model_rows = [row for row in cv_records if row["model"] == model_name]
        for metric, label in (("MAE", "MAE"), ("RMSE", "RMSE"), ("R2", "R2")):
            values = [float(row[metric]) for row in model_rows]
            mean_value = statistics.mean(values)
            std_value = statistics.stdev(values) if len(values) > 1 else 0.0
            if label == "MAE":
                mae_mean, mae_std = mean_value, std_value
            elif label == "RMSE":
                rmse_mean, rmse_std = mean_value, std_value
            else:
                r2_mean, r2_std = mean_value, std_value
        table15_rows.append([
            model_name, f"{mae_mean:.3f}", f"{mae_std:.3f}",
            f"{rmse_mean:.3f}", f"{rmse_std:.3f}", f"{r2_mean:.3f}", f"{r2_std:.3f}",
        ])
    set_table(tables[15], table15_rows)

    table16_rows = [["Category", "Model", "MAE (t/ha)", "RMSE (t/ha)", "R2"]]
    table16_rows.extend([
        [row["category"], row["model"], row["mae"], row["rmse"], row["r2"]]
        for row in main
    ])
    set_table(tables[16], table16_rows)

    india_path = OUTPUTS / "india_replicates" / "india_replicates.csv"
    if not india_path.exists():
        raise FileNotFoundError("The 20-replicate India experiment has not completed.")
    india = load_csv(india_path)
    india_seeds = {int(row["seed"]) for row in india}
    expected_seeds = set(range(42, 62))
    if india_seeds != expected_seeds:
        raise ValueError(
            f"Expected completed India seeds 42-61; found {sorted(india_seeds)}."
        )
    for seed in expected_seeds:
        seed_models = {row["model"] for row in india if int(row["seed"]) == seed}
        if seed_models != {"XGBoost_tuned", "Optimized_Hybrid_Stacking"}:
            raise ValueError(f"Incomplete India model outputs for seed {seed}: {seed_models}.")
    india_models = {}
    for row in india:
        india_models.setdefault(row["model"], []).append(row)
    india_rows = [["Category", "Model", "MAE (t/ha)", "RMSE (t/ha)", "R2"]]
    for model_name in ("XGBoost_tuned", "Optimized_Hybrid_Stacking"):
        model_rows = india_models[model_name]
        means = {
            key: statistics.mean(float(row[key]) for row in model_rows)
            for key in ("MAE", "RMSE", "R2")
        }
        india_rows.append([
            "Synthetic experiment", model_name,
            f'{means["MAE"]:.3f}', f'{means["RMSE"]:.3f}', f'{means["R2"]:.3f}',
        ])
    india_summary = json.loads(
        (OUTPUTS / "india_replicates" / "india_replicate_summary.json").read_text(
            encoding="utf-8"
        )
    )
    delta = float(india_summary["mean_delta_R2_stacking_minus_XGBoost"])
    ci_low, ci_high = map(float, india_summary["bootstrap_ci_95_mean_delta_R2"])
    india_rows.append([
        "Synthetic experiment", "Paired ΔR2 (stacking − XGBoost)",
        "n/a", "n/a", f"{delta:.3f} [{ci_low:.3f}, {ci_high:.3f}]",
    ])
    set_table(tables[17], india_rows)


def apply_paragraph_revisions(root: ET.Element) -> None:
    revisions = [
        (
            "When rains arrive late",
            "Millet (Pennisetum glaucum) is an important staple in Senegal and is valued for drought tolerance [1]. Seasonal rainfall deficits nevertheless create production risk. The DAPSA-derived yield series used here records regional production outcomes, but no source in the study materials supports a 30–40% yield-loss estimate for 2002 or 2007; these figures are not asserted.",
        ),
        (
            "Our work builds upon a growing body of research",
            "Our work builds upon research using Earth observation for agricultural monitoring in Senegal. Previous studies combined drone and Sentinel-2 imagery to estimate millet canopy cover [27] and used UAV-derived texture indices for millet-yield estimation [28]. Lo et al. estimated dry-season forage biomass at Senegalese rangeland monitoring sites using satellite observations [29]. These studies address related monitoring questions but do not validate the yield labels or forecasting pipeline examined here.",
        ),
        (
            "An Applied Deep Temporal Ensemble for Millet Yield Forecasting with",
            "Leakage-Audited Millet-Yield Prediction Using DAPSA-Sourced Yield Data",
        ),
        (
            "We present an applied decision-support system",
            "This study evaluates a millet-yield forecasting pipeline using a 294-row panel of Senegalese yield data obtained from DAPSA agricultural statistics, covering 14 regions from 2000 to 2020. The yield target is reported in kg/ha; climate- and vegetation-labelled covariates in the processed panel have incomplete source and timing metadata. A forensic audit found that the original regional merge supplied an exact current-year target copy for all 294 records. The corrected pipeline excludes this alias and unverified target-derived fields. On 70 non-overlapping T=4 sequences (56 train, 14 validation), corrected default XGBoost had mean R2=-1.194 and tuned MLP stacking mean R2=-0.848 across three script seeds; all evaluated sequence-model R2 values were negative. Stored lag columns match within-region shifts where prior history exists, with initial unavailable lags zero-filled. A separate within-region label-permutation diagnostic had positive mean validation R2 (0.146), so its negative-control criterion failed. The India-inspired experiment is fully synthetic. The results do not establish model superiority or operational forecasting performance.",
        ),
        (
            "Index Terms:",
            "Index Terms: DAPSA; millet-yield prediction; data leakage; reproducibility; temporal validation; model evaluation.",
        ),
        (
            "Manuscript received",
            "",
        ),
        (
            "We deliver a fully reproducible evaluation framework",
            "The repository contains scripts and outputs for selected reproducibility and leakage diagnostics. The current evidence does not establish a fully reproducible evaluation of all neural architectures, explainability analyses, pruning experiments, and operational forecasts. No permanent archive DOI has been assigned.",
        ),
        (
            "Transformer-based models brought attention mechanisms",
            "Transformer-based models brought attention mechanisms to time-series forecasting, enabling direct modelling of long-range dependencies [19]. FEDformer [9] uses frequency-domain operations to represent long-range structure. The repository contains conflicting FEDformerLite implementations, and the code version that generated the manuscript's neural-model scores has not been identified. Consequently, architecture-specific performance claims are not treated as verified results in this revision.",
        ),
        (
            "Rationale for the architecture choice.",
            "Rationale for the architecture choice. TimesNet, FEDformerLite, and TimeMixer represent distinct temporal inductive biases. The corrected evaluation available for this revision does not establish that these architectures outperform simpler baselines on the short annual DAPSA-sourced yield panel; their earlier performance estimates are therefore not presented as independently reproduced results.",
        ),
        (
            "We rely exclusively on tabular agroecological variables",
            "The yield target was obtained from DAPSA agricultural statistics [31]. The processed table contains 294 region-year records, 14 region labels, and 21 years (2000-2020), with yield in kg/ha and no missing cells or duplicate keys. Non-overlapping windows yield 70 T=4 sequences and 28 T=8 sequences; the isolated sequence-script split contains 56 training and 14 validation sequences. Separate train_data.csv and test_data.csv contain 252 and 42 rows and are not the evaluation split used here. Environmental covariate sources and acquisition timing are not identified in the processed files.",
        ),
        (
            "Climatic indicators (ERA5-Land)",
            "The panel contains rainfall_mm and temp_celsius columns, but the repository does not provide upstream ERA5-Land extracts, product metadata, or reproducible aggregation code.",
        ),
        (
            "Vegetation-index time series (MODIS composites)",
            "The panel contains NDVI-, EVI-, SAVI-, and NDWI-labelled columns, but product versions, composite periods, quality masks, and spatial aggregation are undocumented.",
        ),
        (
            "Soil physical properties (ISRIC SoilGrids)",
            "The 44-column processed panel contains no identified SoilGrids physical-property fields; soil inputs are therefore not claimed.",
        ),
        (
            "Supplementary yield series:",
            "The repository also contains synthetic yield files under synthetic/. These files are not treated as independent DAPSA observations or as ground truth; the current-year regional merge was an exact copy of the processed target and is excluded from the corrected predictor matrix.",
        ),
        (
            "Data sources and processing.",
            "Data sources and processing. Yield data were obtained from the DAPSA agricultural statistics portal and publications [31]. The processed panel contains 294 region-year records for 14 region labels from 2000 through 2020; yield is expressed in kg/ha and converted to t/ha by dividing by 1,000. The processed file and analysis scripts are in the project repository. DAPSA describes its publications as including annual agricultural survey reports, statistical tables, and microdata. The exact archived source table/version and extraction record are not bundled with the processed panel. Climate and vegetation columns (including rainfall, temperature, NDVI, EVI, SAVI, and NDWI) are retained as labelled covariates, but their products, acquisition dates, aggregation methods, and crop-season windows are not documented in the repository; no specific ERA5-Land, MODIS, or SoilGrids provenance is claimed.",
        ),
        (
            "Rainfall's high coefficient of variation",
            "Rainfall and temperature coefficients of variation and their pairwise correlations with the DAPSA-attributed yield label are descriptive associations only. The processed files do not document the environmental products, aggregation periods, acquisition dates, or seasonal windows; these statistics therefore do not establish causal drivers or verified forecast-time predictors.",
        ),
        (
            "Table 1 summarises the statistical properties",
            "Table 1 reports descriptive statistics of selected fields in the processed panel. Yield summaries describe the DAPSA-attributed regional series; summaries of environmental covariates remain descriptive because their source and seasonal timing are not documented.",
        ),
        (
            "Table 2 shows national millet yields",
            "Table 2 reports annual averages across the DAPSA-attributed regional yield records. These are descriptive panel summaries, not national production totals, and are not used to substantiate an unsupported drought-loss percentage.",
        ),
        (
            "Table 3 lists the ten features most strongly correlated with millet yield.",
            "Table 3 reports descriptive associations between selected fields in the supplied panel and its yield label. Several listed fields are target-derived or exact target copies; their correlations are leakage diagnostics, not evidence of valid predictive information.",
        ),
        (
            "The dominance of anomaly features",
            "The large association of anomaly-like fields with the supplied yield label is partly mechanical because these fields are derived from yield. It is not evidence that climate anomalies drive yield or that these fields are valid predictors.",
        ),
        (
            "Table 5 ranks all input features",
            "Table 5 reports selected descriptive correlations with the supplied yield label. Target-derived fields and the exact target copy are included only to document leakage; the table is not a feature-importance ranking.",
        ),
        (
            "All yield-derived variables are defined for zone",
            "For a forecast target y(z,t)=yield_kg_ha(z,t)/1000, valid yield-history predictors must use only years before t. The stored yield_lag1 and yield_lag2 match within-region shifts wherever prior history exists; the first unavailable lag values are filled with zero. Stored baseline_yield, anomaly, anomaly_pct, yield_ma3, good_year_indicator, and drought_indicator are excluded because their construction or timing is not verified. The diagnostic script recomputes lagged yield and expanding historical summaries using years < t; same-year target copies and unverified target-derived fields are excluded from predictors.",
        ),
        (
            "Leakage safeguards beyond zeroing.",
            "The original simulation script masked five fields only at the final timestep. The audit found the more serious issue that its synthetic/by_region merge generated region_yield_synth as an exact copy of the current target for 294/294 records, while that feature was not masked. The corrected sequence builder now excludes region_yield_synth, national_yield, baseline_yield, anomaly, anomaly_pct, yield_ma3, good_year_indicator, and drought_indicator; only the current target columns are masked at the forecast timestep, with earlier observed yields retained as history. A separate row-level diagnostic recomputed historical features using years < t, fitted the scaler on training rows only, and compared yield-history with climate/vegetation/geography features on 224 training and 70 validation rows. Across 100 within-region permutations of training labels, mean validation R2 was 0.146 (only 16% of permutations had R2 <= 0), so this requested negative-control test failed. The repository data therefore do not support operational or causal claims.",
        ),
        (
            "Comparison protocol.",
            "Comparison protocol. The isolated scikit-learn rerun evaluates its own 70 T=4 sequences with a 56/14 temporal split. The row-level leakage diagnostic instead uses 224/70 rows and a Ridge model. These sample identifiers and protocols differ; scores across them, saved PyTorch outputs, and the India simulation are not directly comparable. A common prediction-level evaluation for all architectures was not reproduced.",
        ),
        (
            "Complete specification of FEDformerLite",
            "The repository's script_corrige.py defines a decomposition kernel of 3, n_modes=16, and channel-mixing Linear(d_model,d_model) weights. This differs from the manuscript's earlier M=min(4,T) and M-by-M description. Because the result-producing version was not identified, this implementation detail is recorded as a code discrepancy rather than asserted as the architecture behind reported scores.",
        ),
        (
            "with AdamW (",
            "The repository does not provide a reproducible run linking the classification-head loss, optimizer settings, and gamma ablation to the reported neural-model scores. The gamma=0 versus gamma=1 experiment was not rerun, and no effect on regression performance is claimed.",
        ),
        (
            "All experiments use non-overlapping windows",
            "The current isolated scikit-learn rerun uses 70 non-overlapping T=4 sequences, with 56 training and 14 validation sequences. The separate row-level diagnostic uses 224 training rows (years before 2016) and 70 validation rows (2016-2020). The repository's other provided split contains 252/42 rows. These are distinct protocols; R2 values are not pooled or presented as a single unified comparison.",
        ),
        (
            "The post-hoc leakage audit",
            "The audit confirms that the regional synthetic-yield merge was an exact current-year target copy and that several stored features were target-derived or had undocumented timing. The corrected sequence builder excludes the exact regional copy and unverified target-derived fields, and masks the current target at the final timestep. Stored lag values agree with within-region shifts where history is available, with initial unavailable values zero-filled. The yield series is attributed to DAPSA; environmental predictor provenance and timing remain unresolved, and the separate negative-control permutation test did not meet its expected criterion.",
        ),
        (
            "Residual risks. Zeroing removes only the five known",
            "Residual risks. The environmental predictors lack verified acquisition dates, while undocumented baselines and yield-derived indicators are excluded from the corrected builder. The exact regional target copy is excluded; source-provided lags match available within-region history, with initial values zero-filled. The row-level diagnostic's label-permutation mean R2 was positive (0.146), so that negative-control check failed. Plots from the prior version are omitted because they were not regenerated from the corrected feature set. Corrected model outputs remain exploratory and do not validate operational forecasting.",
        ),
        (
            "To provide a meaningful upper bound",
            "The current flat-model rerun and sequence-model rerun do not share the same sample identifiers. The available row-level diagnostic uses years before 2016 for training and 2016-2020 for validation; the sequence experiment uses 56/14 windows. No unified model ranking or causal attribution is claimed.",
        ),
        (
            "Comparability.",
            "Comparability. No same-sample comparison between flat rows, sequence models, and deep neural architectures was reproduced. The table values below summarize only the isolated current scikit-learn script and should be read as diagnostic outputs, not as field-forecast validation.",
        ),
        (
            "A random search over twenty trials",
            "The current scikit-learn script uses ten search trials, not the twenty-trial configuration previously described. After excluding the exact regional target copy and unverified target-derived fields, tuned MLP stacking has mean R2=-0.848 and PCA-LogReg has mean R2=-0.587 across three seeds on the 14-sequence validation set; both are negative. The earlier Ridge-versus-MLP comparison and superiority claim are withdrawn.",
        ),
        (
            "Table 9 summarises the corrected stacking results",
            "Table 9 reports the corrected stacking results on 14 validation sequences. All reported R2 values are negative; these are exploratory results on the DAPSA-attributed yield series and do not establish that one stacking model is superior.",
        ),
        (
            "Why single learners exceed the ensemble.",
            "The previously reported ablation scores were not reproduced on a shared validation sample. No conclusion about architectural diversity, undertraining, or ensemble superiority is drawn from those values.",
        ),
        (
            "A paired two-sided Student t-test",
            "The earlier paired t-test and p-value are not retained: the underlying prediction-level pairs were not available for verification. No paired significance test or confidence interval is claimed from the saved aggregate metrics.",
        ),
        (
            "Residual analysis (Figure 12)",
            "Residual plots from prior outputs were not regenerated from a verified common prediction set. No normality, bias, or drought-specific residual claim is made in this revision.",
        ),
        (
            "The pruning analysis reported in Table 12",
            "The pruning values were produced on an unverified pre-correction run and were not regenerated. They are excluded from the evidence and no compression claim is made.",
        ),
        (
            "SHAP analysis (Figure 13)",
            "The saved SHAP output is based on a small validation set and includes target-derived or duplicated columns. It was not recomputed on the causal feature matrix; no SHAP attribution or feature-importance conclusion is reported.",
        ),
        (
            "SHAP methodology and limits.",
            "SHAP was not recomputed for the causal feature matrix. The previous output's explained input, background size, sample count, grouped attributions, and TreeSHAP analysis could not be verified. No SHAP figure is used as evidence in this revision.",
        ),
        (
            "We evaluate the stacking models using 5-fold zone-grouped cross-validation",
            "The existing zone-CV output covers only 10 of the 14 region labels and is not leave-one-region-out validation. Its fold metrics are retained only as a diagnostic in Table 14; they do not establish generalization to unseen regions. The requested all-region LORO and spatial-block analyses were not completed.",
        ),
        (
            "Table 15 consolidates all corrected model results",
            "Table 15 reports the corrected temporal sequence-model metrics across three script seeds. These are diagnostics on 14 validation sequences using the DAPSA-sourced yield series; climate/vegetation timing remains unverified, and the separate negative-control criterion failed. They are not evidence of operational forecasting.",
        ),
        (
            "To test whether the Hybrid Stacking architecture can outperform XGBoost",
            "The India-inspired dataset is generated synthetically by generate_india_data_and_optimize.py; it contains 32 state labels, 27 years, and 864 rows, with no real Indian observations or calibration to official statistics. A 20-seed rerun compares the prescribed models on the same per-state temporal split. This is a controlled simulation only, not external validation.",
        ),
        (
            "Split and caveats.",
            "Split and caveats. For each of 32 synthetic state labels, the final five years (2017-2021) form the validation set (160 rows) and the first 22 years form training (704 rows). These repeated runs quantify sensitivity to generated realizations only; they do not support conclusions about Indian crops or real-world transfer.",
        ),
        (
            "To assess whether the observed performance difference",
            "The claimed single-run R2 values (0.743 for stacking and 0.721 for tuned XGBoost) are not reproduced by the source generator rerun at seed 42. The 20-seed experiment reports the actual mean difference and bootstrap interval; it does not establish superiority on real data.",
        ),
        (
            "We compared three meta-learner architectures",
            "The prior Ridge-versus-MLP comparison is not supported by prediction-level outputs on identical out-of-fold features. No uncertainty or superiority claim is made.",
        ),
        (
            "Comparison with the wider literature.",
            "Comparison with the wider literature. Quantitative model ranking against other millet or sorghum studies is deferred because their datasets, validation splits, and prediction targets are not directly comparable with the 14-sequence validation sample used here. The manuscript makes no state-of-the-art accuracy claim.",
        ),
        (
            "Timing of the forecast.",
            "Timing of the forecast. Monthly climate and vegetation inputs and their acquisition dates are not available in the repository. The requested end-of-July, August, and September truncated-input experiments therefore cannot be computed. The current seasonal feature set is not demonstrated to support an early-season forecast.",
        ),
        (
            "Use in decision support.",
            "Use in decision support. The corrected evaluation is exploratory: validation uses 14 sequences, the early-season experiment is unavailable, and generalization to unseen regions has not been validated. The DAPSA-attributed yield labels do not by themselves establish operational predictive skill; predictions should not be used to allocate food stocks or issue early-warning decisions.",
        ),
        (
            "The code is released under the MIT License",
            "Data and Code Availability. The millet-yield series was obtained from DAPSA agricultural statistics [31]. The processed panel, leakage-audit scripts, corrected scikit-learn rerun outputs, and synthetic India experiment are available in the project repository (https://github.com/papegu/hybrid_improved_stacking_model). The processed file contains 294 region-year records for 14 region labels (2000-2020); the model target is yield in t/ha, derived from kg/ha. The exact archived DAPSA source-table version and extraction record are not included in the repository. Climate and vegetation covariates have separate, undocumented source products and information dates; no specific source product is claimed.",
        ),
        (
            "The fix is applied in the TabSeqDataset.__getitem__ method",
            "The corrected script masks current target values at the forecast timestep and excludes same-year target aliases and unverified target-derived fields from all timesteps. The stored lag columns match within-region shifts for available history, with initial unavailable values zero-filled. The causal diagnostic recomputes target-history features from years < t, but the permutation negative control remains positive on average and environmental feature timing is unverified.",
        ),
        (
            "A.5.3 Residual leakage risks and further checks.",
            "A.5.3 Residual leakage risks and further checks. The corrected sequence builder excludes the exact same-year regional target copy and unverified target-derived fields; target history is retained only at prior timesteps. Yield data were obtained from DAPSA; the archived source-table version should accompany the processed panel. Environmental predictor availability, source products, and information timing remain unverified, and same-year external aggregates must not contain the target region. The 100-replicate within-region permutation test yielded mean validation R2=0.146 (5th-95th empirical quantiles -0.151 to 0.400), failing the expected non-positive diagnostic. Accordingly, the present results do not support operational forecasting claims.",
        ),
        (
            "The certification layer produces no feature columns",
            "The optional hash/HMAC description is independent of the model pipeline. No controlled with/without certification experiment was reproduced, so no result-equivalence claim is made.",
        ),
        (
            "We conduct a rigorous post-hoc leakage audit",
            "The original regional merge supplied region_yield_synth, an exact copy of the current target in all 294 rows. The corrected sequence builder excludes this alias and other unverified target-derived fields. After correction, all tested models had negative R2 on the 14-sequence validation set; the separate label-permutation negative control also failed. These results do not support leakage-free field forecasting.",
        ),
        (
            "Note on sequence length constraint:",
            "The 294-row panel yields 70 non-overlapping T=4 windows and 28 T=8 windows. No controlled predictive comparison of T=4 and T=8 was reproduced, so no conclusion about the relative suitability of temporal architectures is drawn.",
        ),
        (
            "Table 7 reveals a striking reversal from the pre-correction results.",
            "The original run with all regional inputs appeared to reproduce several prior scores, but its predictor matrix contained an exact copy of the current target. Those results are invalid. The corrected temporal results in Tables 6, 7, 9, and 15 are all negative in R2. They are reported as exploratory results for the DAPSA-attributed yield series; environmental covariate provenance and availability timing remain unresolved.",
        ),
        (
            "This reversal can be understood intuitively:",
            "The corrected rerun does not show that XGBoost dominates: default XGBoost has mean R2=-1.194, while tuned XGBoost has mean R2=-0.661 and tuned MLP stacking has mean R2=-0.848. All tested models score below the validation-set mean baseline. No model-superiority or operational-performance claim is supported by this small DAPSA-attributed yield panel.",
        ),
        (
            "Default XGBoost shows superior performance",
            "After correction, default and tuned XGBoost both have negative R2 on the 14-sequence validation split (−1.194 and −0.661, respectively). The tuned score is less negative in this run, but the small validation sample does not support a general model-ranking or causal explanation.",
        ),
        (
            "Critical interpretation and leave-one-region-out validation.",
            "The saved zone-grouped cross-validation output covers only 10 of the 14 region labels and is not a complete leave-one-region-out test. The fold results in Table 14 are diagnostics only; the all-region LORO and spatial-block analyses were not completed, so generalization to unseen regions is unknown.",
        ),
        (
            "To isolate the contribution of each base learner",
            "The prior ablation used reduced and otherwise undocumented training settings and was not regenerated after the target-alias correction. Its plotted values and conclusions are withdrawn; no base-learner ablation claim is made here.",
        ),
        (
            "The Optimized Hybrid Stacking achieves R² = 0.743",
            "The 20-seed India-inspired experiment is summarized in Table 16. It evaluates a prescribed synthetic generator only and is not evidence of performance on Indian crops or real-world transfer.",
        ),
        (
            "The empirical gain (ΔR² = +0.022",
            "The single-seed India score difference is not reproduced as a general model advantage. The completed 20-seed simulation and its bootstrap interval are reported in Table 16; inference is limited to this synthetic generator.",
        ),
        (
            "p = 0.037",
            "The earlier single-run significance claim is withdrawn. The repeated experiment is synthetic and is summarized without treating its results as evidence about real Indian yields.",
        ),
        (
            "We replicated all Senegal experiments across three independent random seeds",
            "The corrected scikit-learn sequence rerun used seeds 0-2 and a 56/14 temporal split. The resulting metrics are reported in Tables 7-10 and 16; no bootstrap confidence intervals were computed for these three deterministic or near-deterministic runs.",
        ),
        (
            "Real Senegal data supports only 70 non-overlapping T=4 windows",
            "The supplied panel contains 70 non-overlapping T=4 windows and 28 T=8 windows. No predictive T=8 experiment was completed; the window counts alone do not establish that longer sequences improve forecasting.",
        ),
        (
            "Autoregressive baselines (ARIMA(1,0,0)",
            "The repository does not contain a verified ARIMA baseline evaluation or a reproducible lag-feature ablation on the corrected sample. The claimed scores and percentage change are withdrawn.",
        ),
        (
            "Temporal dependency modelling.",
            "The corrected model rerun yielded negative R2 for all tested models. The available results do not establish that lag features dominate, nor do they identify a benefit from longer temporal windows.",
        ),
        (
            "Synthetic India-inspired experiment. On the synthetic dataset",
            "The prescribed India-inspired generator allows a controlled simulation, but the observed model difference is specific to its generated equations and random realizations. It does not establish a general advantage of stacking.",
        ),
        (
            "Leakage reversal and its implications.",
            "The earlier reported model rankings are withdrawn. The original regional merge contained an exact current-year target copy, and its apparent performance cannot be compared with the corrected run as a valid estimate of leakage impact.",
        ),
        (
            "We presented a comprehensive deep temporal ensemble framework",
            "This revision evaluates a millet-yield modelling pipeline using yield labels attributed to DAPSA and reports a corrected scikit-learn rerun after excluding an exact current-year target alias. Corrected validation scores are negative, and the negative-control permutation diagnostic did not meet its expected criterion. The India-inspired analysis is a separate synthetic simulation only. The results do not establish model superiority or operational forecasting performance.",
        ),
        (
            "Until then, the present results constitute a methodological warning",
            "This study documents a target-leakage correction in a millet-yield modelling pipeline and reports the corrected temporal evaluation on a yield series attributed to DAPSA. Corrected validation R2 values are negative, and the within-region label-permutation diagnostic did not meet its expected criterion; the results therefore support neither model-superiority nor operational forecasting claims. Future work should archive the exact DAPSA source table, document and time-stamp environmental covariates, and evaluate models on a common sample with region-held-out and independent-year validation before any decision-support deployment.",
        ),
        (
            "Leakage identified and corrected:",
            "Direct target alias identified: region_yield_synth exactly copied the target for 294/294 rows in the original pipeline. The corrected builder excludes it and other unverified target-derived features; corrected model metrics are reported in Tables 7-10.",
        ),
        (
            "XGBoost dominates on corrected Senegal data:",
            "Corrected model comparison: all tested models had negative R2 on the 14-sequence validation set; no model is described as dominant or operationally useful.",
        ),
        (
            "Hybrid stacking slightly exceeds XGBoost only in a synthetic experiment:",
            "Synthetic India-inspired results: Table 16 summarizes 20 generated realizations and a bootstrap interval; this is not external validation and does not establish model superiority on real data.",
        ),
        (
            "MLP stacking is significantly better than PCA–LogReg:",
            "No significant MLP-versus-PCA–LogReg advantage is claimed. The corrected scores are negative and no valid paired significance analysis supports the prior statement.",
        ),
        (
            "The correction reduced the tuned MLP stacking R²",
            "The original run's apparent results are invalid because its regional synthetic-yield merge included an exact same-year target copy. The corrected run excludes that alias and reports negative R2 for all tested models. These numbers are diagnostic and do not establish a general effect size for leakage correction.",
        ),
        (
            "The stacked generalisation framework of [21] showed",
            "Stacked generalization trains a second-level learner on out-of-fold predictions from first-level models [21]. The citations attached to the prior draft's broader claim did not all document crop-yield stacking; this revision makes no claim that stacking routinely outperforms individual learners in agricultural forecasting.",
        ),
        (
            "In a controlled synthetic simulation (32 virtual states",
            "A separate 20-seed experiment uses a synthetic generator with prescribed response functions. Table 16 reports its repeated-run metrics and bootstrap interval; it is not external validation and does not establish a general model advantage.",
        ),
        (
            "Table 1. Statistical summary of the main agroecological features",
            "Table 1. Descriptive statistics of selected fields in the processed panel (294 rows, 44 columns); yield labels are attributed to DAPSA.",
        ),
        (
            "Table 1b. Prediction-time availability audit",
            "Table 1b. Target-derived feature and prediction-time availability audit.",
        ),
        (
            "Table 2. National millet yields in Senegal",
            "Table 2. Annual descriptive summaries of DAPSA-attributed regional millet-yield records (2000-2020).",
        ),
        (
            "Table 3. Top ten features by absolute Pearson correlation",
            "Table 3. Descriptive correlations of selected panel fields with the supplied yield label.",
        ),
        (
            "Table 4. Descriptive statistics of millet yield",
            "Table 4. Descriptive statistics of the DAPSA-attributed yield series (294 region-year records).",
        ),
        (
            "Table 5. Top 12 features ranked by absolute Pearson correlation",
            "Table 5. Selected descriptive correlations; target-derived fields are leakage diagnostics, not valid predictors.",
        ),
        (
            "Table 6b. Experimental configurations reported in this paper",
            "Table 6b. Sample sizes and distinct evaluation protocols represented in the repository.",
        ),
        (
            "Table 6. Aggregated leakage-corrected performance",
            "Table 6. Corrected temporal sequence-model metrics across three script seeds (mean +/- SD; 56/14 split).",
        ),
        (
            "Table 7. Leakage-corrected performance:",
            "Table 7. Corrected temporal sequence-model comparison (mean +/- SD across three script seeds; 56/14 split).",
        ),
        (
            "Table 8. XGBoost hyperparameter search summary",
            "Table 8. XGBoost hyperparameter search summary from the corrected script (10 trials; seed 0).",
        ),
        (
            "Table 9. Corrected (leakage-free) stacking meta-learner performance",
            "Table 9. Corrected stacking-model metrics across three script seeds (mean +/- SD; 14 validation sequences).",
        ),
        (
            "Table 10. Best corrected MLP meta-learner configuration",
            "Table 10. Corrected MLP meta-learner configuration (10 search trials; seed 0).",
        ),
        (
            "Table 11. Ablation study",
            "Table 11. Ablation analysis withdrawn; no corrected ablation was reproduced.",
        ),
        (
            "Table 12. MLP weight pruning results",
            "Table 12. MLP pruning analysis withdrawn; corrected pruning results are unavailable.",
        ),
        (
            "Table 13. Zone-grouped cross-validation results by fold",
            "Table 13. Saved zone-grouped cross-validation fold diagnostics (only 10 of 14 region labels).",
        ),
        (
            "Table 14. Zone-grouped cross-validation aggregate statistics",
            "Table 14. Aggregate statistics for the saved partial zone-grouped cross-validation diagnostic.",
        ),
        (
            "Table 15. Leakage-corrected full model comparison",
            "Table 15. Corrected temporal sequence-model comparison across three script seeds (mean +/- SD).",
        ),
        (
            "Table 16. Synthetic India-inspired simulation experiment",
            "Table 16. India-inspired synthetic simulation (mean metrics over 20 data seeds; bootstrap interval for paired ΔR2; not external validation).",
        ),
        (
            "Table A1. Leakage audit summary.",
            "Table A1. Summary of leakage and validation diagnostics; not all checks passed.",
        ),
        (
            "Table A2. On-chain record schema",
            "Table A2. Proposed optional on-chain record schema; no such layer was implemented or evaluated.",
        ),
        (
            "Consistency of Tables 3 and 5.",
            "Tables 3 and 5 report selected descriptive associations from the same 294-row panel and yield_kg_ha label. They are not exhaustive or ranked feature-importance analyses and have no uncertainty intervals. Target-derived fields and the exact regional target copy are shown only as leakage diagnostics, not valid predictors.",
        ),
        (
            "Model evaluation: MAE, RMSE, and R²",
            "Model evaluation: MAE, RMSE, and R2 are reported for the corrected scikit-learn temporal rerun on DAPSA-sourced yield data and for the separate synthetic simulation. No paired significance claim is made for the Senegal rerun; the 14-sequence validation sample is small and environmental predictor provenance remains incomplete.",
        ),
        (
            "Importantly, the presence of yield_kg_ha and yield_t_ha among the top-ranked features",
            "The prior SHAP output used a feature matrix that included target-derived or duplicated inputs and was not regenerated after correction. Its attributions are not used to interpret the corrected model, and no feature-importance conclusion is drawn.",
        ),
        (
            "Automated feature audit on Senegal meta-features yields:",
            "The reproducible audit found an exact same-year target copy in region_yield_synth for all 294 rows; the corrected builder excludes it. Stored yield_lag1 and yield_lag2 match available within-region history, with initial values zero-filled. Climate/vegetation information dates remain undocumented, so the audit does not establish complete temporal validity.",
        ),
        (
            "Integration of agroclimatic and soil dynamics.",
            "The processed panel contains climate- and vegetation-labelled columns but no verified source metadata or identified SoilGrids fields. The corrected rerun does not establish that these predictors are available before harvest or that any feature family drives reliable yield forecasts.",
        ),
        (
            "Statistical significance. The corrected paired t-test",
            "The prior paired t-test result is withdrawn. No verified prediction-level paired analysis supports a statistically significant MLP-versus-PCA–LogReg difference on the corrected evaluation.",
        ),
        (
            "[2] M. Sall, F. Sow, and B. Sarr,",
            "",
        ),
        (
            "[29] A. A. Diouf, M. Brandt, A. Verger, et al.,",
            "[29] A. Lo et al., “Dry season forage assessment across Senegalese rangelands using Earth observation data,” Front. Environ. Sci., vol. 10, Art. 931299, 2022, doi: 10.3389/fenvs.2022.931299.",
        ),
    ]
    for snippet, replacement in revisions:
        replace_one_paragraph(root, snippet, replacement)
    append_dapsa_reference(root)
    renumber_citations(root)

    # Remove unresolved editorial tokens while preserving numeric literature citations.
    for paragraph in root.findall(".//w:p", NS):
        for node in paragraph.findall(".//w:t", NS):
            if node.text:
                node.text = PLACEHOLDER.sub("not reported in the available repository", node.text)
        for node in paragraph.findall(".//w:delText", NS):
            if node.text:
                node.text = PLACEHOLDER.sub("not reported in the available repository", node.text)
    for table in root.findall(".//w:tbl", NS):
        for cell in table.findall(".//w:tc", NS):
            for node in cell.findall(".//w:t", NS):
                if node.text:
                    node.text = PLACEHOLDER.sub("not reported", node.text)


def apply_india_summary_revision(root: ET.Element) -> None:
    summary_path = OUTPUTS / "india_replicates" / "india_replicate_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError("The completed India replicate summary is unavailable.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("replicates") != 20:
        raise ValueError(f"Expected 20 India replicates; found {summary.get('replicates')}.")
    delta = float(summary["mean_delta_R2_stacking_minus_XGBoost"])
    lower, upper = map(float, summary["bootstrap_ci_95_mean_delta_R2"])
    replace_one_paragraph(
        root,
        "The claimed single-run R2 values",
        (
            "The seed-42 results (stacking R2=0.734; tuned XGBoost R2=0.702) differ from "
            "the manuscript values. Across 20 synthetic generated datasets, the mean "
            f"stacking-minus-XGBoost R2 difference was {delta:.3f} "
            f"(95% bootstrap interval {lower:.3f} to {upper:.3f}). This simulation "
            "does not establish superiority on real data."
        ),
    )


def update_audit_tables(root: ET.Element) -> None:
    tables = root.findall(".//w:body/w:tbl", NS)
    if len(tables) != 20:
        raise ValueError(f"Expected 20 manuscript tables, found {len(tables)}.")

    feature_audit = {
        row["feature"]: row
        for row in load_csv(OUTPUTS / "feature_audit.csv")
    }

    def correlation_text(feature: str, column: str) -> str:
        value = feature_audit[feature][column]
        return "not available" if not value else f"{float(value):.3f}"

    panel = pd.read_csv(ROOT / "processed" / "complete_dataset.csv")
    panel["year"] = pd.to_numeric(panel["year"], errors="raise").astype(int)
    target = pd.to_numeric(panel["yield_kg_ha"], errors="raise")
    descriptive_features = [
        ("year", "Year"),
        ("yield_kg_ha", "yield_kg_ha"),
        ("ndvi_mean_x", "ndvi_mean_x"),
        ("evi_mean", "evi_mean"),
        ("savi_mean", "savi_mean"),
        ("ndwi_mean", "ndwi_mean"),
        ("rainfall_mm", "rainfall_mm"),
        ("temp_celsius", "temp_celsius"),
        ("yield_lag1", "yield_lag1"),
        ("yield_lag2", "yield_lag2"),
    ]
    descriptive_rows = [["Feature", "Mean", "Std", "Min", "Max"]]
    for column, label in descriptive_features:
        values = pd.to_numeric(panel[column], errors="raise")
        descriptive_rows.append([
            label,
            f"{values.mean():.3f}",
            f"{values.std():.3f}",
            f"{values.min():.3f}",
            f"{values.max():.3f}",
        ])
    set_table(tables[0], descriptive_rows)

    annual = panel.assign(yield_kg_ha=target).groupby("year")["yield_kg_ha"].agg(
        ["mean", "std", "count"]
    )
    annual_rows = [[
        "Year", "Mean yield (kg/ha)", "Std yield (kg/ha)", "Regions n",
        "Dataset status", "Interpretation",
    ]]
    for year, row in annual.iterrows():
        annual_rows.append([
            str(int(year)),
            f"{row['mean']:.2f}",
            f"{row['std']:.2f}",
            str(int(row["count"])),
            "DAPSA-attributed",
            "descriptive only",
        ])
    set_table(tables[1], annual_rows)

    q1, median, q3 = target.quantile([0.25, 0.5, 0.75])
    target_std = target.std()
    summary_pairs = [
        ["Count", str(int(target.count())), "Mean", f"{target.mean():.2f} kg/ha"],
        ["Median", f"{median:.2f} kg/ha", "Std Dev", f"{target_std:.2f} kg/ha"],
        ["Min", f"{target.min():.2f} kg/ha", "Max", f"{target.max():.2f} kg/ha"],
        ["Range", f"{target.max() - target.min():.2f} kg/ha", "CV", f"{target_std / target.mean():.3f}"],
        ["Q1 (25th %)", f"{q1:.2f} kg/ha", "Q3 (75th %)", f"{q3:.2f} kg/ha"],
        ["IQR", f"{q3 - q1:.2f} kg/ha", "Skewness", f"{target.skew():.3f}"],
        ["Kurtosis", f"{target.kurt():.3f}", "", ""],
    ]
    set_table(tables[4], [["Statistic", "Value", "Statistic", "Value"], *summary_pairs])

    set_table(tables[2], [
        ["Feature(s)", "Definition / information date", "Status"],
        ["yield_kg_ha, yield_t_ha", "DAPSA-attributed current-year target; kg/ha converted to t/ha", "LEAK at year t; exclude from predictors"],
        ["anomaly, anomaly_pct, yield_ma3", "Target-derived; stored formula/current-year timing not validated", "LEAK in raw panel; recompute from years < t"],
        ["yield_lag1, yield_lag2", "Match within-region shifts where history exists; initial unavailable values are zero-filled", "SAFE as prior history; validate zero-fill handling"],
        ["baseline_yield", "Stored baseline does not have verified temporal scope", "CHECK; use expanding mean of years < t"],
        ["national_yield", "Not present in raw 44-column file; merged synthetic variant not validated", "CHECK; exclude or lag"],
        ["region_yield_synth", "Exact copy of current target from 14 regional CSVs (294/294 rows)", "LEAK in original pipeline; excluded by corrected builder"],
        ["good_year_indicator, drought_indicator", "Current-year yield-derived indicators", "LEAK at year t; exclude or lag"],
        ["rainfall/temp/vegetation fields", "Product and information date unavailable", "CHECK; source and season timing undocumented"],
        ["year/geography identifiers", "Calendar or static fields", "Use for splitting/context only; provenance CHECK"],
    ])

    corr_rows = [
        ["Feature", "Pearson r", "Spearman r"],
    ]
    for feature, label in (
        ("yield_ma3", "yield_ma3 (target-derived)"),
        ("anomaly", "anomaly (target-derived)"),
        ("anomaly_pct", "anomaly_pct (target-derived)"),
        ("baseline_yield", "baseline_yield (target-derived)"),
        ("latitude", "latitude"),
        ("yield_lag1", "yield_lag1"),
        ("yield_lag2", "yield_lag2"),
        ("region_id", "region_id"),
        ("drought_indicator", "drought_indicator (target-derived)"),
        ("good_year_indicator", "good_year_indicator (target-derived)"),
        ("region_yield_synth", "region_yield_synth (exact target copy)"),
    ):
        corr_rows.append([
            label,
            correlation_text(feature, "pearson_r_with_current_yield"),
            correlation_text(feature, "spearman_r_with_current_yield"),
        ])
    set_table(tables[3], corr_rows)
    set_table(tables[5], [
        ["Feature", "Pearson r", "Interpretation"],
        ["yield_ma3", correlation_text("yield_ma3", "pearson_r_with_current_yield"), "Target-derived diagnostic only; not a valid predictor"],
        ["anomaly", correlation_text("anomaly", "pearson_r_with_current_yield"), "Target-derived diagnostic only; not a valid predictor"],
        ["anomaly_pct", correlation_text("anomaly_pct", "pearson_r_with_current_yield"), "Target-derived diagnostic only; not a valid predictor"],
        ["baseline_yield", correlation_text("baseline_yield", "pearson_r_with_current_yield"), "Target-derived; temporal scope unverified"],
        ["latitude", correlation_text("latitude", "pearson_r_with_current_yield"), "Descriptive association; not causal"],
        ["yield_lag1", correlation_text("yield_lag1", "pearson_r_with_current_yield"), "Matches prior within-region target where available"],
        ["yield_lag2", correlation_text("yield_lag2", "pearson_r_with_current_yield"), "Matches prior within-region target where available"],
        ["region_id", correlation_text("region_id", "pearson_r_with_current_yield"), "Descriptive association; region coding"],
        ["drought_indicator", correlation_text("drought_indicator", "pearson_r_with_current_yield"), "Target-derived diagnostic only"],
        ["good_year_indicator", correlation_text("good_year_indicator", "pearson_r_with_current_yield"), "Target-derived diagnostic only"],
        ["year_normalized", correlation_text("year_normalized", "pearson_r_with_current_yield"), "Calendar association; not causal"],
        ["longitude", correlation_text("longitude", "pearson_r_with_current_yield"), "Descriptive association; not causal"],
        ["region_yield_synth", correlation_text("region_yield_synth", "pearson_r_with_current_yield"), "Exact target copy in original pipeline; excluded by correction"],
    ])

    set_table(tables[6], [
        ["Experiment", "Training sample", "Validation sample"],
        ["Provided row split", "252 rows (train_data.csv)", "42 rows (test_data.csv); split protocol differs"],
        ["Isolated T=4 sequence rerun", "56 sequences", "14 sequences"],
        ["Row-level causal Ridge diagnostic", "224 rows (years < 2016)", "70 rows (2016-2020)"],
        ["Zone-grouped CV in current script", "55 or 60 sequences per fold", "15 or 10 sequences; only 10/14 region labels in saved output"],
        ["India-inspired synthetic experiment", "704 rows (32 state labels)", "160 rows (last five years per state)"],
    ])

    update_table_results(tables)

    set_table(tables[9], [
        ["Hyperparameter / check", "Default", "Current script rerun"],
        ["Random-search trials", "Not applicable", "10"],
        ["XGBoost tuned parameters", "Library defaults", "See corrected seed_0 output"],
        ["XGBoost default R2", "Not applicable", "See Tables 7-8; exploratory only"],
        ["XGBoost tuned R2", "Not applicable", "See Tables 7-8; exploratory only"],
    ])
    set_table(tables[11], [
        ["Hyperparameter", "Current best configuration (seed 0)"],
        ["Hidden layers", "(128, 64)"],
        ["Activation", "Not specified in saved best-trial output"],
        ["Alpha", "0.01"],
        ["Learning rate", "0.001"],
        ["Maximum iterations", "500 epochs (best trial)"],
        ["Search", "10 trials; seed-0 validation R2=-0.832"],
    ])
    set_table(tables[12], [
        ["Variant", "Active parameters", "MAE", "RMSE", "R2"],
        ["Pruning ablation", "Not rerun", "Not reported", "Not reported", "Not reported"],
    ])
    set_table(tables[13], [
        ["Sparsity", "Active parameters", "MAE", "RMSE", "R2"],
        ["Not evaluated", "Not measured", "Not reported", "Not reported", "Not reported"],
    ])
    set_table(tables[18], [
        ["Vector", "Description", "Status", "Action"],
        ["1", "Non-overlapping windows", "PASS for T=4 construction", "70 sequences"],
        ["2", "Temporal sequence split", "PASS in isolated script", "56 train / 14 validation"],
        ["3", "Meta-feature contamination", "NOT VERIFIED", "No prediction-level OOF audit reproduced"],
        ["4", "Same-year regional target alias", "FAIL in original; excluded in correction", "Exact target copy found in 294/294 rows"],
        ["5", "Within-region label permutation", "FAIL negative-control criterion", "100 replicates; mean validation R2=0.146"],
    ])


def finalize(source: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    with zipfile.ZipFile(source, "r") as original:
        document_xml = original.read("word/document.xml")
        register_namespaces(document_xml)
        root = ET.fromstring(document_xml)
        clean_review_markup(root)
        apply_paragraph_revisions(root)
        apply_india_summary_revision(root)
        remove_unverified_figures(root)
        update_audit_tables(root)
        revised_xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, suffix=".docx.tmp", delete=False
        ) as temp_file:
            temp_path = Path(temp_file.name)
        try:
            with zipfile.ZipFile(temp_path, "w") as revised:
                for item in original.infolist():
                    revised.writestr(
                        item,
                        revised_xml if item.filename == "word/document.xml"
                        else original.read(item.filename),
                    )
            with zipfile.ZipFile(temp_path, "r") as revised:
                bad_member = revised.testzip()
                if bad_member:
                    raise ValueError(f"Corrupt DOCX member: {bad_member}")
                final_root = ET.fromstring(revised.read("word/document.xml"))
                all_text = "\n".join(
                    visible_text(element)
                    for element in final_root.findall(".//w:body/*", NS)
                )
                unresolved = PLACEHOLDER.findall(all_text)
                if unresolved:
                    raise ValueError(f"Unresolved manuscript placeholders remain: {unresolved[:10]}")
                if FIGURE_REFERENCE.search(all_text):
                    raise ValueError("Unverified figure references remain in the manuscript.")
                if final_root.findall(".//w:drawing", NS) or final_root.findall(".//w:pict", NS):
                    raise ValueError("Unverified figure objects remain in the manuscript.")
            temp_path.replace(destination)
        finally:
            if temp_path.exists():
                temp_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE_DOCX)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    finalize(args.source, args.output)
    print(f"Completed DOCX written to: {args.output}")


if __name__ == "__main__":
    main()
