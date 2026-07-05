import os
import re
import uuid
import secrets
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
import json

# Pipeline helpers
from millet_pipeline import (
    list_geotiffs,
    tile_and_augment,
    create_blockchain_records,
    load_tabular,
    ImgTabSeqDataset,
    TabSeqDataset,
    train_supervised,
    metrics_performance,
    explain_image_lime,
    explain_image_lime_timestep,
    plot_results,
    HybridModel,
    TabOnlyModel,
    MLPHead,
    read_by_region_csvs,
    run_ablation,
    run_tuning,
)

# SSL model and loss
from train_cnn_lstm_transformer import CNNLSTMTransformer, nt_xent_loss

def show_patch_gallery(patch_df: pd.DataFrame, max_imgs: int = 12):
    if patch_df is None or patch_df.empty:
        return
    n = min(max_imgs, len(patch_df))
    try:
        sample = patch_df.sample(n=n, random_state=0)
    except Exception:
        sample = patch_df.head(n)
    images: List[np.ndarray] = []
    captions: List[str] = []
    for _, row in sample.iterrows():
        p = row.get('path')
        if not p:
            continue
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images.append(img)
        zone = str(row.get('zone', ''))
        dt = row.get('date', None)
        dtxt = ''
        try:
            dtxt = dt.date() if hasattr(dt, 'date') and not pd.isna(dt) else ''
        except Exception:
            dtxt = ''
        captions.append(f"{Path(p).name}\n{zone} - {dtxt}")
    if images:
        st.image(images, caption=captions, width=160)


def build_patch_df_from_pngs(root: Path) -> pd.DataFrame:
    files: List[Path] = []
    for folder in [root, root / "imagesaug"]:
        if folder.exists():
            files.extend([p for p in folder.rglob("*.png")])
    rows = []
    for p in files:
        try:
            # Try to parse zone/date from common patterns
            name = p.name
            zone = None
            dt = None
            # Pattern from tiler: ..._zone-<zone>_date-YYYYMMDD_...
            m = re.search(r"zone-(?P<zone>[^_]+)_date-(?P<date>\d{8})", name)
            if m:
                zone = m.group("zone")
                dt = pd.to_datetime(m.group("date"), format="%Y%m%d", errors="coerce")
            else:
                # Fallback: <zone>_YYYYMMDD.*.png
                m2 = re.search(r"^(?P<zone>[^_]+)_(?P<date>\d{8})", p.stem)
                if m2:
                    zone = m2.group("zone")
                    dt = pd.to_datetime(m2.group("date"), format="%Y%m%d", errors="coerce")
            if zone is None:
                zone = p.stem
            if dt is None or pd.isna(dt):
                dt = pd.to_datetime(p.stat().st_mtime, unit="s", errors="coerce")
            rows.append({"zone": zone, "date": dt, "path": p.as_posix()})
        except Exception:
            continue
    df = pd.DataFrame(rows)
    if not df.empty:
        df.sort_values(["zone", "date"], inplace=True)
    return df


def main():
    st.set_page_config(page_title="Millet Yield & Agro Indices - Evaluation", layout="wide")
    st.title("Millet: Évaluation rendements & indices agro (UI)")

    # Simple admin login gate
    if 'logged_in' not in st.session_state:
        st.session_state['logged_in'] = False
    if not st.session_state['logged_in']:
        st.subheader("Connexion administrateur")
        e = st.text_input("Email", value="")
        p = st.text_input("Mot de passe", value="", type="password")
        if st.button("Se connecter"):
            if e.strip().lower() == "admin@senegal-mil.com" and p == "admin123":
                st.session_state['logged_in'] = True
                st.success("Connexion réussie. Chargement du tableau de bord…")
                try:
                    st.rerun()
                except Exception:
                    # Fallback for older Streamlit versions
                    import sys
                    st.write("Redémarrage de l'interface…")
                    # As a minimal fallback, continue without rerun
                    pass
            else:
                st.error("Identifiants invalides")
        st.info("Veuillez vous connecter pour accéder au tableau de bord.")
        return

    # Session metrics (global performance indicators)
    if 'perf' not in st.session_state:
        st.session_state['perf'] = {"MAE": None, "RMSE": None, "R2": None}

    with st.sidebar:
        st.header("Système")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        st.write(f"Device: {device}")
        seed = st.number_input("Seed", min_value=0, max_value=2**31 - 1, value=42, step=1)
        np.random.seed(seed)

    # Model load/config section
    with st.expander("Modèle hybride — chargement et configuration", expanded=False):
        cml1, cml2 = st.columns(2)
        with cml1:
            ckpt_path = st.text_input("Checkpoint modèle (hybride/tabulaire)", value=str(Path("outputs/hybrid_model.pth")), autocomplete="off")
        with cml2:
            params_path = st.text_input("Paramètres modèle (JSON)", value=str(Path("outputs/hybrid_params.json")), autocomplete="off")
        colb1, colb2 = st.columns(2)
        with colb1:
            do_load_model = st.button("Charger le modèle sauvegardé")
        with colb2:
            show_cfg = st.checkbox("Afficher la configuration courante", value=False)
        if do_load_model:
            try:
                p = Path(params_path)
                j = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
                d_model_cfg = int(j.get("d_model", 128))
                lstm_hidden = int(j.get("lstm_hidden", d_model_cfg))
                tab_dim = int(j.get("tab_dim", 0))
                # Choose model architecture
                if tab_dim > 0 and j.get("mode", "hybrid") == "tab-only":
                    mlp = MLPHead(in_dim=tab_dim, out_dim=d_model_cfg)
                    mdl = TabOnlyModel(mlp=mlp, hidden=lstm_hidden).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
                else:
                    mdl = HybridModel(d_model=d_model_cfg, tab_dim=tab_dim, lstm_hidden=lstm_hidden, bidirectional=True).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
                sd = torch.load(Path(ckpt_path), map_location="cpu")
                # Accept either raw state dict or wrapped
                if isinstance(sd, dict) and all(isinstance(k, str) for k in sd.keys()) and any(k.startswith("cnn.") or k.startswith("lstm.") or k.startswith("head_yield.") for k in sd.keys()):
                    mdl.load_state_dict(sd)
                elif isinstance(sd, dict) and "state_dict" in sd:
                    mdl.load_state_dict(sd["state_dict"]) 
                st.session_state['trained_model'] = mdl
                st.session_state['loaded_params'] = j
                st.success("Modèle chargé en mémoire.")
            except Exception as e:
                st.error(f"Chargement du modèle échoué: {e}")
        if show_cfg:
            cur = {
                "device": str(torch.device("cuda" if torch.cuda.is_available() else "cpu")),
            }
            cur.update(st.session_state.get('loaded_params', {}))
            st.json(cur)

    with st.form("eval_form"):
        st.subheader("Entrées NDVI & Sorties")
        c1, c2 = st.columns(2)
        with c1:
            ndvi_dir = st.text_input("Dossier NDVI (GeoTIFF)", value=str(Path("C:/Users/HP/Desktop/masque geotiff/NDVI")), autocomplete="off")
            use_existing = st.checkbox("Utiliser patches existants (ne pas regénérer)", value=True)
        with c2:
            out_patches = st.text_input("Dossier de sortie / Patches existants", value=str(Path("D:/patches_ndvi_augmented")), autocomplete="off")
            patch_preview = st.slider("Aperçu: nb d'images", min_value=0, max_value=24, value=8)

        c3, c4, c5 = st.columns(3)
        with c3:
            target_patches = st.number_input("Cible patches (avec aug)", min_value=1, max_value=100000, value=1000, step=100)
        with c4:
            patch_size = st.number_input("Taille patches (px)", min_value=32, max_value=1024, value=128, step=16)
        with c5:
            stride = st.number_input("Stride (0 = par défaut)", min_value=0, max_value=2048, value=0, step=16)

        with st.expander("Options avancées (NDVI)"):
            value_range = st.selectbox("Plage NDVI", options=["0-1", "-1-1"], index=0)
            name_regex = st.text_input("Regex (zone/date)", value=r"(?P<zone>[^_]+)_(?P<date>\d{8})", autocomplete="off")
            date_format = st.text_input("Format de date", value="%Y%m%d", autocomplete="off")

        st.subheader("Données tabulaires (optionnel)")
        t1, t2 = st.columns(2)
        with t1:
            # Chemin par défaut vers un jeu de rendements consolidé (modifiable)
            yields_csv = st.text_input(
                "Rendements (CSV)",
                value=str(Path("C:/Users/HP/Desktop/masque geotiff/synthetic/senegal_mil_yields_2000_2020.csv")),
                autocomplete="off"
            )
            seq_len = st.number_input("Longueur seq (T)", min_value=1, max_value=32, value=4, step=1)
            d_model = st.number_input("d_model", min_value=32, max_value=1024, value=128, step=32)
        with t2:
            synthetic_dir = st.text_input("Indices synthétiques (dossier)", value=str(Path("C:/Users/HP/Desktop/masque geotiff/synthetic")), autocomplete="off")
            processed_dir = st.text_input("Indices traités (fichier ou dossier)", value=str(Path("C:/Users/HP/Desktop/masque geotiff/processed/complete_dataset.csv")), autocomplete="off")
            by_region_dir = st.text_input("Rendements par région (dossier)", value=str(Path("C:/Users/HP/Desktop/masque geotiff/synthetic/by_region")), autocomplete="off")
            epochs = st.number_input("Époques", min_value=1, max_value=200, value=20, step=1)
            batch_size = st.number_input("Batch size", min_value=1, max_value=512, value=64, step=1)
            lr = st.number_input("Learning rate", min_value=1e-6, max_value=1e-1, value=3e-4, step=1e-5, format="%f")

        st.subheader("Pré-entraînement auto-supervisé (facultatif)")
        ssl_enabled = st.checkbox("Activer le pré-entraînement auto-supervisé", value=False)
        if ssl_enabled:
            s1, s2, s3, s4 = st.columns(4)
            with s1:
                ssl_task = st.selectbox("Tâche SSL", options=["rotation", "contrastive"], index=1)
            with s2:
                ssl_epochs = st.number_input("SSL époques", min_value=1, max_value=200, value=10, step=1)
            with s3:
                ssl_batch = st.number_input("SSL batch", min_value=8, max_value=512, value=128, step=8)
            with s4:
                ssl_lr = st.number_input("SSL LR", min_value=1e-6, max_value=1e-2, value=3e-4, step=1e-5, format="%f")
            s5, s6 = st.columns(2)
            with s5:
                ssl_heads = st.number_input("Têtes attention", min_value=1, max_value=8, value=4, step=1)
                ssl_layers = st.number_input("Couches Transformer", min_value=1, max_value=6, value=2, step=1)
            with s6:
                ssl_proj_dim = st.number_input("Proj dim (contrastif)", min_value=16, max_value=512, value=64, step=16)
                ssl_temp = st.number_input("Température (contrastif)", min_value=0.05, max_value=1.0, value=0.2, step=0.05)

        submitted = st.form_submit_button("Lancer l'évaluation")

    if not submitted:
        st.info("Renseignez les paramètres et cliquez sur Lancer l'évaluation.")
        return

    ndvi_dir_p = Path(ndvi_dir)
    out_patches_p = Path(out_patches)
    stride_val = None if stride == 0 else int(stride)

    # Quick summaries
    geotiff_count = len(list_geotiffs(ndvi_dir_p)) if ndvi_dir_p.exists() else 0
    csum1, csum2, csum3 = st.columns(3)
    csum1.metric("GeoTIFF détectés", geotiff_count)
    csum2.metric("Cible patches", int(target_patches))
    csum3.metric("Taille patch (px)", int(patch_size))

    # Global performance indicators (updated after evaluation)
    cperf1, cperf2, cperf3, cperf4 = st.columns(4)
    m = st.session_state.get('perf', {"MAE": None, "RMSE": None, "R2": None})
    val_mae = "—" if (m.get('MAE') is None) else f"{float(m['MAE']):.4f}"
    val_rmse = "—" if (m.get('RMSE') is None) else f"{float(m['RMSE']):.4f}"
    val_r2 = "—" if (m.get('R2') is None) else f"{float(m['R2']):.4f}"
    cperf1.metric("MAE (global)", val_mae)
    cperf2.metric("RMSE (global)", val_rmse)
    cperf3.metric("R² (global)", val_r2)
    best_tune = st.session_state.get('best_tuning_r2', None)
    cperf4.metric("Meilleur R² (tuning)", "—" if best_tune is None else f"{float(best_tune):.4f}")

    with st.status("Préparation des données (NDVI → patches)", expanded=True) as status:
        if use_existing:
            st.write("Utilisation des patches existants (PNG)")
            patch_df = build_patch_df_from_pngs(out_patches_p)
            st.write(f"Images trouvées: {0 if patch_df is None else len(patch_df)}")
        else:
            st.write("Découpage + augmentations…")
            patch_df = tile_and_augment(
                ndvi_dir_p, out_patches_p, int(patch_size), stride_val, value_range,
                int(target_patches), name_regex, date_format,
            )
        st.write(f"Patches total: {len(patch_df)}")
        if not patch_df.empty:
            st.dataframe(patch_df.head(20))
            if patch_preview > 0:
                show_patch_gallery(patch_df, max_imgs=int(patch_preview))
        else:
            st.warning("Aucun patch disponible. Veuillez vérifier vos paramètres.")
        status.update(label="Préparation terminée", state="complete")

    # Blockchain control records (hidden by default)
    with st.expander("Blockchain (enregistrements par région/année)", expanded=False):
        status = st.status("Mise à jour blockchain", expanded=False)
        reports_dir = out_patches_p / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        try:
            # Charger rendements par région (synthetic/by_region), exclure NDVI des enregistrements
            from millet_pipeline import read_by_region_csvs
            byreg_df = read_by_region_csvs(Path(by_region_dir))
            bc_df = create_blockchain_records(pd.DataFrame(), byreg_df, reports_dir, include_ndvi=False)
            st.write(f"Enregistrements blockchain: {0 if bc_df is None else len(bc_df)}")
            st.markdown("---")
            st.subheader("Ajouter un enregistrement régional (annuel)")
            with st.form("add_region_record"):
                colA, colB = st.columns(2)
                with colA:
                    region_id_in = st.number_input("region_id", min_value=0, value=0, step=1)
                    region_in = st.text_input("region", value="Dakar")
                    year_in = st.number_input("year", min_value=1900, max_value=2100, value=2026, step=1)
                    yield_kg_ha_in = st.number_input("yield_kg_ha", min_value=0.0, value=0.0)
                    yield_t_ha_in = st.number_input("yield_t_ha", min_value=0.0, value=0.0)
                    baseline_yield_in = st.number_input("baseline_yield", min_value=0.0, value=500.0)
                    anomaly_in = st.number_input("anomaly", min_value=-10000.0, value=0.0)
                    anomaly_pct_in = st.number_input("anomaly_pct", min_value=-100.0, max_value=100.0, value=0.0)
                with colB:
                    rainfall_mm_in = st.number_input("rainfall_mm", min_value=0.0, value=0.0)
                    temp_c_in = st.number_input("temp_celsius", min_value=-50.0, max_value=60.0, value=30.0)
                    drought_ind_in = st.number_input("drought_indicator", min_value=0, max_value=1, value=0, step=1)
                    good_year_in = st.number_input("good_year_indicator", min_value=0, max_value=1, value=0, step=1)
                    latitude_in = st.number_input("latitude", min_value=-90.0, max_value=90.0, value=14.7167)
                    longitude_in = st.number_input("longitude", min_value=-180.0, max_value=180.0, value=-17.4677)
                submitted_rec = st.form_submit_button("Ajouter dans la blockchain et le CSV région")
            if submitted_rec:
                try:
                    import pandas as _pd
                    from pathlib import Path as _Path
                    rname = str(region_in).strip().lower().replace(" ", "-")
                    folder = _Path(by_region_dir)
                    candidates = list(folder.glob(f"*{rname}*_yields.csv"))
                    target = candidates[0] if candidates else (folder / f"{rname}_yields.csv")
                    row = {
                        "region_id": int(region_id_in),
                        "region": str(region_in),
                        "year": int(year_in),
                        "yield_kg_ha": float(yield_kg_ha_in),
                        "yield_t_ha": float(yield_t_ha_in),
                        "baseline_yield": float(baseline_yield_in),
                        "anomaly": float(anomaly_in),
                        "anomaly_pct": float(anomaly_pct_in),
                        "rainfall_mm": float(rainfall_mm_in),
                        "temp_celsius": float(temp_c_in),
                        "drought_indicator": int(drought_ind_in),
                        "good_year_indicator": int(good_year_in),
                        "latitude": float(latitude_in),
                        "longitude": float(longitude_in),
                    }
                    if target.exists():
                        df_old = _pd.read_csv(target)
                        df_new = _pd.concat([df_old, _pd.DataFrame([row])], ignore_index=True)
                        df_new.to_csv(target.as_posix(), index=False)
                    else:
                        df_new = _pd.DataFrame([row])
                        df_new.to_csv(target.as_posix(), index=False)
                    byreg_df = read_by_region_csvs(_Path(by_region_dir))
                    bc_df = create_blockchain_records(_pd.DataFrame(), byreg_df, reports_dir, include_ndvi=False)
                    st.success(f"Ajouté et blockchain mise à jour (total={0 if bc_df is None else len(bc_df)})")
                except Exception as e:
                    st.error(f"Échec ajout enregistrement: {e}")
            if bc_df is not None and not bc_df.empty:
                with st.expander("Afficher les enregistrements et le registre blockchain", expanded=False):
                    # Filtres zone/type et recherche ID
                    zones = ["(Tous)"] + sorted(set(bc_df['zone'].dropna().astype(str).tolist()))
                    types = ["(Tous)"] + sorted(set(bc_df['data_type'].dropna().astype(str).tolist()))
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        z_choice = st.selectbox("Filtrer par zone", zones, index=0)
                    with col2:
                        t_choice = st.selectbox("Filtrer par type", types, index=0)
                    with col3:
                        q_id = st.text_input("ID capteur/satellite", autocomplete="off")

                    view = bc_df.copy()
                    if z_choice and z_choice != "(Tous)":
                        view = view[view['zone'].astype(str) == z_choice]
                    if t_choice and t_choice != "(Tous)":
                        view = view[view['data_type'].astype(str) == t_choice]
                    if q_id:
                        view = view[view['sensor_or_sat_id'].astype(str).str.contains(q_id, case=False, na=False)]

                    st.write(f"Résultats filtrés: {len(view)}")
                    st.dataframe(view)

                    # Statistiques propriétaires / zone / type
                    try:
                        owner_stats = bc_df.groupby(['owner_id','zone','data_type']).size().reset_index(name='count')
                        st.write("Statistiques par propriétaire/zone/type:")
                        st.dataframe(owner_stats)
                    except Exception:
                        pass

                    # Répartition par zone et type
                    try:
                        pivot = bc_df.groupby(['zone','data_type']).size().unstack(fill_value=0)
                        st.write("Répartition par zone et type:")
                        st.dataframe(pivot)
                    except Exception:
                        pass
                    # Owners registry
                    owners_fp = reports_dir / "owners_registry.json"
                    if owners_fp.exists():
                        try:
                            import json
                            owners = json.loads(owners_fp.read_text(encoding="utf-8"))
                            with st.expander("Registre des possesseurs de données (par zone)", expanded=False):
                                st.json(owners)
                                with st.expander("Options registre (avancé)"):
                                    st.caption("Réinitialise le registre à partir des zones détectées (NDVI + IoT/tabulaire) — optionnel")
                                    if st.button("Réinitialiser le registre des possesseurs"):
                                        try:
                                            zones_cur = set(patch_df['zone'].astype(str).tolist()) if patch_df is not None and not patch_df.empty else set()
                                            # Si tabulaire chargé plus tard, il sera ajouté lors de la mise à jour blockchain
                                            new_reg = {}
                                            for z in sorted(zones_cur):
                                                new_reg[z] = {
                                                    "owner_id": str(uuid.uuid4()),
                                                    "name": f"Owner-{z}",
                                                    "email": f"{z.lower()}@example.org",
                                                    "org": "OrgAgri",
                                                    "secret": secrets.token_hex(32)
                                                }
                                            owners_fp.write_text(json.dumps(new_reg, indent=2), encoding="utf-8")
                                            st.success("Registre réinitialisé avec les zones NDVI courantes. Relancez la mise à jour blockchain après chargement tabulaire pour compléter.")
                                        except Exception as e:
                                            st.error(f"Réinitialisation registre échouée: {e}")
                        except Exception:
                            pass
                    # Download buttons
                    csv_fp = reports_dir / "blockchain_records.csv"
                    json_fp = reports_dir / "blockchain_records.json"
                    if csv_fp.exists():
                        st.download_button("Télécharger blockchain_records.csv", data=csv_fp.read_bytes(), file_name="blockchain_records.csv")
                    if json_fp.exists():
                        st.download_button("Télécharger blockchain_records.json", data=json_fp.read_text(encoding="utf-8"), file_name="blockchain_records.json")
        except Exception as e:
            st.error(f"Blockchain contrôle erreur: {e}")
        status.update(label="Contrôle blockchain terminé", state="complete")

    # Optional self-supervised pretraining (deferred: launch on demand to avoid blocking)
    if ssl_enabled:
        with st.expander("Pré-entraînement auto-supervisé (déclenchement manuel)", expanded=False):
            st.caption("Utilise les paramètres SSL saisis ci-dessus et le dossier de patches existants.")
            run_ssl_now = st.button("Lancer le pré-entraînement SSL", key="ssl_run_main")
            if run_ssl_now:
                with st.status("Pré-entraînement auto-supervisé", expanded=True) as status:
                    ds_root = out_patches_p / "imagesaug"
                    if not ds_root.exists():
                        ds_root = out_patches_p
                    try:
                        from train_cnn_lstm_transformer import RotationDataset, ContrastiveDataset
                        if ssl_task == "rotation":
                            ds = RotationDataset(ds_root, img_size=int(patch_size))
                        else:
                            ds = ContrastiveDataset(ds_root, img_size=int(patch_size))
                    except Exception as e:
                        st.error(f"Erreur création dataset SSL: {e}")
                        st.stop()
                    n = len(ds)
                    if n < 10:
                        st.warning("Trop peu d'images pour SSL. Ajoutez des patches/augmentations.")
                        st.stop()
                    val_len = max(1, int(0.1 * n))
                    train_len = n - val_len
                    from torch.utils.data import random_split
                    train_ds, val_ds = random_split(ds, [train_len, val_len])
                    drop_last = True if ssl_task == "contrastive" else False
                    train_loader = DataLoader(train_ds, batch_size=int(ssl_batch), shuffle=True, drop_last=drop_last)
                    val_loader = DataLoader(val_ds, batch_size=int(ssl_batch), shuffle=False, drop_last=drop_last)
                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    model = CNNLSTMTransformer(in_ch=3, d_model=int(d_model), num_layers=int(ssl_layers), nhead=int(ssl_heads), num_classes=4).to(device)
                    if ssl_task == "rotation":
                        criterion = nn.CrossEntropyLoss()
                        optimizer = torch.optim.AdamW(model.parameters(), lr=float(ssl_lr), weight_decay=1e-4)
                    else:
                        projector = nn.Sequential(
                            nn.Linear(int(d_model), int(d_model)), nn.ReLU(inplace=True),
                            nn.Linear(int(d_model), int(ssl_proj_dim))
                        ).to(device)
                        optimizer = torch.optim.AdamW(list(model.parameters()) + list(projector.parameters()), lr=float(ssl_lr), weight_decay=1e-4)
                    train_hist, val_hist = [], []
                    prog = st.progress(0)
                    for ep in range(1, int(ssl_epochs) + 1):
                        model.train()
                        total_loss, total_acc, total_n = 0.0, 0.0, 0
                        for batch in train_loader:
                            optimizer.zero_grad()
                            if ssl_task == "rotation":
                                x, y = batch
                                x = x.to(device); y = y.to(device)
                                logits = model(x)
                                loss = criterion(logits, y)
                                loss.backward(); optimizer.step()
                                bs = x.size(0); total_loss += loss.item() * bs
                                total_acc += (logits.argmax(1) == y).sum().item(); total_n += bs
                            else:
                                v1, v2 = batch
                                v1 = v1.to(device); v2 = v2.to(device)
                                h1 = model.forward_features(v1); h2 = model.forward_features(v2)
                                z1 = projector(h1); z2 = projector(h2)
                                loss = nt_xent_loss(z1, z2, temperature=float(ssl_temp))
                                loss.backward(); optimizer.step()
                                bs = v1.size(0); total_loss += loss.item() * bs; total_n += bs
                        tr_loss = total_loss / max(1, total_n)
                        tr_acc = (total_acc / max(1, total_n)) if ssl_task == "rotation" else None
                        model.eval(); v_total_loss = 0.0; v_total_acc = 0.0; v_total_n = 0
                        with torch.no_grad():
                            for batch in val_loader:
                                if ssl_task == "rotation":
                                    x, y = batch; x = x.to(device); y = y.to(device)
                                    logits = model(x); loss = criterion(logits, y)
                                    v_total_loss += loss.item() * x.size(0)
                                    v_total_acc += (logits.argmax(1) == y).sum().item(); v_total_n += y.size(0)
                                else:
                                    v1, v2 = batch; v1 = v1.to(device); v2 = v2.to(device)
                                    h1 = model.forward_features(v1); h2 = model.forward_features(v2)
                                    z1 = projector(h1); z2 = projector(h2)
                                    loss = nt_xent_loss(z1, z2, temperature=float(ssl_temp))
                                    v_total_loss += loss.item() * v1.size(0); v_total_n += v1.size(0)
                        v_loss = v_total_loss / max(1, v_total_n)
                        v_acc = (v_total_acc / max(1, v_total_n)) if ssl_task == "rotation" else None
                        train_hist.append(tr_loss if ssl_task == "contrastive" else (tr_loss, tr_acc))
                        val_hist.append(v_loss if ssl_task == "contrastive" else (v_loss, v_acc))
                        prog.progress(min(1.0, ep / float(ssl_epochs)))
                        if ssl_task == "rotation":
                            st.write(f"Epoch {ep}: train_loss={tr_loss:.4f} acc={tr_acc:.3f} | val_loss={v_loss:.4f} acc={v_acc:.3f}")
                        else:
                            st.write(f"Epoch {ep}: train_loss={tr_loss:.4f} | val_loss={v_loss:.4f}")
                    st.subheader("Courbes d'entraînement SSL")
                    import pandas as pds
                    if ssl_task == "rotation":
                        df_hist = pds.DataFrame({
                            "train_loss": [t[0] for t in train_hist],
                            "train_acc": [t[1] for t in train_hist],
                            "val_loss": [v[0] for v in val_hist],
                            "val_acc": [v[1] for v in val_hist],
                        })
                    else:
                        df_hist = pds.DataFrame({"train_loss": train_hist, "val_loss": val_hist})
                    st.line_chart(df_hist)
                    if ssl_task == "rotation":
                        ys, ps = [], []
                        with torch.no_grad():
                            for x, y in val_loader:
                                x = x.to(device); y = y.to(device)
                                logits = model(x); pred = logits.argmax(1)
                                ys.extend(y.cpu().numpy().tolist()); ps.extend(pred.cpu().numpy().tolist())
                        if ys:
                            cm = confusion_matrix(ys, ps, labels=[0,1,2,3])
                            fig, ax = plt.subplots(1,2, figsize=(10,4))
                            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax[0])
                            ax[0].set_title("Matrice de confusion (val)")
                            per_class_acc = cm.diagonal() / cm.sum(axis=1).clip(min=1)
                            ax[1].bar(["0","90","180","270"], per_class_acc); ax[1].set_ylim(0,1)
                            ax[1].set_title("Précision par classe")
                            st.pyplot(fig)
                    else:
                        sims_pos, feats = [], []
                        with torch.no_grad():
                            count = 0
                            for v1, v2 in val_loader:
                                v1 = v1.to(device); v2 = v2.to(device)
                                h1 = model.forward_features(v1); h2 = model.forward_features(v2)
                                z1 = nn.functional.normalize(h1, dim=1); z2 = nn.functional.normalize(h2, dim=1)
                                sims_pos.extend(((z1*z2).sum(dim=1)).cpu().numpy().tolist())
                                feats.append(z1.cpu().numpy()); feats.append(z2.cpu().numpy())
                                count += v1.size(0)
                                if count>512: break
                        if sims_pos:
                            fig, ax = plt.subplots(1,2, figsize=(12,4))
                            sns.histplot(sims_pos, bins=30, color="green", alpha=0.6, ax=ax[0])
                            ax[0].set_title("Similarités positives (cosine)")
                            X = np.concatenate(feats, axis=0) if feats else None
                            if X is not None and X.shape[0]>=10:
                                try:
                                    emb2d = TSNE(n_components=2, perplexity=15, init="pca", learning_rate="auto").fit_transform(X)
                                    ax[1].scatter(emb2d[:,0], emb2d[:,1], s=6, alpha=0.6)
                                    ax[1].set_title("t-SNE des embeddings")
                                except Exception as e:
                                    ax[1].text(0.5,0.5,f"t-SNE erreur: {e}", ha='center')
                            st.pyplot(fig)
                    ssl_dir = out_patches_p / "ssl_outputs"
                    ssl_dir.mkdir(parents=True, exist_ok=True)
                    ckpt = ssl_dir / f"ssl_{ssl_task}_d{int(d_model)}.pth"
                    state = {"model_state": model.state_dict(), "task": ssl_task, "hist": df_hist.to_dict(orient="list")}
                    if ssl_task == "contrastive":
                        state["projector_state"] = projector.state_dict()
                    torch.save(state, ckpt)
                    st.success(f"Checkpoint sauvegardé: {ckpt.as_posix()}")

    # Dedicated SSL form with its own submit button
    st.subheader("Exécuter uniquement le pré-entraînement SSL")
    with st.form("ssl_form"):
        ds_path2 = st.text_input("Dossier patches (utilisé pour SSL)", value=str(Path("D:/patches_ndvi_augmented")), autocomplete="off")
        patch_size2 = st.number_input("Taille patch (SSL)", min_value=32, max_value=1024, value=128, step=16, key="pssl2")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            task2 = st.selectbox("Tâche", options=["rotation", "contrastive"], index=1, key="task2")
        with c2:
            epochs2 = st.number_input("Époques", min_value=1, max_value=200, value=10, step=1, key="epochs2")
        with c3:
            batch2 = st.number_input("Batch", min_value=8, max_value=512, value=128, step=8, key="batch2")
        with c4:
            lr2 = st.number_input("LR", min_value=1e-6, max_value=1e-2, value=3e-4, step=1e-5, format="%f", key="lr2")
        c5, c6 = st.columns(2)
        with c5:
            heads2 = st.number_input("Têtes", min_value=1, max_value=8, value=4, step=1, key="heads2")
            layers2 = st.number_input("Couches", min_value=1, max_value=6, value=2, step=1, key="layers2")
        with c6:
            proj2 = st.number_input("Proj dim", min_value=16, max_value=512, value=64, step=16, key="proj2")
            temp2 = st.number_input("Température", min_value=0.05, max_value=1.0, value=0.2, step=0.05, key="temp2")
        ssl_submit2 = st.form_submit_button("Lancer le pré-entraînement SSL")

    if ssl_submit2:
        ds_root = Path(ds_path2)
        ds_use = ds_root / "imagesaug" if (ds_root / "imagesaug").exists() else ds_root
        try:
            from train_cnn_lstm_transformer import RotationDataset, ContrastiveDataset
            if task2 == "rotation":
                ds = RotationDataset(ds_use, img_size=int(patch_size2))
            else:
                ds = ContrastiveDataset(ds_use, img_size=int(patch_size2))
        except Exception as e:
            st.error(f"Erreur dataset SSL: {e}")
            st.stop()
        n = len(ds)
        if n < 10:
            st.warning("Trop peu d'images pour SSL.")
            st.stop()
        val_len = max(1, int(0.1 * n))
        train_len = n - val_len
        from torch.utils.data import random_split
        train_ds, val_ds = random_split(ds, [train_len, val_len])
        drop_last = True if task2 == "contrastive" else False
        train_loader = DataLoader(train_ds, batch_size=int(batch2), shuffle=True, drop_last=drop_last)
        val_loader = DataLoader(val_ds, batch_size=int(batch2), shuffle=False, drop_last=drop_last)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = CNNLSTMTransformer(in_ch=3, d_model=int(d_model), num_layers=int(layers2), nhead=int(heads2), num_classes=4).to(device)
        if task2 == "rotation":
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr2), weight_decay=1e-4)
        else:
            projector = nn.Sequential(
                nn.Linear(int(d_model), int(d_model)), nn.ReLU(inplace=True),
                nn.Linear(int(d_model), int(proj2))
            ).to(device)
            optimizer = torch.optim.AdamW(list(model.parameters()) + list(projector.parameters()), lr=float(lr2), weight_decay=1e-4)
        train_hist, val_hist = [], []
        prog = st.progress(0)
        for ep in range(1, int(epochs2) + 1):
            model.train(); total_loss = 0.0; total_acc = 0.0; total_n = 0
            for batch in train_loader:
                optimizer.zero_grad()
                if task2 == "rotation":
                    x, y = batch; x = x.to(device); y = y.to(device)
                    logits = model(x); loss = criterion(logits, y)
                    loss.backward(); optimizer.step()
                    bs = x.size(0); total_loss += loss.item() * bs
                    total_acc += (logits.argmax(1) == y).sum().item(); total_n += bs
                else:
                    v1, v2 = batch; v1 = v1.to(device); v2 = v2.to(device)
                    h1 = model.forward_features(v1); h2 = model.forward_features(v2)
                    z1 = projector(h1); z2 = projector(h2)
                    loss = nt_xent_loss(z1, z2, temperature=float(temp2))
                    loss.backward(); optimizer.step()
                    bs = v1.size(0); total_loss += loss.item() * bs; total_n += bs
            tr_loss = total_loss / max(1, total_n)
            tr_acc = (total_acc / max(1, total_n)) if task2 == "rotation" else None
            model.eval(); v_total_loss = 0.0; v_total_acc = 0.0; v_total_n = 0
            with torch.no_grad():
                for batch in val_loader:
                    if task2 == "rotation":
                        x, y = batch; x = x.to(device); y = y.to(device)
                        logits = model(x); loss = criterion(logits, y)
                        v_total_loss += loss.item() * x.size(0)
                        v_total_acc += (logits.argmax(1) == y).sum().item(); v_total_n += y.size(0)
                    else:
                        v1, v2 = batch; v1 = v1.to(device); v2 = v2.to(device)
                        h1 = model.forward_features(v1); h2 = model.forward_features(v2)
                        z1 = projector(h1); z2 = projector(h2)
                        loss = nt_xent_loss(z1, z2, temperature=float(temp2))
                        v_total_loss += loss.item() * v1.size(0); v_total_n += v1.size(0)
            v_loss = v_total_loss / max(1, v_total_n)
            v_acc = (v_total_acc / max(1, v_total_n)) if task2 == "rotation" else None
            train_hist.append(tr_loss if task2 == "contrastive" else (tr_loss, tr_acc))
            val_hist.append(v_loss if task2 == "contrastive" else (v_loss, v_acc))
            prog.progress(min(1.0, ep / float(epochs2)))
            if task2 == "rotation":
                st.write(f"Epoch {ep}: train_loss={tr_loss:.4f} acc={tr_acc:.3f} | val_loss={v_loss:.4f} acc={v_acc:.3f}")
            else:
                st.write(f"Epoch {ep}: train_loss={tr_loss:.4f} | val_loss={v_loss:.4f}")
        # Curves
        import pandas as pds
        if task2 == "rotation":
            df_hist2 = pds.DataFrame({
                "train_loss": [t[0] for t in train_hist],
                "train_acc": [t[1] for t in train_hist],
                "val_loss": [v[0] for v in val_hist],
                "val_acc": [v[1] for v in val_hist],
            })
        else:
            df_hist2 = pds.DataFrame({"train_loss": train_hist, "val_loss": val_hist})
        st.line_chart(df_hist2)
        # Advanced stats
        if task2 == "rotation":
            ys, ps = [], []
            with torch.no_grad():
                for x, y in val_loader:
                    x = x.to(device); y = y.to(device)
                    logits = model(x); pred = logits.argmax(1)
                    ys.extend(y.cpu().numpy().tolist()); ps.extend(pred.cpu().numpy().tolist())
            if ys:
                cm = confusion_matrix(ys, ps, labels=[0,1,2,3])
                fig, ax = plt.subplots(1,2, figsize=(10,4))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax[0])
                ax[0].set_title("Matrice de confusion (val)")
                per_class_acc = cm.diagonal() / cm.sum(axis=1).clip(min=1)
                ax[1].bar(["0","90","180","270"], per_class_acc)
                ax[1].set_ylim(0,1); ax[1].set_title("Précision par classe")
                st.pyplot(fig)
        else:
            sims_pos = []; feats = []
            with torch.no_grad():
                count = 0
                for v1, v2 in val_loader:
                    v1 = v1.to(device); v2 = v2.to(device)
                    h1 = model.forward_features(v1); h2 = model.forward_features(v2)
                    z1 = nn.functional.normalize(h1, dim=1); z2 = nn.functional.normalize(h2, dim=1)
                    sims_pos.extend(((z1*z2).sum(dim=1)).cpu().numpy().tolist())
                    feats.append(z1.cpu().numpy()); feats.append(z2.cpu().numpy())
                    count += v1.size(0)
                    if count>512: break
            if sims_pos:
                fig, ax = plt.subplots(1,2, figsize=(12,4))
                sns.histplot(sims_pos, bins=30, color="green", alpha=0.6, ax=ax[0])
                ax[0].set_title("Similarités positives (cosine)")
                X = np.concatenate(feats, axis=0) if feats else None
                if X is not None and X.shape[0]>=10:
                    try:
                        emb2d = TSNE(n_components=2, perplexity=15, init="pca", learning_rate="auto").fit_transform(X)
                        ax[1].scatter(emb2d[:,0], emb2d[:,1], s=6, alpha=0.6)
                        ax[1].set_title("t-SNE des embeddings")
                    except Exception as e:
                        ax[1].text(0.5,0.5,f"t-SNE erreur: {e}", ha='center')
                st.pyplot(fig)

    with st.status("Chargement des données tabulaires", expanded=True) as status:
        # Charger depuis synthetic/ et processed/
        tab_df = load_tabular(Path(yields_csv) if yields_csv else None, Path(synthetic_dir), Path(processed_dir))
        # Fusionner/compléter avec by_region s'il existe
        try:
            byreg = read_by_region_csvs(Path(by_region_dir))
        except Exception:
            byreg = pd.DataFrame()
        if byreg is not None and not byreg.empty:
            if tab_df is None or tab_df.empty:
                tab_df = byreg
            else:
                # Fusion extérieure pour conserver toutes les colonnes
                base_cols = [c for c in ["zone","date"] if c in byreg.columns and c in tab_df.columns]
                if base_cols:
                    tab_df = pd.merge(tab_df, byreg, on=base_cols, how="outer")
                else:
                    # Alignement minimal si colonnes clés manquantes
                    tab_df = pd.concat([tab_df, byreg], ignore_index=True)
        st.write(f"Tabulaire: {0 if tab_df is None else len(tab_df)} lignes")
        if tab_df is not None and not tab_df.empty:
            st.dataframe(tab_df.head(20))
        status.update(label="Tabulaire chargé", state="complete")

    # Blockchain update including IoT/tabular records
    with st.expander("Blockchain (mise à jour avec IoT/tabulaire)", expanded=False):
        status = st.status("Mise à jour Blockchain", expanded=False)
        reports_dir = out_patches_p / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        try:
            bc_df2 = create_blockchain_records(pd.DataFrame(), tab_df if tab_df is not None else pd.DataFrame(), reports_dir, include_ndvi=False)
            st.write(f"Enregistrements blockchain (mis à jour): {0 if bc_df2 is None else len(bc_df2)}")
            # Create and expose summary artifacts
            if bc_df2 is not None and not bc_df2.empty:
                pivot = bc_df2.groupby(["zone", "data_type"]).size().reset_index(name="count")
                try:
                    pivot_fp = reports_dir / "blockchain_summary.csv"
                    pivot.to_csv(pivot_fp.as_posix(), index=False)
                    # Build LaTeX table
                    lines = [
                        "\\begin{table}[ht]",
                        "\\centering",
                        "\\caption{Blockchain Records by Zone and Type}",
                        "\\begin{tabular}{lll}",
                        "\\toprule",
                        "Zone & Data Type & Count \\\\",
                        "\\midrule",
                    ]
                    for _, r in pivot.iterrows():
                        z = str(r["zone"]).replace("&", "\\&")
                        dt = str(r["data_type"]).replace("&", "\\&")
                        cnt = int(r["count"])
                        lines.append(f"{z} & {dt} & {cnt} \\\\")
                    lines += [
                        "\\bottomrule",
                        "\\end{tabular}",
                        "\\label{tab:blockchain_summary}",
                        "\\end{table}",
                    ]
                    tex_fp = reports_dir / "blockchain_summary_table.tex"
                    tex_fp.write_text("\n".join(lines), encoding="utf-8")
                    st.success("Résumé blockchain généré (CSV + LaTeX)")
                    st.download_button("Télécharger blockchain_summary.csv", data=pivot_fp.read_bytes(), file_name="blockchain_summary.csv")
                    st.download_button("Télécharger blockchain_summary_table.tex", data=tex_fp.read_text(encoding="utf-8"), file_name="blockchain_summary_table.tex")
                except Exception as e:
                    st.error(f"Résumé blockchain erreur: {e}")
            # Updated downloads
            csv_fp = reports_dir / "blockchain_records.csv"
            json_fp = reports_dir / "blockchain_records.json"
            if csv_fp.exists():
                st.download_button("Télécharger (mis à jour) blockchain_records.csv", data=csv_fp.read_bytes(), file_name="blockchain_records.csv")
            if json_fp.exists():
                st.download_button("Télécharger (mis à jour) blockchain_records.json", data=json_fp.read_text(encoding="utf-8"), file_name="blockchain_records.json")
        except Exception as e:
            st.error(f"Mise à jour blockchain erreur: {e}")
        status.update(label="Mise à jour blockchain terminée", state="complete")

    with st.status("Construction du dataset séquentiel", expanded=True) as status:
        tab_only_mode = (patch_df is None or patch_df.empty)
        if tab_only_mode:
            st.write("Mode tabulaire uniquement: aucune image de patch NDVI détectée. Construction des séquences depuis CSV/Excel (indices dérivés).")
            dataset = TabSeqDataset(tab_df if tab_df is not None else pd.DataFrame(), seq_len=int(seq_len), img_size=int(patch_size))
        else:
            dataset = ImgTabSeqDataset(patch_df, tab_df, seq_len=int(seq_len), img_size=int(patch_size))
        n = len(dataset)
        st.write(f"Séquences disponibles: {n}")
        if n == 0:
            st.error("Dataset vide. Fournissez soit des patches NDVI (.png) avec noms incluant zone/date, soit des fichiers CSV/Excel (synthetic/processed) contenant les colonnes zone,date et au moins seq_len entrées par zone.")
            try:
                if tab_df is not None and not tab_df.empty:
                    counts = tab_df.groupby('zone').size().reset_index(name='n_rows').sort_values('n_rows', ascending=False)
                    st.write("Lignes par zone (tabulaire):")
                    st.dataframe(counts)
                    st.info("Astuces: réduisez seq_len, vérifiez zone/date/year, et que chaque zone ait ≥ seq_len entrées.")
            except Exception:
                pass
            status.update(label="Dataset vide", state="error")
            return
        idxs = np.arange(n)
        np.random.shuffle(idxs)
        n_val = max(1, int(0.2 * n))
        val_idx = idxs[:n_val]
        train_idx = idxs[n_val:]
        # Helper pour sous-ensembles
        from torch.utils.data import Dataset as _DS
        class _Sub(_DS):
            def __init__(self, base, idxs):
                self.base = base; self.idxs = idxs
            def __len__(self):
                return len(self.idxs)
            def __getitem__(self, i):
                return self.base[int(self.idxs[i])]
        train_ds = _Sub(dataset, train_idx)
        val_ds = _Sub(dataset, val_idx)
        train_loader = DataLoader(train_ds, batch_size=int(batch_size), shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=int(batch_size), shuffle=False)
        st.write(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Tab dims: {len(dataset.tab_cols)}")
        status.update(label="Dataset construit", state="complete")

    # Affichage immédiat des paramètres de simulation (hybride)
    st.subheader("Paramètres de simulation (modèle hybride)")
    try:
        sim_params = {
            "device": str(device),
            "d_model": int(d_model),
            "seq_len": int(seq_len),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "learning_rate": float(lr),
            "tab_dim": int(len(dataset.tab_cols)),
            "train_size": int(len(train_ds)),
            "val_size": int(len(val_ds)),
            "patch_size_px": int(patch_size),
            "ndvi_range": str(value_range),
        }
        st.json(sim_params)
    except Exception:
        pass

    yield_available = False
    if tab_df is not None and not tab_df.empty and "yield" in tab_df.columns:
        try:
            yield_available = pd.api.types.is_numeric_dtype(tab_df["yield"]) and not tab_df["yield"].isna().all()
        except Exception:
            yield_available = False

    # Section entraînement supervisé contrôlée par bouton
    st.subheader("Entraînement supervisé (modèle hybride / tabulaire)")
    if not yield_available:
        st.info("Aucun label de rendement détecté. Veuillez fournir un CSV avec les colonnes zone,date,yield pour activer l'entraînement supervisé.")
    do_train = st.button("Entraîner le modèle hybride", disabled=not yield_available)
    # Option 'Run All': chaîne entraînement → évaluation → ablation → tuning
    col_ra, col_rb = st.columns(2)
    with col_ra:
        trials_all = st.number_input("Essais tuning (Run All)", min_value=2, max_value=20, value=6, step=1, key="trials_all")
    with col_rb:
        do_run_all = st.button("Exécuter tout (train → eval → ablation → tuning)", disabled=not yield_available)

    # Quick ablation/tuning controls near training
    qc1, qc2 = st.columns(2)
    with qc1:
        do_ablation_quick = st.button("Ablation (rapide)", disabled=not yield_available)
    with qc2:
        trials_quick = st.number_input("Essais tuning (rapide)", min_value=2, max_value=20, value=4, step=1, key="trials_quick")
        do_tuning_quick = st.button("Tuning (rapide)", disabled=not yield_available)
    if do_train and yield_available:
        with st.status("Entraînement supervisé", expanded=True) as status:
            tab_only_mode = (patch_df is None or patch_df.empty)
            if tab_only_mode:
                mlp = MLPHead(in_dim=len(dataset.tab_cols), out_dim=int(d_model))
                model = TabOnlyModel(mlp=mlp, hidden=int(d_model)).to(device)
            else:
                model = HybridModel(d_model=int(d_model), tab_dim=len(dataset.tab_cols), lstm_hidden=int(d_model), bidirectional=True).to(device)
            train_supervised(model, train_loader, val_loader, device, int(epochs), float(lr))
            status.update(label="Entraînement terminé", state="complete")
            # Conserver le modèle et le dataset pour prédictions futures
            st.session_state['trained_model'] = model
            st.session_state['dataset_obj'] = dataset
            # Sauvegarde checkpoint + paramètres
            try:
                outd = Path("outputs"); outd.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), (outd / "hybrid_model.pth").as_posix())
                params = {
                    "mode": "tab-only" if tab_only_mode else "hybrid",
                    "d_model": int(d_model),
                    "lstm_hidden": int(d_model),
                    "tab_dim": int(len(dataset.tab_cols)),
                    "seq_len": int(seq_len),
                    "epochs": int(epochs),
                    "lr": float(lr),
                    "features": list(dataset.tab_cols),
                }
                (outd / "hybrid_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
                st.success(f"Modèle et paramètres sauvegardés dans {outd.as_posix()}")
            except Exception as e:
                st.warning(f"Sauvegarde modèle échouée: {e}")

        with st.status("Évaluation & Rapports", expanded=True) as status:
            rows_eval = []
            model.eval()
            with torch.no_grad():
                for s in range(len(dataset)):
                    b = dataset[s]
                    x = b["images"].unsqueeze(0).to(device)
                    tab = b["tabular"].unsqueeze(0).to(device) if b["tabular"].ndim > 1 else None
                    y_true = b["yield"].numpy() if b["yield"] is not None else None
                    y_pred, _ = model(x, tab)
                    y_hat = y_pred.squeeze(0).cpu().numpy()
                    for dtt, t, p in zip(b["dates"], (y_true if y_true is not None else [np.nan]*len(b["dates"])), y_hat):
                        rows_eval.append({"zone": b["zone"], "date": dtt, "yield_true": t, "yield_pred": p})
            res = pd.DataFrame(rows_eval)
            res_valid = res.dropna(subset=["yield_true"]) if not res.empty else pd.DataFrame()
            if not res_valid.empty:
                mres = metrics_performance(res_valid["yield_true"].to_numpy(), res_valid["yield_pred"].to_numpy())
                st.session_state['perf'] = mres
                st.subheader("Performances globales")
                st.json(mres)
                # Écrire les métriques dans l'article LaTeX
                try:
                    tex_path = Path("article hybrid") / "article12.tex"
                    if tex_path.exists():
                        snippet = "\n% Auto-generated metrics\n\\section*{{Performances du modèle hybride}}\nMAE={mae:.4f}, RMSE={rmse:.4f}, R^2={r2:.4f}.\n".format(
                            mae=float(mres['MAE']), rmse=float(mres['RMSE']), r2=float(mres['R2'])
                        )
                        txt = tex_path.read_text(encoding="utf-8")
                        if "Performances du modèle hybride" not in txt:
                            tex_path.write_text(txt + snippet, encoding="utf-8")
                        else:
                            # Replace existing section
                            import re as _re
                            txt = _re.sub(r"\\section\*\{Performances du modèle hybride\}.*", snippet, txt, flags=_re.S)
                            tex_path.write_text(txt, encoding="utf-8")
                except Exception:
                    pass
                try:
                    import json as _json
                    st.download_button(
                        "Télécharger les métriques (JSON)",
                        data=_json.dumps(mres, indent=2),
                        file_name="metrics_globales.json",
                        mime="application/json",
                    )
                except Exception:
                    pass
            plots_dir = out_patches_p / "reports"
            for z, g in (res_valid.groupby("zone") if not res_valid.empty else []):
                plot_results(g.sort_values("date"), plots_dir, z)
            csv_path = plots_dir / "predictions_par_zone.csv"
            plots_dir.mkdir(parents=True, exist_ok=True)
            res.to_csv(csv_path.as_posix(), index=False)
            st.success(f"Rapports enregistrés: {plots_dir}")
            st.write(csv_path.as_posix())
            status.update(label="Évaluation terminée", state="complete")

    # Run All pipeline (train → eval → ablation → tuning)
    if do_run_all and yield_available:
        # Train
        with st.status("[1/4] Entraînement supervisé", expanded=True) as status:
            tab_only_mode = (patch_df is None or patch_df.empty)
            if tab_only_mode:
                mlp = MLPHead(in_dim=len(dataset.tab_cols), out_dim=int(d_model))
                model = TabOnlyModel(mlp=mlp, hidden=int(d_model)).to(device)
            else:
                model = HybridModel(d_model=int(d_model), tab_dim=len(dataset.tab_cols), lstm_hidden=int(d_model), bidirectional=True).to(device)
            train_supervised(model, train_loader, val_loader, device, int(epochs), float(lr))
            status.update(label="[1/4] Entraînement terminé", state="complete")
            st.session_state['trained_model'] = model
            st.session_state['dataset_obj'] = dataset
            # Save immediately
            try:
                outd = Path("outputs"); outd.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), (outd / "hybrid_model.pth").as_posix())
                params = {
                    "mode": "tab-only" if tab_only_mode else "hybrid",
                    "d_model": int(d_model),
                    "lstm_hidden": int(d_model),
                    "tab_dim": int(len(dataset.tab_cols)),
                    "seq_len": int(seq_len),
                    "epochs": int(epochs),
                    "lr": float(lr),
                    "features": list(dataset.tab_cols),
                }
                (outd / "hybrid_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
            except Exception:
                pass
        # Eval
        with st.status("[2/4] Évaluation & Rapports", expanded=True) as status:
            rows_eval = []
            model.eval()
            with torch.no_grad():
                for s in range(len(dataset)):
                    b = dataset[s]
                    x = b["images"].unsqueeze(0).to(device)
                    tab = b["tabular"].unsqueeze(0).to(device) if b["tabular"].ndim > 1 else None
                    y_true = b["yield"].numpy() if b["yield"] is not None else None
                    y_pred, _ = model(x, tab)
                    y_hat = y_pred.squeeze(0).cpu().numpy()
                    for dtt, t, p in zip(b["dates"], (y_true if y_true is not None else [np.nan]*len(b["dates"])), y_hat):
                        rows_eval.append({"zone": b["zone"], "date": dtt, "yield_true": t, "yield_pred": p})
            res = pd.DataFrame(rows_eval)
            res_valid = res.dropna(subset=["yield_true"]) if not res.empty else pd.DataFrame()
            if not res_valid.empty:
                mres = metrics_performance(res_valid["yield_true"].to_numpy(), res_valid["yield_pred"].to_numpy())
                st.session_state['perf'] = mres
                st.subheader("Performances globales")
                st.json(mres)
            plots_dir = out_patches_p / "reports"
            for z, g in (res_valid.groupby("zone") if not res_valid.empty else []):
                plot_results(g.sort_values("date"), plots_dir, z)
            plots_dir.mkdir(parents=True, exist_ok=True)
            (plots_dir / "predictions_par_zone.csv").write_text(res.to_csv(index=False), encoding="utf-8")
            status.update(label="[2/4] Évaluation terminée", state="complete")
        # Ablation
        with st.status("[3/4] Étude d'ablation", expanded=True) as status:
            try:
                run_ablation(dataset, train_loader, val_loader, device, plots_dir, epochs=max(3, int(epochs)//2), lr=float(lr))
                ab_csv = plots_dir / "ablation_metrics.csv"
                if ab_csv.exists():
                    df_ab = pd.read_csv(ab_csv)
                    if not df_ab.empty:
                        st.dataframe(df_ab)
                status.update(label="[3/4] Ablation terminée", state="complete")
                # Export LaTeX
                try:
                    tex_path = Path("article hybrid") / "article12.tex"
                    if tex_path.exists():
                        lines = ["\\section*{Ablation du modèle hybride}", "\\begin{tabular}{lrrr}", "Model & MAE & RMSE & R^2 \\ ", "\\hline"]
                        for _, r in df_ab.iterrows():
                            lines.append(f"{r['model']} & {float(r['MAE']):.4f} & {float(r['RMSE']):.4f} & {float(r['R2']):.4f} \\ ")
                        lines += ["\\end{tabular}"]
                        txt = tex_path.read_text(encoding="utf-8")
                        tex_path.write_text(txt + "\n" + "\n".join(lines), encoding="utf-8")
                except Exception:
                    pass
            except Exception as e:
                st.error(f"Ablation erreur: {e}")
        # Tuning
        with st.status("[4/4] Tuning d'hyperparamètres", expanded=True) as status:
            try:
                run_tuning(dataset, train_loader, val_loader, device, plots_dir, trials=int(trials_all), base_lr=float(lr), base_d_model=int(d_model))
                tn_csv = plots_dir / "tuning_results.csv"
                if tn_csv.exists():
                    df_tn = pd.read_csv(tn_csv)
                    if not df_tn.empty and 'R2' in df_tn.columns:
                        best_r2 = float(df_tn['R2'].max())
                        st.session_state['best_tuning_r2'] = best_r2
                        st.dataframe(df_tn)
                status.update(label="[4/4] Tuning terminé", state="complete")
                # Export LaTeX
                try:
                    tex_path = Path("article hybrid") / "article12.tex"
                    if tex_path.exists():
                        lines = ["\\section*{Tuning du modèle hybride}", "\\begin{tabular}{rrrrrr}", "d\\_model & lstm\\_hidden & lr & MAE & RMSE & R^2 \\ ", "\\hline"]
                        for _, r in df_tn.iterrows():
                            lines.append(f"{int(r['d_model'])} & {int(r['lstm_hidden'])} & {float(r['lr']):.1e} & {float(r['MAE']):.4f} & {float(r['RMSE']):.4f} & {float(r['R2']):.4f} \\ ")
                        lines += ["\\end{tabular}"]
                        txt = tex_path.read_text(encoding="utf-8")
                        tex_path.write_text(txt + "\n" + "\n".join(lines), encoding="utf-8")
                except Exception:
                    pass
            except Exception as e:
                st.error(f"Tuning erreur: {e}")

    # Handle quick ablation/tuning
    if do_ablation_quick and yield_available:
        st.info("Ablation (rapide) en cours…")
        try:
            plots_dir = out_patches_p / "reports"
            run_ablation(dataset, train_loader, val_loader, device, plots_dir, epochs=max(3, int(epochs)//2), lr=float(lr))
            ab_csv = plots_dir / "ablation_metrics.csv"
            if ab_csv.exists():
                df_ab = pd.read_csv(ab_csv)
                if not df_ab.empty:
                    st.subheader("Résumé des performances (ablation)")
                    st.dataframe(df_ab)
                    try:
                        tex_path = Path("article hybrid") / "article12.tex"
                        if tex_path.exists():
                            lines = ["\\section*{Ablation (rapide)}", "\\begin{tabular}{lrrr}", "Model & MAE & RMSE & R^2 \\ ", "\\hline"]
                            for _, r in df_ab.iterrows():
                                lines.append(f"{r['model']} & {float(r['MAE']):.4f} & {float(r['RMSE']):.4f} & {float(r['R2']):.4f} \\ ")
                            lines += ["\\end{tabular}"]
                            txt = tex_path.read_text(encoding="utf-8")
                            tex_path.write_text(txt + "\n" + "\n".join(lines), encoding="utf-8")
                    except Exception:
                        pass
            st.success("Ablation terminée")
        except Exception as e:
            st.error(f"Ablation erreur: {e}")

    if do_tuning_quick and yield_available:
        st.info("Tuning (rapide) en cours…")
        try:
            plots_dir = out_patches_p / "reports"
            run_tuning(dataset, train_loader, val_loader, device, plots_dir, trials=int(trials_quick), base_lr=float(lr), base_d_model=int(d_model))
            tn_csv = plots_dir / "tuning_results.csv"
            if tn_csv.exists():
                df_tn = pd.read_csv(tn_csv)
                if not df_tn.empty and 'R2' in df_tn.columns:
                    st.subheader("Résumé des performances (tuning)")
                    st.dataframe(df_tn)
                    best_r2 = float(df_tn['R2'].max())
                    st.session_state['best_tuning_r2'] = best_r2
                    try:
                        tex_path = Path("article hybrid") / "article12.tex"
                        if tex_path.exists():
                            lines = ["\\section*{Tuning (rapide)}", "\\begin{tabular}{rrrrrr}", "d\\_model & lstm\\_hidden & lr & MAE & RMSE & R^2 \\ ", "\\hline"]
                            for _, r in df_tn.iterrows():
                                lines.append(f"{int(r['d_model'])} & {int(r['lstm_hidden'])} & {float(r['lr']):.1e} & {float(r['MAE']):.4f} & {float(r['RMSE']):.4f} & {float(r['R2']):.4f} \\ ")
                            lines += ["\\end{tabular}"]
                            txt = tex_path.read_text(encoding="utf-8")
                            tex_path.write_text(txt + "\n" + "\n".join(lines), encoding="utf-8")
                    except Exception:
                        pass
            st.success("Tuning terminé")
        except Exception as e:
            st.error(f"Tuning erreur: {e}")

    # Advanced figures and interpretability
    st.subheader("Figures avancées & interprétabilité")
    plots_dir = out_patches_p / "reports"
    figs = {
        "Parité (observé vs prédit)": plots_dir / "yield_parity.png",
        "Histogramme des résidus": plots_dir / "yield_residual_hist.png",
        "QQ-plot des résidus": plots_dir / "yield_residual_qq.png",
        "Bland–Altman": plots_dir / "yield_bland_altman.png",
        "Indices: heatmap métriques": plots_dir / "indices_metrics_heatmap.png",
        "SHAP (tabulaire)": plots_dir / "shap_tabular_importance.png",
        "LIME (tabulaire)": plots_dir / "lime_tabular_importance.png",
        "LIME (image, t final)": plots_dir / "lime_image_tfinal.png",
    }
    cols = st.columns(3)
    i = 0
    for title, fp in figs.items():
        if fp.exists():
            with cols[i % 3]:
                st.image(fp.as_posix(), caption=title, use_column_width=True)
            i += 1
    # Saliency images
    saliency_files = sorted(list(plots_dir.glob("saliency_t*.png")))[:6]
    if saliency_files:
        st.write("Saliency (importance par image/temps)")
        st.image([f.as_posix() for f in saliency_files], caption=[f.name for f in saliency_files], width=220)
    # LIME multi-timestep images
    lime_files = sorted(list(plots_dir.glob("lime_image_t*.png")))[:6]
    if lime_files:
        st.write("LIME (segments pro-high yield) multi-temps")
        st.image([f.as_posix() for f in lime_files], caption=[f.name for f in lime_files], width=220)

    # Captions export
    st.markdown("---")
    st.subheader("Exporter des légendes (article)")
    metrics_txt = (plots_dir / "metrics_summary.txt")
    default_caption = ""
    if metrics_txt.exists():
        try:
            default_caption = metrics_txt.read_text(encoding="utf-8")
        except Exception:
            default_caption = ""
    cap = st.text_area("Légendes/Descriptions à exporter (Markdown)", value=default_caption, height=200)
    st.download_button("Télécharger les légendes", data=cap, file_name="captions.md", mime="text/markdown")
    # Additional figure captions
    fig_cap = (plots_dir / "figures_captions.md")
    if fig_cap.exists():
        try:
            txt = fig_cap.read_text(encoding="utf-8")
            st.text_area("Captions supplémentaires (figures)", value=txt, height=200)
            st.download_button("Télécharger figures_captions.md", data=txt, file_name="figures_captions.md", mime="text/markdown")
        except Exception:
            pass

    

    # LIME multi-temps controls
    st.subheader("LIME multi-temps (contrôle)")
    max_steps = st.number_input("Max pas LIME (0 = tous)", min_value=0, max_value=32, value=0, step=1)
    do_lime_multi = st.button("Générer LIME multi-temps")
    if do_lime_multi:
        try:
            sample0 = dataset[0]
            T = sample0["images"].shape[0] if hasattr(sample0["images"], 'shape') else 0
            steps = list(range(T))
            ms = int(max_steps)
            if ms > 0:
                steps = steps[:ms]
            total = len(steps) + 1  # +1 for final timestep LIME
            prog = st.progress(0)
            # Regenerate final-timestep LIME first
            explain_image_lime(model, sample0, device, plots_dir)
            prog.progress(min(1.0, 1/total))
            # Per timestep
            for i, t in enumerate(steps, start=1):
                explain_image_lime_timestep(model, sample0, device, plots_dir, t_index=t, num_samples=600)
                prog.progress(min(1.0, (i+1)/total))
            st.success("LIME multi-temps généré")
        except Exception as e:
            st.error(f"LIME multi-temps erreur: {e}")

    # (Section d'affichage ablation/tuning consolidée plus haut; doublon supprimé)

    # Prévision années futures (utilise le dernier pas temporel comme base)
    with st.expander("Prévoir années futures", expanded=False):
        if 'trained_model' not in st.session_state or st.session_state['trained_model'] is None:
            st.info("Entraînez le modèle hybride pour activer les prédictions futures.")
        else:
            mdl = st.session_state['trained_model']
            ds = st.session_state.get('dataset_obj', None)
            if ds is None or len(ds) == 0:
                st.warning("Dataset indisponible pour les prédictions.")
            else:
                zones = sorted(list(ds.groups.keys())) if hasattr(ds, 'groups') else []
                colp1, colp2 = st.columns(2)
                with colp1:
                    z_sel = st.selectbox("Région", options=zones, index=0 if zones else None)
                    years_ahead = st.number_input("Années à prévoir", min_value=1, max_value=20, value=3, step=1)
                with colp2:
                    baseline_y = st.number_input("Baseline yield (t/ha)", min_value=0.0, value=500.0)
                    by_region_dir2 = st.text_input("Dossier by_region", value=str(Path("C:/Users/HP/Desktop/masque geotiff/synthetic/by_region")), autocomplete="off")
                do_predict = st.button("Générer prédictions futures et écrire CSV + blockchain")

                if do_predict and z_sel:
                    try:
                        import pandas as _pd
                        from pathlib import Path as _Path
                        # Prendre un échantillon de la région sélectionnée (dernier segment)
                        g = ds.groups.get(z_sel)
                        if g is None or g.empty:
                            st.error("Aucun patch/échantillon pour cette région.")
                        else:
                            # Utiliser le premier index disponible pour la région
                            # Chercher la première occurrence de z_sel dans ds.index
                            idx_for_zone = None
                            for i, (zname, s) in enumerate(ds.index):
                                if zname == z_sel:
                                    idx_for_zone = i
                                    break
                            if idx_for_zone is None:
                                st.error("Impossible de localiser un échantillon pour la région.")
                            else:
                                sample = ds[int(idx_for_zone)]
                                x = sample["images"].unsqueeze(0).to(device)
                                tab = sample["tabular"].unsqueeze(0).to(device) if sample["tabular"].ndim > 1 else None
                                mdl.eval()
                                with torch.no_grad():
                                    y_pred, idx_pred = mdl(x, tab)
                                y_last = float(y_pred[0, -1].cpu().numpy())
                                idx_last = idx_pred[0, -1].cpu().numpy() if idx_pred is not None else None
                                # Déterminer les années futures à partir du dernier year connu en by_region
                                folder = _Path(by_region_dir2)
                                rslug = str(z_sel).strip().lower().replace(" ", "-")
                                candidates = list(folder.glob(f"*{rslug}*_yields.csv"))
                                target = candidates[0] if candidates else (folder / f"{rslug}_yields.csv")
                                last_year = None
                                if target.exists():
                                    df_old = _pd.read_csv(target)
                                    if 'year' in df_old.columns and not df_old.empty:
                                        try:
                                            last_year = int(_pd.to_numeric(df_old['year'], errors='coerce').dropna().max())
                                        except Exception:
                                            last_year = None
                                if last_year is None:
                                    # Sinon utiliser la dernière date connue du sample
                                    try:
                                        dates = sample['dates']
                                        yrs = [d.year if hasattr(d, 'year') else None for d in dates]
                                        yrs = [y for y in yrs if y is not None]
                                        last_year = max(yrs) if yrs else 2025
                                    except Exception:
                                        last_year = 2025
                                fut_years = list(range(last_year + 1, last_year + 1 + int(years_ahead)))
                                rows = []
                                for Y in fut_years:
                                    row = {
                                        "region_id": 0,
                                        "region": z_sel,
                                        "year": int(Y),
                                        "yield_t_ha": y_last,
                                        "yield_kg_ha": y_last * 1000.0,
                                        "baseline_yield": baseline_y,
                                        "anomaly": y_last - baseline_y,
                                        "anomaly_pct": ((y_last - baseline_y) / baseline_y * 100.0) if baseline_y > 0 else 0.0,
                                    }
                                    # Si certaines features tabulaires correspondantes existent, remplir depuis idx_last
                                    if idx_last is not None and hasattr(ds, 'tab_cols') and ds.tab_cols:
                                        for j, fname in enumerate(ds.tab_cols):
                                            val = float(idx_last[j]) if j < len(idx_last) else None
                                            if fname in ("rainfall_mm", "temp_celsius", "drought_indicator", "good_year_indicator") and val is not None:
                                                row[fname] = val
                                    rows.append(row)
                                df_new = _pd.DataFrame(rows)
                                if target.exists():
                                    df_old = _pd.read_csv(target)
                                    df_out = _pd.concat([df_old, df_new], ignore_index=True)
                                else:
                                    df_out = df_new
                                df_out.to_csv(target.as_posix(), index=False)
                                # Mise à jour blockchain (IoT/tabulaire uniquement)
                                from millet_pipeline import read_by_region_csvs
                                byreg_df = read_by_region_csvs(folder)
                                reports_dir = out_patches_p / "reports"
                                bc_df3 = create_blockchain_records(pd.DataFrame(), byreg_df, reports_dir, include_ndvi=False)
                                st.success(f"Prédictions ajoutées pour {z_sel}: années {fut_years}. Blockchain total={0 if bc_df3 is None else len(bc_df3)}")
                                # Append LaTeX section
                                try:
                                    tex_path = Path("article hybrid") / "article12.tex"
                                    if tex_path.exists():
                                        lines = ["\\section*{Prédictions futures}", f"Région: {z_sel}. Années: {', '.join(map(str, fut_years))}. Yield(t/ha)≈{y_last:.4f}."]
                                        txt = tex_path.read_text(encoding="utf-8")
                                        tex_path.write_text(txt + "\n" + "\n".join(lines), encoding="utf-8")
                                except Exception:
                                    pass
                    except Exception as e:
                        st.error(f"Prédictions futures échouées: {e}")


if __name__ == "__main__":
    main()
