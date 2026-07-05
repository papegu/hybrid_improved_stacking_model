# Tableau de bord NDVI × Blockchain × IA Hybride — Rendements du mil

Ce projet propose une application Streamlit permettant d’extraire des patches NDVI (GeoTIFF), d’assurer l’intégrité des données via un contrôle de type « blockchain » (hash + signature HMAC), d’entraîner/évaluer un modèle hybride IA (CNN + MLP → BiLSTM), d’expliquer les décisions (SHAP, LIME, saliency), et de piloter des expériences (pré-entraînement auto‑supervisé, étude d’ablation, et fine‑tuning d’hyperparamètres) depuis un tableau de bord unique.

---

## Sommaire
- Vue d’ensemble
- Prérequis & Installation
- Lancer l’application
- Attendus des données
- Workflows (pas à pas)
- Tests de performances depuis le dashboard
- Interprétabilité (SHAP, LIME, saliency)
- Journal d’intégrité (Blockchain‑like)
- Export des résultats pour l’article
- Forces et faiblesses
- Dépannage rapide

---

## Vue d’ensemble
- Fusion multimodale: CNN (images NDVI) + MLP (indices tabulaires) → BiLSTM (modélisation temporelle)
- Double tête: régression du rendement et reconstruction d’indices (auxiliaire pour aligner les modalités)
- Contrôle d’intégrité: hash SHA‑256 de vues canoniques NDVI/IoT + signatures HMAC par « propriétaire de zone »
- Expériences pilotées UI: SSL (contrastif/rotation), ablation (Hybrid/CNNOnly/TabOnly), hyperparam tuning
- Interprétabilité intégrée: SHAP (tabulaire), LIME (image), cartes de saillance

---

## Prérequis & Installation
1) Créer l’environnement Python (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

2) GPU optionnel: si CUDA est disponible, PyTorch l’utilisera automatiquement.

---

## Lancer l’application
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app_streamlit.py
```
Le dashboard s’ouvre sur http://localhost:8501

---

## Attendus des données
- NDVI (GeoTIFF): idéalement nommés avec `zone` et `date` (ex: `Dakar_20190715.tif`). Le motif par défaut peut être ajusté via « Regex (zone/date) » dans l’UI.
- Données tabulaires (optionnel): CSV(s) avec au minimum `zone`, `date` et éventuellement `yield` (rendement). Les autres colonnes numériques seront prises comme indices agro (features). Dossiers:
  - synthetic/: indices synthétiques
  - processed/: indices traités (résumés, dérivés)

---

## Workflows (pas à pas)
1) Préparation NDVI → patches PNG
- Choisir « Dossier NDVI » et « Dossier de sortie / patches »
- Régler la taille des patches, stride et cible de patches (avec augmentations)
- L’aperçu affiche un échantillon de patches

2) Contrôle Blockchain‑like (intégrité)
- Génère des enregistrements par zone: `data_hash` (SHA‑256) et `signature` (HMAC) pour NDVI et IoT/tabulaire
- Registre des propriétaires par zone (`owners_registry.json`), exports CSV/JSON/LaTeX

3) Chargement tabulaire (indices & rendements)
- Fusionne automatiquement synthetic/processed et associe le CSV de rendements si fourni

4) Construction du dataset séquentiel
- Regroupe par zone et tronçonne en fenêtres temporelles de longueur `T`

5) Entraînement supervisé (si labels `yield` présents)
- Modèle hybride IA (CNN+MLP→BiLSTM), pertes: MAE+MSE (rendement) + 0.1×MSE auxiliaire (indices)

6) Évaluation & Rapports
- Calcul MAE, RMSE, R²; figures (parité, résidus, Bland–Altman); prédictions par zone; métriques indices

7) Interprétabilité
- SHAP (tabulaire), LIME (image) pour le dernier pas et multi‑temps, saliency (images)

8) Expériences complémentaires
- SSL (rotation/contrastif) pour pré‑apprentissage sans labels
- Étude d’ablation (Hybrid vs CNNOnly vs TabOnly)
- Fine‑tuning (recherche aléatoire) sur `d_model`, `lstm_hidden`, `lr`

---

## Tests de performances depuis le dashboard
Dans l’UI (sections clés):
- « Préparation des données » → crée `patch_df`
- « Chargement des données tabulaires » → `tab_df`
- « Entraînement supervisé » → lance l’apprentissage Hybrid
- « Évaluation & Rapports » → affiche « Performances globales » et enregistre:
  - `reports/metrics_summary.txt` (avec IC bootstrap)
  - `reports/predictions_par_zone.csv`
  - Graphiques: `yield_parity.png`, `yield_residual_hist.png`, `yield_residual_qq.png`, `yield_bland_altman.png`
- « Ablation & Tuning »:
  - Bouton « Exécuter l’ablation » → `ablation_metrics.csv` + `ablation_metrics.png`
  - Bouton « Exécuter le tuning » → `tuning_results.csv` + `tuning_scatter.png`
- Les métriques R², RMSE, MAE du modèle hybride s’affichent dans « Performances globales » et sont exportées dans `metrics_summary.txt`. Vous pouvez aussi télécharger les CSV depuis les boutons disponibles.

---

## Interprétabilité (SHAP, LIME, saliency)
- SHAP (tabulaire): importance moyenne des variables sur la prédiction de rendement au dernier pas
  - Fichier: `reports/shap_tabular_importance.png`
- LIME (image): superpixels pro‑« haut rendement » pour l’image finale et multi‑temps
  - Fichiers: `reports/lime_image_tfinal.png`, `reports/lime_image_t*.png`
- Saliency (images): cartes de gradients par pas temporel
  - Fichiers: `reports/saliency_t*.png`

Les figures sont affichées automatiquement dans la section « Figures avancées & interprétabilité » si présentes.

---

## Journal d’intégrité (Blockchain‑like)
- Hachage SHA‑256 de vues canoniques:
  - NDVI: liste triée des fichiers (nom, taille, mtime)
  - IoT/Tabulaire: CSV canoniques triés par `zone,date`
- Signature HMAC par zone (secret stocké dans `owners_registry.json`)
- Exports:
  - `reports/blockchain_records.csv` / `.json`
  - `reports/blockchain_summary.csv` et `blockchain_summary_table.tex`

But: détecter toute altération (post‑audit) et fournir une traçabilité des sources NDVI/IoT par zone.

---

## Export des résultats pour l’article
- `reports/metrics_summary.txt`: résumé MAE/RMSE/R² (IC bootstrap)
- `reports/predictions_par_zone.csv`: trames par date/zone
- `reports/ablation_metrics.csv`, `reports/tuning_results.csv`: tableaux d’expériences
- `reports/figures_captions.md`, `reports/ablation_tuning.md`: légendes/sections prêtes à intégrer
- `reports/blockchain_summary_table.tex`: tableau LaTeX prêt à l’`\input{}` dans le manuscrit

---

## Forces et faiblesses
**Forces**
- Fusion multimodale robuste (images NDVI + indices) et modélisation temporelle
- Alignement des modalités via la tête auxiliaire (meilleure cohérence image↔indices)
- Intégrité des données vérifiable (hash/ HMAC par zone)
- Outils d’explicabilité complets (SHAP, LIME, saliency)
- Tableau de bord pilotant SSL, ablation et tuning pour explorer rapidement les performances

**Faiblesses**
- Dépend des labels `yield` pour l’évaluation supervisée (sinon utiliser SSL pour pré‑training seulement)
- Sensible au motif de nommage et à la disponibilité régulière des dates par zone
- Calcul coûteux (CNN + LSTM) et SHAP Kernel potentiellement lent
- Recherche d’hyperparamètres simple (aléatoire) — pas d’Optuna/Bayes intégré

---

## Dépannage rapide
- « Aucun patch »: vérifier le dossier NDVI et la regex (zone/date)
- « Pas de labels »: fournissez un CSV avec `zone,date,yield` ou activez SSL (pré‑training) avant le supervisé
- SHAP/LIME ne s’affichent pas: exécuter l’évaluation supervisée au moins une fois pour générer les figures
- Erreurs d’import: assurez‑vous d’avoir installé `requirements.txt` dans le même venv

---

## Commandes utiles
```powershell
# Activer l’environnement
.\.venv\Scripts\Activate.ps1

# Installer les dépendances
pip install -r requirements.txt

# Lancer le dashboard
streamlit run app_streamlit.py
```

---

## Structure (extrait)
- app_streamlit.py — Tableau de bord (tous les workflows)
- millet_pipeline.py — Pipeline: tuilage NDVI, blockchain, dataset, modèle, interprétabilité, expériences
- train_cnn_lstm_transformer.py — Modules SSL (CNN+LSTM+Transformer), pertes contrastives, datasets SSL
- processed/, synthetic/ — Indices tabulaires
- outputs/reports/ — Rapports, métriques, figures, tables

Pour toute question ou amélioration (ex: ajout d’Optuna, gestion multi‑GPU), ouvrez une issue ou demandez dans le chat. Bonne exploration !
#   h y b r i d _ i m p r o v e d _ s t a c k i n g _ m o d e l  
 #   h y b r i d _ i m p r o v e d _ s t a c k i n g _ m o d e l  
 