# Inventaire — étape 0

## Périmètre et état Git

- Dépôt cible: `C:\Users\HP\Desktop\Mes Codes Recherche\article12publie`.
- Branche de travail créée: `revision-precision-agriculture`.
- HEAD de départ: `bf155c873983e3e8d650ce31e9f96ed73110ca0f`. Tags présents: `HISM`, `HISM1`; branches distantes visibles: `origin/main`, `origin/copilot/add-reviewer-response-experiment-package`, `origin/copilot/get-content-review-outputs`.
- `git log --all --stat` a été parcouru. Le HEAD de départ ne suit pas les répertoires actuellement présents `outputs_revision/`, `scripts_revision/` et `premiererevision/`; des commits de session antérieurs (`ff57ab7`, `42cc6c7`) apparaissent dans le journal étendu et contiennent certaines versions de ces artefacts. Leur correspondance exacte avec les fichiers actuels reste à vérifier. `simulation_corrected_sklearn.py` est modifié, et des fichiers LaTeX de compilation sont aussi modifiés/non suivis. Aucun fichier préexistant n'a été supprimé ou réinitialisé.
- La branche d'étape 0 est basée sur le HEAD ci-dessus; les audits/résultats actuellement présents ne sont pas suivis dans cette branche. Des commits de session antérieurs existent, mais aucun rapprochement checksum/valeurs n'a encore établi qu'ils contiennent exactement les mêmes sorties. Aucun chiffre n'est donc attribué ici à un commit reproductible vérifié. Aucun push n'a été fait.
- Le dépôt fourni par l'environnement courant (`dataset_innondation`) est un autre projet; il n'a pas été utilisé pour réviser ce manuscrit.

## Documents sources

| Fichier | Taille / date locale | Rôle et lien aux commentaires |
|---|---|---|
| `C:\Users\HP\Desktop\revisionPrecisionAgriculture\Reviewer Report 1.11.2026.pdf` | 144,815 octets; 2026-11-18 | Source des commentaires M1–M12 et m1–m12; recommandation Major Revision. Extrait PDF localement en lecture seule. |
| `C:\Users\HP\Desktop\revisionPrecisionAgriculture\Gueye_Millet_Yield_pour_le_journalPrecisionAgriculture.docx` | 3,377,484 octets; 2026-11-18 | Version soumise à comparer; contient les anciennes affirmations/chiffres et figures. |
| `premiererevision/Gueye_Millet_Yield_revision_marron.docx` | 2,883,035 octets; 2026-11-29 | Version marron à réviser; source avec 20 tables et 14 éléments Word de dessin. |
| `premiererevision/Instructions_Copilot_revision_mil.docx` | 48,401 octets; 2026-11-29 | Instructions du manuscrit. |
| `C:\Users\HP\Desktop\revisionPrecisionAgriculture\premiererevision\paper_revised.docx` | 76,590 octets; 2026-12-03 | Version Copilot sans dessins; texte et cellules de tables identiques à la copie « completed » lors de l'extraction. |
| `premiererevision/Gueye_Millet_Yield_revision_marron_completed.docx` | 2,967,878 octets; 2026-12-03 | Copie révisée présente dans le dépôt; 20 tables et zéro élément `w:drawing`. Les originaux ci-dessus n'ont pas été édités pendant l'étape 0. |

## Données, scripts et résultats pertinents dans `article12publie`

Le rôle/commentaire indiqué ci-dessous est une classification de l'inventaire, pas une validation de provenance ou de méthode.

| Chemin relatif | Taille / date locale | Rôle; commentaires |
|---|---|---|
| `processed/complete_dataset.csv` | 112,778 octets; 2026-01-05 | Panel traité utilisé par les audits. Les fichiers d'audit non suivis en dénombrent 294 lignes, 44 colonnes, 14 régions et années 2000–2020 (M1, M2, M5). |
| `synthetic/senegal_mil_yields_2000_2020.csv` | 23,138 octets; 2026-01-03 | Fichier de rendement nommé synthétique (M1, M5); son lien avec l'indication ultérieure « DAPSA » n'est pas documenté. |
| `synthetic/by_region/*.csv` (14 fichiers régionaux) | 1,671–1,939 octets chacun; 2026-01-03 | Fichiers d'entrée historiques; `outputs_revision/reproduction_report.md` rapporte que la colonne de rendement y recopie la cible de 294/294 lignes. Aucune de ces valeurs de copie n'est encore dans un commit. |
| `millet_pipeline_miel.py` | 124,772 octets; 2026-04-09 | Pipeline historique du modèle (M2–M8, M12). |
| `millet_pipeline_miel_corrected.py` | 120,775 octets; 2026-07-05 | Variante historique dite corrigée; à comparer aux scripts de la révision actuelle (M2–M8). |
| `millet_pipeline_optimized_final.py` | 128,389 octets; 2026-04-10 | Pipeline historique/optimisé; pas une preuve des résultats du rerun corrigé. |
| `generate_india_data_and_optimize.py` | 18,173 octets; 2026-04-10 | Génération/optimisation India antérieure; M4. |
| `simulation_corrected_sklearn.py` | 41,639 octets; 2026-12-02; modifié dans le worktree | Builder corrigé annoncé; exclut l'alias régional et masque la cible au pas de prévision (M2, M3, M6). Changement non commité. |
| `scripts_revision/01_dataset_audit.py` | 10,323 octets; 2026-12-02 | Audit des lignes, variables et séquences (M1, M5, M7); non suivi par Git. |
| `scripts_revision/02_leakage_audit.py` | 16,083 octets; 2026-12-02 | Audit des fuites et permutation (M2, M5); non suivi par Git. |
| `scripts_revision/test_sequence_leakage.py` | 2,078 octets; 2026-12-02 | Test ciblé du générateur de séquences (M2); non suivi par Git. |
| `scripts_revision/08_india_synthetic_replicates.py` | 7,752 octets; 2026-12-02 | Reruns de l'expérience synthétique (M4, M8); non suivi par Git. |
| `scripts_revision/complete_revision_docx.py` | 67,297 octets; 2026-12-03 | Générateur de copie DOCX révisée; a produit le fichier `..._completed.docx`. Non suivi par Git. |
| `outputs_revision/reproduction_report.md` | 5,315 octets; 2026-12-02 | Résumé des reruns, limites et provenance (M1–M10); non suivi par Git. |
| `outputs_revision/dataset_audit.json` | 3,018 octets; 2026-12-03 | Comptes du panel et des séquences (M1, M3, M5, M7); non suivi par Git. |
| `outputs_revision/data_dictionary.csv` | 7,311 octets; 2026-12-03 | Dictionnaire/audit de variables (M2, M5, m5); non suivi par Git. |
| `outputs_revision/feature_audit.csv` | 6,201 octets; 2026-12-03 | Audit des prédicteurs (M2, M9); non suivi par Git. |
| `outputs_revision/leakage_tests.json` | 3,385 octets; 2026-12-03 | Tests/démonstrations de fuite et permutation (M2); non suivi par Git. |
| `outputs_revision/reproduction_comparison.csv` | 517 octets; 2026-12-02 | Comparaison de résultats (M6); non suivi par Git. |
| `outputs_revision/isolated_sklearn_causal_rerun/outputs/sklearn_corrected/aggregated_results.csv` | 1,075 octets; 2026-12-02 | Scores corrigés, dont les R² négatifs, rapportés au tableau du rapport (M2, M3, M6); non suivi par Git. |
| `outputs_revision/india_replicates/india_replicates.csv` | 2,161 octets; 2026-12-02 | Répétitions de l'expérience synthétique (M4, M8); non suivi par Git. |
| `outputs_revision/india_replicates/india_replicate_summary.json` | 548 octets; 2026-12-02 | Résumé/intervalle de l'expérience synthétique (M4, M8); non suivi par Git. |
| `dataset_paper_12/reviewer_experiments/` | 31 fichiers (29 `.py`, 2 `.md`) | Scripts historiques d'expériences reviewer (M2–M9, m3–m8); certaines sorties datent d'août 2026 et ne doivent pas être assimilées aux reruns corrigés de décembre. |
| `dataset_paper_12/review_outputs/` | 56 fichiers (26 `.csv`, 12 `.json`, 16 `.png`, 2 `.md`) | Résultats reviewer historiques, incluant sous-dossiers R2 à R8 (M2–M9). À relier à la version des données/pipeline avant réutilisation. |
| `dataset_paper_12/revision_outputs/` | 14 fichiers (9 `.csv`, 4 `.md`, 1 `.png`) | Bundle/réponses précédents, dont `response_to_reviewers.md`; ce n'est pas le `response_letter.docx` demandé (M1–M12). |
| `dataset_paper_12/data/india_crop_yield_synthetic.csv` | 57,657 octets (manifest Git) | Jeu India explicitement synthétique; M4. Le fichier `india_crop_yield.csv` porte la même taille; statut empirique à ne pas présumer. |
| `dataset_paper_12/figs/shap_feature_importance_mlp.png` | suivi dans Git | Ancienne figure SHAP; ne prouve pas qu'elle a été recalculée sur les variables sans fuite (M9). |
| `dataset_paper_12/DeepTemporalEnsemble_Gueye_revised_FULL_PAPER_WITH_EDA.tex` | suivi dans Git | Manuscrit LaTeX d'une autre branche/version; contient toujours l'affirmation 4,116/49 et n'est pas l'un des trois DOCX à comparer (M1, M6). |

`outputs_revision/` contient 141 fichiers au total (59 CSV, 9 JSON, 69 PNG, 2 journaux, 1 Markdown et 1 script). Plusieurs figures antérieures existent dans les dossiers d'outputs, mais leur présence ne prouve pas qu'elles proviennent des résultats corrigés. Les autres sorties et figures ne sont pas listées individuellement ici, car leur rattachement à la copie DOCX actuelle n'est pas établi.

## Recherche hors du dépôt

Recherche effectuée dans les dossiers du profil actif `C:\Users\HP\Documents`, `C:\Users\HP\Desktop` et `C:\Users\HP\Downloads` sur les extensions demandées (`.csv`, `.ipynb`, `.py`, `.js`, `.tif`, `.nc`) et termes millet/mil/DAPSA/yield/ERA5/MODIS/NDVI/EVI/SAVI/NDWI/SoilGrids/CHIRPS/TimesNet/FEDformer/TimeMixer/stacking/synthetic/India. Aucun résultat correspondant n'a été relevé sous Downloads. Je n'ai pas parcouru les profils Windows d'autres utilisateurs, l'environnement pouvant être partagé.

Candidats pertinents hors du dépôt, non encore rapprochés octet par octet des données utilisées:

| Candidat local | Taille/date relevées | Rôle possible / réserve |
|---|---|---|
| `C:\Users\HP\Documents\cherif\Mes articles de recherches passes\article12publie\millet_pipeline.py` | 121,401 octets; 2026-01-24 | Copie d'un ancien pipeline; à comparer au dépôt actif. |
| `C:\Users\HP\Documents\cherif\Mes articles de recherches passes\article12publie\millet_pipelin_only_tab.py` | 88,116 octets; 2026-02-13 | Variante de pipeline/tabulation. |
| `C:\Users\HP\Documents\cherif\Mes articles de recherches passes\article12publie\millet_pipelin_only_tab_va.py` | 90,291 octets; 2026-02-25 | Variante de pipeline/tabulation. |
| `C:\Users\HP\Documents\cherif\Mes articles de recherches passes\article12publie\synthetic\senegal_mil_yields_2000_2020.csv` | 23,138 octets; 2026-01-03 | Copie candidate du panel portant le nom « synthetic ». |
| `C:\Users\HP\Documents\cherif\Mes articles de recherches passes\article12publie\ndvi_norm.tif` et `ndvi_masq.tif` | environ 1.36 MB chacun; 2026-01-22 | Rasters NDVI présents hors du dépôt; produit, période, masque et lien à l'étude NON TROUVÉ. |
| `C:\Users\HP\Desktop\revisionPrecisionAgriculture\hybrid_improved_stacking_model-main\` | dossier déjà présent localement | Dépôt local candidat stacking; contenu/remote/historique non audités dans cette étape. |

Les extensions demandées ont aussi retourné plusieurs copies de tables `yield_parity` et fichiers issus d'autres articles/projets; ils ne sont pas présumés être des données du manuscrit du mil.

## GitHub et téléchargements

`gh repo list papegu` a échoué car `gh auth login` n'est pas configuré. Une lecture publique non authentifiée de la liste des dépôts a identifié les candidats suivants:

| Dépôt public | Taille GitHub déclarée | Pertinence potentielle |
|---|---:|---|
| `papegu/CNN-RNN-Yield-Prediction` | 9,034 KB | Prédiction de rendement; code antérieur à examiner. |
| `papegu/hybrid_improved_stacking_model` | 40,052 KB | Stacking; téléchargement important. |
| `papegu/predict-cereal-yield` | 3,169 KB | Rendement de céréales et code associé. |
| `papegu/SPI` | 1,375 KB | Indices de précipitation; pertinence CHIRPS à confirmer. |

Aucun dépôt n'a été cloné. Le clone stacking est estimé à environ 40 MB et les autres cumulés à plus de 13 MB; confirmation requise avant ces téléchargements, conformément à la consigne. Aucun push GitHub n'a été effectué.

## Lacunes factuelles à résoudre avant la suite

1. **M1 — 4,116.** Le nombre apparaît dans le README/CHECKLIST et les manuscrits anciens, comme observation après fenêtrage T=4. L'audit du panel indique 294 lignes/44 colonnes et 70 fenêtres T=4; l'origine du 4,116, son sens exact et le statut augmentation/interpolation/erreur restent **NON TROUVÉ**.
2. **M5 — source DAPSA.** L'auteur attribue le rendement à la DAPSA, mais le fichier/tableau, l'année/version, la licence et la procédure de compilation 2000–2020 restent **NON TROUVÉS**. L'étiquette `synthetic/` et les CSV régionaux qui recopient la cible exigent une clarification de provenance. ERA5-Land, MODIS, SoilGrids, résolution, masque cultural, agrégation, saison, QC et données manquantes: **NON TROUVÉS**.
3. **Figures.** Le manuscrit marron a des dessins incorporés; le DOCX révisé n'en a aucun. Aucune figure régénérée à partir du rerun corrigé n'a été confirmée; la consigne de préserver/régénérer les figures n'est pas accomplie.
4. **Résultats et commit.** Les sorties corrigées de décembre existent localement mais sont non suivies. Elles doivent être versionnées avec leurs scripts et leur environnement avant que les chiffres du manuscrit puissent être rattachés à un commit reproductible.
5. **Éléments absents/non résolus.** `revision/Reviewer_Report_1_11_2026.pdf`, `revision/M1_dataset_size.md` et `revision/response_letter.docx` ne sont pas présents; le PDF reviewer existe à l'emplacement Desktop indiqué ci-dessus. Il existe une réponse reviewer Markdown antérieure, pas le DOCX demandé.
6. **Cible éditoriale.** Les instructions initiales nomment *Precision Agriculture*, tandis que les messages antérieurs mentionnent *Scientific Reports*. Le rapport examiné correspond au titre fourni, mais le journal/la décision éditoriale finale demeure à confirmer avant finalisation.
