# Comparaison initiale des versions

## Fichiers comparés

| Version | Chemin | Taille | Tables Word | Éléments `w:drawing` | Texte extrait |
|---|---|---:|---:|---:|---:|
| Manuscrit soumis | `C:\Users\HP\Desktop\revisionPrecisionAgriculture\Gueye_Millet_Yield_pour_le_journalPrecisionAgriculture.docx` | 3,377,484 octets | 18 | 14 | 87,347 caractères |
| Version marron avec figures | `premiererevision/Gueye_Millet_Yield_revision_marron.docx` | 2,883,035 octets | 20 | 14 | 118,963 caractères |
| Version Copilot | `C:\Users\HP\Desktop\revisionPrecisionAgriculture\premiererevision\paper_revised.docx` | 76,590 octets | 20 | 0 | 82,727 caractères |
| Copie révisée déjà présente dans le dépôt | `premiererevision/Gueye_Millet_Yield_revision_marron_completed.docx` | 2,967,878 octets | 20 | 0 | 82,727 caractères |

Les « éléments dessin » sont le décompte XML Word (`w:drawing`), pas une identification sémantique de chaque image. Les comptes ont été obtenus en lisant les DOCX en lecture seule. La version marron conserve les éléments dessin; les deux versions révisées examinées n'en ont aucun. Aucun nouvel export de figure provenant des résultats corrigés n'a été trouvé dans le DOCX révisé. C'est un écart aux consignes qui demandent de conserver/régénérer les figures, et non une suppression que l'on peut considérer terminée.

## Différences observées

1. **Structure.** La soumission comporte 18 tables; la version marron et les deux copies révisées en comportent 20. Le texte extrait de la version marron est plus long (118,963 caractères) et comporte des mentions de figures/captions qui n'apparaissent plus dans la copie révisée. Les DOCX révisés comportent deux mentions résiduelles de « Figure », mais zéro élément graphique incorporé.
2. **Titre et cadrage.** La soumission et la version marron portent le titre « An Applied Deep Temporal Ensemble System for Millet Yield Forecasting… », avec une présentation « Senegal–India Cross-Country Validation ». La copie révisée est intitulée « Leakage-Audited Millet-Yield Prediction Using DAPSA-Sourced Yield Data » et décrit l'expérience indienne comme synthétique, non comme validation empirique externe.
3. **Taille d'échantillon.** Les trois versions antérieures contiennent le chiffre 4,116; les deux copies révisées examinées ne le contiennent plus. Le dépôt contient néanmoins encore la déclaration « 4,116 zone-year observations after non-overlapping windowing (T=4, stride=T) » dans `dataset_paper_12/README.md` et `dataset_paper_12/CHECKLIST.md`. L'audit local de `processed/complete_dataset.csv` rapporte 294 lignes et 70 fenêtres T=4; l'origine du 4,116 n'est donc pas résolue par cette comparaison.
4. **Résultats.** La soumission et la version marron conservent notamment les scores antérieurs XGBoost R²=0.821, ensemble complet R²=0.351, une plage d'ablation R²=0.545–0.687, et le rapprochement Ridge R²=0.518 / MLP R²=0.504. Les résultats repris dans le rapport de reproduction pour le rerun corrigé sont différents et négatifs (par ex. XGBoost réglé R²=−0.661; PCA-LogReg R²=−0.587). Les fichiers actuels sont non suivis dans la branche d'inventaire; des commits de session antérieurs existent dans le journal étendu, mais leur identité avec ces sorties n'a pas été vérifiée.
5. **Provenance.** La version révisée attribue les étiquettes de rendement à la DAPSA, selon l'indication de l'auteur, et limite les affirmations. Le fichier exact du tableau DAPSA et les métadonnées des covariables climatiques/télédétection ne sont pas dans le dépôt. La présence d'un dossier `synthetic/` et de CSV régionaux générés qui recopient la cible doit être reconciliée avec la provenance DAPSA avant toute interprétation comme observations authentifiées.
6. **Version Copilot / copie marron révisée.** Leur texte extrait (paragraphes et cellules de tables) est identique. La comparaison ne démontre pas que les deux archives DOCX sont binaires identiques; `paper_revised.docx` était verrouillé lors de la tentative de calcul de hash.
7. **Figures et tableaux.** Les figures de la version marron ne sont pas présentes dans la copie révisée et aucune figure recalculée n'est incorporée. Les tables présentes ne sont pas nécessairement les mêmes valeurs/tableaux que ceux des versions antérieures: le texte et les valeurs ont été réécrits, et doivent être validés depuis les sorties source.

## Pièces source et limite de comparaison

- Le rapport `Reviewer Report 1.11.2026.pdf` conclut à **Major Revision** et comprend 12 commentaires majeurs et 12 mineurs.
- Le rapport et le manuscrit soumis se trouvent dans `C:\Users\HP\Desktop\revisionPrecisionAgriculture\`, hors du dépôt. Le rapport n'est pas à `revision/Reviewer_Report_1_11_2026.pdf`.
- La copie `paper_revised.docx` n'est pas dans `article12publie`; elle se trouve dans `C:\Users\HP\Desktop\revisionPrecisionAgriculture\premiererevision\`.
- Les nombres de résultats cités ci-dessus sont un relevé de contenu, pas une validation. Leur preuve reproductible exige de rapprocher les sorties actuelles des commits de session et de vérifier leurs scripts, données et configurations.
