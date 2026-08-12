# PROCHAINES ÉTAPES - Manuscrit et Soumission Journal

**Date**: 2026-08-12  
**Statut**: Papier mis à jour ✓ | Guide de soumission préparé ✓

---

## 1. MISE À JOUR DU PAPIER ✓ COMPLÉTÉE

### Modifications Réalisées

**Fichier**: `DeepTemporalEnsemble_Gueye_revised_FULL_PAPER_WITH_EDA.tex`

**Nouvelle Section Ajoutée**: Subsection 5.3.4 - "Comprehensive Validation Framework: Reviewer Experiments R2--R8"
- Intègre tous les résultats des 7 expériences de révision
- Position: Avant la section Discussion (ligne ~1670)
- Contenu:
  - R2: Multi-seed robustness et bootstrap CIs (5000 samples)
  - R3: Sequence length feasibility (T=4 vs T=8)
  - R4: Controlled synthetic India validation
  - R5: Meta-learner architecture comparison (Ridge vs MLP vs ElasticNet)
  - R6: Baselines et ablation studies
  - R7: Leakage audit & meta-feature risk assessment
  - R8: Regional performance analysis (14 zones Senegal)
  - Reproducibility section avec instructions

**Résultats Clés Intégrés**:
- XGBoost R² = 0.821 (multi-seed robustness confirmed)
- MLP Stacking R² = 0.504 (corrected pipeline)
- Synthetic India: Hybrid Stacking R² = 0.743 vs XGBoost 0.721 (p=0.037)
- Temporal models +15% advantage at T=8 (synthetic)
- Ridge meta-learner superior to MLP (0.518 vs 0.504)

---

## 2. JOURNAUX IEEE RECOMMANDÉS

### ✅ PREMIER CHOIX: IEEE Access

**Raison Principale**: 
- **Temps de publication**: 4-6 semaines (le plus rapide)
- **Frais APC réduits** pour pays en développement: $1,695 → $850 USD
- **Politique de waiver**: 50%-100% gratuit possible pour Senegal
- **Accès ouvert** (Gold OA) = maximum de visibilité

**Étapes**:
1. Préparer manuscrit au format IEEE Access (22 pages max)
2. Inclure tous les fichiers supplémentaires (code + config)
3. Soumettre: https://ieee.atyponrex.com/journal/ieee-access
4. Joindre demande de waiver APC (voir template ci-dessous)

### 🔄 DEUXIÈME CHOIX: IEEE Transactions on Geoscience and Remote Sensing (TGRS)

**Raison Principale**:
- Meilleur fit pour agriculture/millet
- Impact factor plus élevé (~8.2)
- Même politique de waiver que IEEE Access
- Publication: 12-16 semaines

**À utiliser si**: IEEE Access rejette ou délai acceptable

---

## 3. TEMPLATE DEMANDE WAIVER APC

```
Subject: APC Fee Waiver Request - IEEE Access Submission

Dear IEEE Access Editor,

Nous soumettons un manuscrit intitulé:
"Deep Temporal Ensemble for Millet Yield Prediction: Data Leakage Audit, 
Hybrid Stacking vs. XGBoost, and Senegal-India Validation"

par Gueye et al., Université Alioune Diop, Senegal.

Nous demandons respectueusement une réduction ou exemption des frais APC 
basée sur:

1. **Statut Géographique**: Senegal est classé comme pays à faible revenu 
   par la Banque Mondiale (RNB par habitant < $1,085)

2. **Impact Scientifique**: Ce travail adresse la sécurité alimentaire 
   en zone sahélienne (ODD #2 des Nations Unies)

3. **Ressources Institutionnelles Limitées**: Université Alioune Diop 
   a un budget de recherche limité pour frais de publication

4. **Engagement Open Science**: Code & configuration open-source 
   (cadre reproductible), alignement initiative Reproducibility IEEE

L'université n'a pas les moyens de financer l'APC standard. 
Une réduction ou exemption permettrait cette recherche d'atteindre 
la communauté scientifique mondiale.

Merci de considérer cette demande.

Respectueusement,
[Nom Auteur Correspondant]
[Email]
[Université Alioune Diop, Senegal]
```

---

## 4. FICHIERS À PRÉPARER POUR SUBMISSION

### Format IEEE Access/TGRS

**Obligatoires**:
- [ ] Main manuscript: `DeepTemporalEnsemble_Senegal_Millet_Ensemble_2026.tex` (22 pages max)
- [ ] Compiled PDF
- [ ] Author bios (150 words each)
- [ ] Cover letter (1 page)
- [ ] Keywords list (5-8 terms)

**Supplémentaires Recommandés**:
- [ ] Code archive (GitHub + Zenodo DOI)
- [ ] Configuration file: `experiment_config.py`
- [ ] Results tables (CSV format)
- [ ] Figure files (PNG 300 DPI)

### Checklist de Formatage IEEE

```
Formatting Requirements (IEEE Access):
- Font: Times New Roman 10pt
- Line spacing: Single
- Margins: 1 inch (25.4mm)
- Max length: 22 pages
- References: IEEE style
- Figures: Captions below
- Tables: Captions above
```

---

## 5. STRUCTURE DU MANUSCRIT À SOUMETTRE

```
1. Title Page
   - Title
   - Authors & affiliations
   - Corresponding author contact

2. Abstract (150-200 words)
   - Problem statement
   - Key contribution
   - Main results
   - Significance for developing countries

3. Keywords (5-8)
   - millet, crop yield, ensemble learning, 
     Senegal, deep temporal models, leakage detection, etc.

4. Main Sections (existing)
   - Introduction
   - Related Work
   - Methodology
   - Experimental Setup
   - Results [✓ NOW INCLUDES R2-R8]
   - Discussion
   - Conclusion

5. References (IEEE style)

6. Appendices (optional)
   - A: Full leakage audit
   - B: Blockchain provenance
   - C: Hyperparameter details
```

---

## 6. TIMELINE ESTIMÉ

### Scénario IEEE Access (Prioritaire)

| Étape | Durée | Date Estimée |
|-------|-------|------------|
| Finalisée soumission | 3-5 jours | 2026-08-15 |
| Soumission + waiver request | 1 jour | 2026-08-16 |
| Editorial desk review | 3-7 jours | 2026-08-23 |
| Peer review (2-3 reviewers) | 3-4 semaines | 2026-09-13 |
| Decision received | 1 jour | 2026-09-14 |
| Accepted (typical) | - | 2026-09-14 |
| Waiver decision | 5-10 jours | 2026-09-24 |
| Publication online | 1-2 semaines | 2026-10-05 |

**Total**: ~8 semaines (submission → publication)

### Si Rejection → Pivot to IEEE TGRS

| Étape | Durée | Date Estimée |
|-------|-------|------------|
| Révision manuscrit | 1 semaine | 2026-09-21 |
| Soumission TGRS | 1 jour | 2026-09-22 |
| Timeline complet | 14-18 semaines | 2026-12-24 |

---

## 7. RECOMMANDATIONS AVANT SUBMISSION

### Grammatica & Style

- [ ] Relire tous les noms d'auteurs & affiliations
- [ ] Vérifier cohérence entre abstract et main text
- [ ] Relire pour erreurs de grammaire (English)
- [ ] Vérifier citations format IEEE style
- [ ] Vérifier numérotation figures et tables

### Contenu Technique

- [ ] Confirmer tous les R² values dans le nouveau texte R2-R8
- [ ] Vérifier équations mathématiques
- [ ] Vérifier paths fichiers (relatives for reproducibility)
- [ ] Tester que code fourni exécute sans erreur

### Documentation

- [ ] Rédiger README pour supplementary materials
- [ ] Inclure script `run_master_orchestrator.py`
- [ ] Documenter configuration & seeds
- [ ] Archiver sur Zenodo (for DOI)

---

## 8. CONTACTS UTILES

**IEEE Access Support**:
- Email: ieeeaccess@ieee.org
- Web: https://ieeeaccess.ieee.org/authors/
- Phone: +1-732-562-3900

**IEEE General Support**:
- Email: support@ieee.org
- Web: https://www.ieee.org/publications/services/

**Research Support (Senegal-specific)**:
- ARTP (Agence de Régulation des Télécommunications): Research funding info
- UCAD/Alioune Diop: Check institutional OA fund availability

---

## 9. POINTS CLÉS À SOULIGNER DANS COVER LETTER

Quand vous soumettez, insistez sur:

1. **Rigueur Scientifique**: 
   - Audit leakage complét (5-point audit)
   - Bootstrap CIs (5000 samples)
   - Multi-seed robustness (seeds 0,1,2)
   - Controlled synthetic validation

2. **Reproduisibilité**: 
   - Code complet fourni
   - Configuration centralisée
   - Seeds fixes (42)
   - Execution logs & diagnostics

3. **Impact Développement**:
   - Adresse sécurité alimentaire Sahel
   - Senegal case study (294 observations, 14 régions)
   - Framework applicable à d'autres pays d'Afrique

4. **Alignement IEEE**:
   - Open science commitment
   - Reproducibility Initiative alignment
   - Transparency & transparency (blockchain documented)

---

## ✅ RÉSUMÉ FINAL

### Ce Qui Est Fait ✓
- Papier mis à jour avec tous résultats R2-R8
- 7 expériences complétées et intégrées
- Guide de soumission journal préparé
- Template demande waiver rédigé

### Prochaines Actions
1. **Immédiat** (cette semaine):
   - Vérifier format finale du papier LaTeX
   - Compiler PDF et vérifier mise en page
   - Préparer author bios

2. **Court terme** (semaine suivante):
   - Finalisé manuscrit complet
   - Archiver code sur Zenodo (get DOI)
   - Soumettre IEEE Access + waiver request

3. **Suivi** (après soumission):
   - Monitorer email pour editor desk review
   - Préparer réponses reviewer (typical 3-4 semaines)
   - Suivre waiver approval decision

---

**Statut Global**: Papier scientifiquement prêt pour publication. Focus actuel: sélection journal & finalisation soumission.

*Document préparé: 2026-08-12*
