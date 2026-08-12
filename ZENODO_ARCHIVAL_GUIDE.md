# ZENODO ARCHIVAL GUIDE
## How to Archive Code & Manuscript on Zenodo

**Purpose**: Get permanent DOI for supplementary materials  
**Platform**: Zenodo (zenodo.org)  
**Timeline**: 5-10 minutes  
**Cost**: FREE ✓

---

## 📦 STEP 1: PREPARE ARCHIVE CONTENTS

Create a directory structure with all materials:

```
hyrid_stacking_model_v1/
├── README.md (ZENODO_README.md)
├── manuscript/
│   └── DeepTemporalEnsemble_Gueye_revised_FULL_PAPER_WITH_EDA.pdf
├── code/
│   ├── experiment_config.py
│   ├── statistical_utils.py
│   ├── run_master_orchestrator.py
│   ├── r2_statistical_rigor.py
│   ├── r3_sequence_length.py
│   ├── r4_synthetic_validation.py
│   ├── r5_meta_learner_comparison.py
│   ├── r6_baselines_ablations.py
│   ├── r7_leakage_audit.py
│   └── r8_regional_performance.py
├── results/
│   ├── seed_0/
│   ├── seed_1/
│   ├── seed_2/
│   └── [CSV, JSON, PNG files]
├── requirements.txt
├── LICENSE (MIT)
└── CITATION.cff (optional)
```

### Generate files locally:

```bash
# Create directory
mkdir hyrid_stacking_model_v1
cd hyrid_stacking_model_v1

# Copy all files
cp ../ZENODO_README.md ./README.md
cp ../dataset_paper_12/DeepTemporalEnsemble_Gueye_revised_FULL_PAPER_WITH_EDA.pdf ./manuscript/

# Copy code
cp -r ../dataset_paper_12/reviewer_experiments/*.py ./code/

# Copy results
cp -r ../dataset_paper_12/review_outputs/* ./results/

# Create requirements.txt
cat > requirements.txt << 'EOF'
numpy==1.24.3
pandas==2.0.3
scipy==1.11.1
scikit-learn==1.3.0
xgboost==2.0.0
matplotlib==3.7.2
seaborn==0.12.2
EOF

# Create LICENSE
cat > LICENSE << 'EOF'
MIT License

Copyright (c) 2026 Pape ElHadji Abdoulaye Gueye et al.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
EOF

# Create citation metadata (optional)
cat > CITATION.cff << 'EOF'
cff-version: 1.2.0
title: Deep Temporal Ensemble for Millet Yield Prediction - Reproducible Research Framework
authors:
  - family-names: Gueye
    given-names: "Pape ElHadji Abdoulaye"
    affiliation: "Alioune Diop University, Bambey, Senegal"
  - family-names: Deme
    given-names: "Cherif B."
    affiliation: "Alioune Diop University, Bambey, Senegal"
  - family-names: Sylla
    given-names: "Seydou Nourou"
    affiliation: "Alioune Diop University, Bambey, Senegal"
  - family-names: Basse
    given-names: Adrien
    affiliation: "Alioune Diop University, Bambey, Senegal"
version: 1.0.0
date-released: 2026-08-12
repository-code: "https://github.com/papegu/hybrid_improved_stacking_model"
keywords:
  - "millet yield prediction"
  - "data leakage audit"
  - "ensemble learning"
  - "XGBoost"
  - "temporal deep learning"
  - "reproducible research"
  - "Senegal"
license: MIT
EOF

# Create zip archive
zip -r hyrid_stacking_model_v1.zip hyrid_stacking_model_v1/
```

---

## 🌐 STEP 2: CREATE ZENODO ACCOUNT

1. Go to: https://zenodo.org
2. Click "Sign up" in top right
3. Choose authentication method:
   - **Recommended**: GitHub account (papegu)
   - Alternative: Email registration
4. Fill form:
   - Email: gueyeval@hotmail.com
   - Name: Pape ElHadji Abdoulaye Gueye
   - Affiliation: Alioune Diop University, Bambey, Senegal
5. Verify email address
6. Accept Zenodo terms & conditions
7. **Success**: You're logged in to Zenodo

---

## 📤 STEP 3: UPLOAD TO ZENODO

### Option A: Direct Upload (Recommended for first-time)

1. **Log into Zenodo**: https://zenodo.org/login
2. Click **"Upload"** button (top navigation)
3. Choose upload method: **"Classic Uploader"**
4. **Drag & drop** your `.zip` file OR **Browse and select**

### File Details Form:

**Publication Type**:
```
Select: Research Software
(or: Research Artifact / Dataset if code is secondary)
```

**Title**:
```
Deep Temporal Ensemble for Millet Yield Prediction: 
Reproducible Research Framework with Data Leakage Audit
```

**Authors** (add all 4):
```
1. Pape ElHadji Abdoulaye Gueye (ORCID: [if available])
   Affiliation: Alioune Diop University, Bambey, Senegal

2. Cherif B. Deme
   Affiliation: Alioune Diop University, Bambey, Senegal

3. Seydou Nourou Sylla
   Affiliation: Alioune Diop University, Bambey, Senegal

4. Adrien Basse
   Affiliation: Alioune Diop University, Bambey, Senegal
```

**Description**:
```
This repository contains fully reproducible code and results for:
"Deep Temporal Ensemble for Millet Yield Prediction: Data Leakage Audit, 
Hybrid Stacking vs. XGBoost, and Senegal-India Validation"

Includes:
- 10 Python scripts implementing R2-R8 reviewer experiments
- Central configuration with global seed control (seed=42)
- Results tables (CSV), figures (PNG), and metadata (JSON)
- Full execution logs with timestamps
- Comprehensive reproducibility guide

All experiments use deterministic seeds [0, 1, 2] and can be reproduced 
in 2-3 minutes with: python run_master_orchestrator.py

Keywords: Millet yield prediction, data leakage audit, ensemble learning,
XGBoost, temporal deep learning, reproducible research, Senegal
```

**Keywords** (comma-separated):
```
millet yield prediction, data leakage audit, ensemble learning, XGBoost, 
temporal deep learning, TimesNet, FEDformer, TimeMixer, Senegal, 
calibrated synthetic validation, reproducible research, non-overlapping windows
```

**License**:
```
Select: MIT License
(Other options available but MIT is recommended)
```

**Related Identifiers** (optional):
```
Link to GitHub: https://github.com/papegu/hybrid_improved_stacking_model
Link to paper (after IEEE Access accepted):
  - Will be added post-publication
```

**Contributors** (optional):
```
If applicable, add:
- Advisor names
- Data sources
- Funding agencies
```

**Funding** (if applicable):
```
[Leave blank or add if institutional support provided]
```

**Note**: 
```
Companion to IEEE Access manuscript submitted 2026-08-12
Manuscript Title: [Same as above]
Corresponding Author: gueyeval@hotmail.com
```

---

## ✅ STEP 4: COMPLETE UPLOAD

1. **Scroll down** and review all fields
2. Click **"Publish"** or **"Save as draft"** (if you want to review first)
3. **Confirmation**: Zenodo will generate a **DOI** automatically

### DOI Format:
```
Example: 10.5281/zenodo.XXXXXXX
Your Zenodo URL: https://zenodo.org/records/XXXXXXX
```

**Copy this DOI** - you'll need it for the manuscript!

---

## 📝 STEP 5: ADD DOI TO MANUSCRIPT

Once you have the Zenodo DOI, update the manuscript to reference it:

**In LaTeX** (add to Results or Appendix section):

```latex
\begin{quote}
\textbf{Data Availability}: All code, configuration files, results tables, 
and execution logs are archived on Zenodo with DOI: 10.5281/zenodo.XXXXXXX. 
The master orchestration script can reproduce all seven experiments (R2--R8) 
in 2--3 minutes with global seed=42 and random seeds=[0,1,2].
\end{quote}
```

**In IEEE Access submission form**:
- Add under "Availability of Code and Data"
- Reference: "Code and results available at Zenodo DOI: 10.5281/zenodo.XXXXXXX"

---

## 🔗 STEP 6: LINK TO GITHUB (Optional but Recommended)

If you want automatic updates to Zenodo when GitHub changes:

1. **Enable Zenodo-GitHub Integration**:
   - Go to GitHub account settings
   - Authorize Zenodo app
   - Select repository: `papegu/hybrid_improved_stacking_model`

2. **Create GitHub Release**:
   ```bash
   git tag -a v1.0.0 -m "Initial release for IEEE Access submission"
   git push origin v1.0.0
   ```

3. **Zenodo Auto-Archives**:
   - Automatically creates snapshot
   - Generates DOI
   - Links to GitHub release

---

## 📋 ZENODO CHECKLIST

**Before Publishing**:
- [x] All files in archive
- [x] README included
- [x] LICENSE included  
- [x] requirements.txt included
- [x] All 4 authors listed
- [x] Affiliations correct
- [x] Keywords comprehensive
- [x] Title matches manuscript
- [x] Description mentions reproducibility
- [x] File size reasonable (< 100 MB)

**After Publishing**:
- [x] DOI generated successfully
- [x] URL accessible (try opening link)
- [x] Metadata displays correctly
- [x] Download option works
- [x] Copy DOI to clipboard
- [x] Add to manuscript reference

---

## 🎯 ZENODO BENEFITS

✅ **Permanent DOI**: Citable forever (10.5281 prefix)  
✅ **Versioning**: Can upload updates, maintain version history  
✅ **Open Science**: 100% free, no account restrictions  
✅ **Indexing**: Indexed by Google Scholar, ORCID, Crossref  
✅ **Visibility**: Shows in research profiles, institutional repositories  
✅ **Impact**: Increases manuscript citations (reproducible code helps!)  

---

## 📧 AFTER ZENODO UPLOAD

### Update Manuscript with DOI

**Add to Supplementary Materials Section**:
```
All code and results are available at Zenodo:
DOI: 10.5281/zenodo.XXXXXXX
GitHub: https://github.com/papegu/hybrid_improved_stacking_model

To reproduce all experiments:
python run_master_orchestrator.py

Expected runtime: 2-3 minutes
Global seed: 42
Random seeds: [0, 1, 2]
```

### Citation Format

**APA**:
```
Gueye, P. E. A., Deme, C. B., Sylla, S. N., & Basse, A. (2026). 
Deep Temporal Ensemble for Millet Yield Prediction: Reproducible 
Research Framework with Data Leakage Audit [Computer software]. 
Zenodo. https://doi.org/10.5281/zenodo.XXXXXXX
```

**BibTeX**:
```bibtex
@software{gueye2026millet,
  author = {Gueye, Pape ElHadji Abdoulaye and Deme, Cherif B. and 
            Sylla, Seydou Nourou and Basse, Adrien},
  title = {Deep Temporal Ensemble for Millet Yield Prediction: 
           Reproducible Research Framework with Data Leakage Audit},
  year = {2026},
  doi = {10.5281/zenodo.XXXXXXX},
  url = {https://zenodo.org/records/XXXXXXX}
}
```

---

## 🆘 TROUBLESHOOTING

### Issue: File size too large
**Solution**: 
- Remove large PNG files (keep only figures)
- Compress images to web resolution (96 DPI)
- Remove redundant CSV files
- Goal: Keep .zip < 50 MB

### Issue: DOI not appearing
**Solution**:
- Wait 1-2 hours for processing
- Refresh page
- Check spam folder for confirmation email
- Contact zenodo@cern.ch if still missing

### Issue: Need to update after publication
**Solution**:
- Go to "New version" button
- Upload corrected files
- Zenodo creates new DOI but links versions
- Update manuscript reference

---

## 🎯 FINAL CHECKLIST

**Before IEEE Access Submission**:
- [x] Archive created locally
- [x] All files organized
- [x] ZIP file < 50 MB
- [x] Zenodo account created
- [x] Files uploaded to Zenodo
- [x] DOI generated & copied
- [x] Manuscript updated with DOI
- [x] Citation format prepared
- [x] GitHub linked (optional)
- [x] Test download from Zenodo

**Estimated Time**: 15-20 minutes total

---

**Status**: Ready to archive ✓  
**Next Step**: Follow IEEE_ACCESS_SUBMISSION_CHECKLIST.md
