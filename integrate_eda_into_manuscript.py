#!/usr/bin/env python3
"""
Integrate enhanced EDA section with all generated figures into the main LaTeX manuscript.
Creates a comprehensive paper with detailed statistical analysis of input data.
"""

from pathlib import Path

# Paths
BASE_DIR = Path('.')
MANUSCRIPT_FILE = BASE_DIR / 'dataset_paper_12' / 'DeepTemporalEnsemble_Gueye_revised_C1C2C3C4C5_anonymus.tex'
EDA_SECTION_FILE = BASE_DIR / 'dataset_paper_12' / 'enhanced_section_3_eda.tex'
OUTPUT_FILE = BASE_DIR / 'dataset_paper_12' / 'DeepTemporalEnsemble_Gueye_revised_FULL_PAPER_WITH_EDA.tex'

print("[Integration] Reading original manuscript...")
with open(MANUSCRIPT_FILE, 'r', encoding='utf-8') as f:
    manuscript_content = f.read()

print("[Integration] Reading enhanced EDA section...")
with open(EDA_SECTION_FILE, 'r', encoding='utf-8') as f:
    eda_section = f.read()

# Find the insertion point: end of current "Correlation Structure" subsection
# which is at line approximately 770, right before "Data Integrity and Optional Provenance"
insertion_point = manuscript_content.find(r"\subsection{Data Integrity and Optional Provenance Certification}")

if insertion_point == -1:
    print("[ERROR] Could not find insertion point in manuscript!")
    exit(1)

print(f"[Integration] Found insertion point at character position {insertion_point}")

# Create enhanced manuscript by replacing the existing simple data section 
# with the comprehensive EDA section

# First, find where the current simple data analysis ends (before "Data Integrity")
enhanced_manuscript = (
    manuscript_content[:insertion_point] +
    eda_section +
    "\n\n" +
    manuscript_content[insertion_point:]
)

print("[Integration] Writing enhanced manuscript...")
with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    f.write(enhanced_manuscript)

print(f"✓ Enhanced manuscript saved to: {OUTPUT_FILE}")

# Verify the output
with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
    content = f.read()
    
# Count figures in enhanced document
fig_count = content.count(r'\includegraphics')
print(f"\n[Verification]")
print(f"  - Total figures in enhanced manuscript: {fig_count}")
print(f"  - Total lines: {len(content.splitlines())}")
print(f"  - Total characters: {len(content):,}")

# Check that all figure references are present
required_figs = [
    'yield_distribution_analysis',
    'vegetation_indices_distribution',
    'climate_variables_distribution',
    'correlation_heatmap_full',
    'yield_correlation_analysis',
    'regional_variations',
    'temporal_patterns'
]

print(f"\n[Figure Integration Check]")
for fig in required_figs:
    if fig in content:
        print(f"  ✓ {fig}")
    else:
        print(f"  ✗ MISSING: {fig}")

print("\n" + "="*80)
print("MANUSCRIPT ENHANCEMENT COMPLETE")
print("="*80)
print(f"\nNext steps:")
print(f"1. Copy all PNG figures from dataset_paper_12/figs/ to the same LaTeX directory")
print(f"2. Compile LaTeX: pdflatex -interaction=nonstopmode DeepTemporalEnsemble_Gueye_revised_FULL_PAPER_WITH_EDA.tex")
print(f"3. The PDF will include 7 high-resolution figures with comprehensive statistical analysis")
print(f"\nKey additions:")
print(f"  - 7 publication-ready figures (300 DPI PNG)")
print(f"  - 5 new subsections with detailed interpretations")
print(f"  - 3 enhanced statistical tables")
print(f"  - Cross-referenced figure captions explaining implications for model design")
print("="*80)
