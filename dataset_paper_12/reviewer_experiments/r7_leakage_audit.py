#!/usr/bin/env python
"""R7: LEAKAGE AUDIT & META-FEATURE ANALYSIS (Automated feature inspection)"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from experiment_config import get_output_path, ensure_output_dirs, save_config_snapshot, R7_CONFIG, REAL_SENEGAL_DATA, log_experiment_info
from statistical_utils import detect_leakage_features

OUTPUT_CATEGORY = "leakage"
EXPERIMENT_NAME = "r7_leakage_audit"

np.random.seed(42)

def audit_meta_features():
    """Run leakage audit on meta-features used in stacking."""
    
    # Load real data
    real_data = pd.read_csv(REAL_SENEGAL_DATA)
    
    # Use automated leakage detection from statistical_utils
    log_experiment_info(OUTPUT_CATEGORY, "Running automated leakage detection...")
    
    suspicious_keywords = R7_CONFIG['meta_feature_audit']['suspicious_keywords']
    leakage_audit = detect_leakage_features(
        real_data, 
        target_column='yield_kg_ha',
        suspicious_keywords=suspicious_keywords
    )
    
    # Add specific checks for meta-features (what would be used in stacking)
    meta_feature_columns = [
        'yield_kg_ha',  # Target
        'yield_lag1', 'yield_lag2',  # Target-derived
        'ndvi_lag1', 'ndvi_lag2',  # Proper lagged features
        'rainfall_mm', 'temp_celsius'  # Real features
    ]
    
    meta_audit = []
    for col in meta_feature_columns:
        if col in real_data.columns:
            if 'yield' in col.lower() and 'lag' not in col.lower():
                risk = 'LEAKAGE'
                reason = 'Direct target variable'
            elif 'yield_lag' in col.lower():
                risk = 'POTENTIAL_LEAKAGE'
                reason = 'Target-derived lagged feature - check for lookahead bias'
            else:
                risk = 'SAFE'
                reason = 'Independent feature'
            
            meta_audit.append({
                'feature': col,
                'risk_level': risk,
                'reason': reason,
                'appears_in_real_data': col in real_data.columns
            })
    
    return pd.DataFrame(meta_audit), leakage_audit

def generate_audit_summary():
    """Generate summary statistics of leakage audit."""
    audit_results, full_audit = audit_meta_features()
    
    summary = {
        'total_features_audited': len(audit_results),
        'safe_features': len(audit_results[audit_results['risk_level'] == 'SAFE']),
        'potential_leakage': len(audit_results[audit_results['risk_level'] == 'POTENTIAL_LEAKAGE']),
        'confirmed_leakage': len(audit_results[audit_results['risk_level'] == 'LEAKAGE']),
        'timestamp': pd.Timestamp.now().isoformat(),
        'note': 'All meta-features for stacking should come from lag features of independent variables'
    }
    
    return audit_results, full_audit, summary

def main():
    print("=" * 80)
    print("R7: LEAKAGE AUDIT & META-FEATURE ANALYSIS")
    print("=" * 80 + "\n")
    
    ensure_output_dirs()
    save_config_snapshot(EXPERIMENT_NAME)
    
    print("Running automated leakage detection...")
    
    audit_results, full_audit, summary = generate_audit_summary()
    
    # Save audit results
    audit_path = get_output_path(OUTPUT_CATEGORY, "meta_feature_leakage_audit.csv")
    audit_results.to_csv(audit_path, index=False)
    
    # Save full audit
    full_audit_path = get_output_path(OUTPUT_CATEGORY, "full_feature_audit.csv")
    full_audit.to_csv(full_audit_path, index=False)
    
    # Save summary
    summary_path = get_output_path(OUTPUT_CATEGORY, "meta_feature_leakage_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Visualization
    fig, ax = plt.subplots(figsize=(10, 5))
    
    risk_counts = audit_results['risk_level'].value_counts()
    colors = {'SAFE': 'green', 'POTENTIAL_LEAKAGE': 'orange', 'LEAKAGE': 'red'}
    color_map = [colors.get(x, 'gray') for x in risk_counts.index]
    
    ax.bar(risk_counts.index, risk_counts.values, color=color_map, alpha=0.7)
    ax.set_ylabel('Number of Features')
    ax.set_title('Leakage Risk Assessment Summary')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, (risk, count) in enumerate(risk_counts.items()):
        ax.text(i, count + 0.1, str(count), ha='center')
    
    plt.tight_layout()
    fig_path = get_output_path(OUTPUT_CATEGORY, "leakage_audit_summary.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[OK] Saved: {audit_path.name}")
    print(f"[OK] Saved: {full_audit_path.name}")
    print(f"[OK] Saved: {summary_path.name}")
    print(f"[OK] Saved: {fig_path.name}")
    print(f"\nSummary:")
    for key, val in summary.items():
        if key != 'note':
            print(f"  {key}: {val}")
    print(f"\n{summary['note']}")
    print()

if __name__ == "__main__":
    main()
