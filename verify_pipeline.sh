#!/bin/bash

# --- OMAV MVP-2 Pipeline Certification Script ---
# This script runs the full suite of 10 tests for Paper 3 (77-dim Analysis)

echo "============================================================"
echo "🚀 INITIALIZING OMAV PIPELINE CERTIFICATION"
echo "Project: MVP-2 | Goal: SP500 12-Sector / 77-Series Analysis"
echo "Timestamp: $(date)"
echo "============================================================"

# 1. Geometry Engine Certification (7 files)
echo ""
echo "--- STEP 1: GEOMETRY ENGINE (RAO-FISHER & RICCI) ---"
pytest \
    tests/test_geo_rolling.py \
    tests/test_geo_mean.py \
    tests/test_geo_proxy.py \
    tests/test_geo_stats.py \
    tests/test_geo_ricci_diag.py \
    tests/test_geo_ricci_full.py \
    tests/test_geo_dp.py -v

# Capture the exit code of the last command
GEO_STATUS=$?

# 2. Signal Intelligence Certification (3 files)
echo ""
echo "--- STEP 2: SIGNAL INTELLIGENCE (DP, TSS, ENTROPY) ---"
pytest \
    tests/test_signal_papadopoulos.py \
    tests/test_signal_tss.py \
    tests/test_signal_entropy.py -v

SIG_STATUS=$?

# --- FINAL VERDICT ---
echo ""
echo "============================================================"
if [ $GEO_STATUS -eq 0 ] && [ $SIG_STATUS -eq 0 ]; then
    echo "✅ CERTIFICATION SUCCESSFUL"
    echo "The manifold engine is stable for 77-dimensional stress."
    echo "You may proceed with Paper 3 production (Est: 2.65 hours)."
else
    echo "❌ CERTIFICATION FAILED"
    echo "Please review the logs above before launching production."
    exit 1
fi
echo "============================================================"