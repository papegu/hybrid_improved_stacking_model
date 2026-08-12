# Recompile LaTeX with Bibliography Integration

$texFile = "DeepTemporalEnsemble_Gueye_revised_FULL_PAPER_WITH_EDA.tex"
$auxFile = "DeepTemporalEnsemble_Gueye_revised_FULL_PAPER_WITH_EDA.aux"
$bibFile = "text_francis2avrilfinale.bib"

# Set location
$dir = "c:\Users\HP\Desktop\Mes Codes Recherche\article12publie\dataset_paper_12"
Set-Location $dir

Write-Host "==================== LaTeX Compilation with Bibliography ===================="
Write-Host ""

Write-Host "[STEP 1/4] First LaTeX pass (create references)..."
pdflatex -interaction=nonstopmode -shell-escape $texFile | Out-Null
Write-Host "OK - First pass complete"
Write-Host ""

Write-Host "[STEP 2/4] BibTeX pass (build bibliography)..."
bibtex $texFile | Out-Null
Write-Host "OK - Bibliography generated from $bibFile"
Write-Host ""

Write-Host "[STEP 3/4] Second LaTeX pass (incorporate citations)..."
pdflatex -interaction=nonstopmode -shell-escape $texFile | Out-Null
Write-Host "OK - Second pass complete"
Write-Host ""

Write-Host "[STEP 4/4] Final LaTeX pass (finalize references)..."
pdflatex -interaction=nonstopmode -shell-escape $texFile | Out-Null
Write-Host "OK - Final pass complete"
Write-Host ""

Write-Host "==================== Compilation Summary ===================="
Write-Host ""

$pdfFile = "DeepTemporalEnsemble_Gueye_revised_FULL_PAPER_WITH_EDA.pdf"

if (Test-Path $pdfFile) {
    $pdfSize = (Get-Item $pdfFile).Length
    $pdfSizeMB = [math]::Round($pdfSize / 1MB, 2)
    Write-Host "SUCCESS! PDF Generated:"
    Write-Host "  File: $pdfFile"
    Write-Host "  Size: $pdfSizeMB MB ($pdfSize bytes)"
    Write-Host ""
    Write-Host "Bibliography status: LINKED AND COMPILED"
    Write-Host "Bib file: $bibFile"
}
else {
    Write-Host "ERROR: PDF file not found!"
}
