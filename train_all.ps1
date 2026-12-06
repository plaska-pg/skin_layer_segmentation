<#
  Trains every model on the current dataset, one after another:
    1. dataset check + detector data rebuild (cached, quick if nothing changed)
    2. segmentation       training/semseg/train_semseg.py      -> runs/semseg/<Name>
    3. ROI + follicle + quality  training/qc_pipeline/qc_pipeline.py -> runs/qc_pipeline/<Name>
    4. orientation        training/rotation/rotate.py          -> runs/rotation/<Name>
  Best weights are copied to models/<Name>_{semseg,roi_det,follicle_det,qual,rotate}_best.pt.
  -Activate also points base_config.yaml at them (otherwise predict.py keeps the current models).
  Logs: runs/train_all/<Name>/*.log. Stops at the first failing step.

  .\train_all.ps1                     # name = all_<date>_<time>
  .\train_all.ps1 -Name dec -Activate
#>
param(
    [ValidatePattern('^[\w.-]+$')][string]$Name = ("all_" + (Get-Date -Format "yyyyMMdd_HHmm")),
    [switch]$Activate
)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    $Python = ".venv\Scripts\python.exe"
    if (-not (Test-Path $Python)) { throw "$Python not found; create the venv first (see README.md)" }
    foreach ($d in "runs\semseg\$Name", "runs\qc_pipeline\$Name", "runs\rotation\$Name") {
        if (Test-Path $d) { throw "$d already exists; choose another -Name" }
    }
    $LogDir = "runs\train_all\$Name"
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null

    function Step([string]$Title, [string]$Log, [string]$Arguments) {
        $t = Get-Date
        Write-Host ("[{0:HH:mm}] {1}  (log: {2}\{3})" -f $t, $Title, $LogDir, $Log)
        # cmd merges stderr into the log without PowerShell turning it into errors
        cmd /c "$Python -u $Arguments > $LogDir\$Log 2>&1"
        if ($LASTEXITCODE -ne 0) { throw "$Title failed (exit $LASTEXITCODE); see $LogDir\$Log" }
        Write-Host ("        done in {0:hh\:mm\:ss}" -f ((Get-Date) - $t))
    }

    Step "Dataset check" "check.log" "training\datasets.py check"
    Step "Detector data" "prepare.log" "training\annotate_qc_boxes.py --prepare-only"
    Step "Segmentation" "semseg.log" "training\semseg\train_semseg.py train --name $Name"
    Step "ROI + follicle + quality" "qc_pipeline.log" "training\qc_pipeline\qc_pipeline.py train --name $Name"
    Step "Orientation" "rotation.log" "training\rotation\rotate.py train --output runs\rotation\$Name\rotate_model.pt"

    Copy-Item "runs\semseg\$Name\best.pt" "models\${Name}_semseg_best.pt" -Force
    Copy-Item "runs\rotation\$Name\rotate_model.pt" "models\${Name}_rotate_best.pt" -Force
    $New = [ordered]@{
        weights          = "models/${Name}_semseg_best.pt"
        roi_weights      = "models/${Name}_roi_det_best.pt"
        follicle_weights = "models/${Name}_follicle_det_best.pt"
        quality_weights  = "models/${Name}_qual_best.pt"
        rotation_weights = "models/${Name}_rotate_best.pt"
    }
    foreach ($w in $New.Values) { if (-not (Test-Path $w)) { throw "$w missing after training" } }

    if ($Activate) {
        $cfgPath = Join-Path $PSScriptRoot "base_config.yaml"
        Copy-Item $cfgPath "$LogDir\base_config.before.yaml"
        $cfg = [IO.File]::ReadAllText($cfgPath)
        foreach ($k in $New.Keys) {
            $cfg = [regex]::Replace($cfg, "(?m)^([ \t]*$k[ \t]*:[ \t]*)\S+", "`${1}$($New[$k])")
        }
        [IO.File]::WriteAllText($cfgPath, $cfg, (New-Object Text.UTF8Encoding $false))
        Write-Host "base_config.yaml now uses the new models (previous copy: $LogDir\base_config.before.yaml)"
    } else {
        Write-Host "New models (base_config.yaml unchanged; set these keys in it to use them):"
        $New.GetEnumerator() | ForEach-Object { Write-Host "  $($_.Key): $($_.Value)" }
    }
}
finally {
    Pop-Location
}
