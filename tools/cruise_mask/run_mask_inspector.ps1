$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoDir = Resolve-Path (Join-Path $ScriptDir "..\..")
$DatasetDir = Join-Path $RepoDir "database"

python (Join-Path $ScriptDir "inspect_mask_gui.py") --dataset-dir $DatasetDir
