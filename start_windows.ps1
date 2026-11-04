param(
    [string]$ModelDir = '',
    [ValidateSet('neural', 'candidate')][string]$Backend = 'neural',
    [switch]$ExperimentalThresholds,
    [switch]$CheckOnly,
    [ValidateRange(0,65535)][int]$Port = 0
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$projectUtf8Encoding = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = $projectUtf8Encoding
$OutputEncoding = $projectUtf8Encoding
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$diagnosticDir = Join-Path $PSScriptRoot 'outputs\diagnostics'
$transcribing = $false
$exitCode = 0

function Invoke-ProjectPython([string]$Stage, [string[]]$CommandArgs) {
    Write-Host "[Stage] $Stage"
    & $script:pythonExe @CommandArgs
    if ($LASTEXITCODE -ne 0) { throw "$Stage failed (exit $LASTEXITCODE). See the details above and the diagnostic log." }
}

try {
    New-Item -ItemType Directory -Path $diagnosticDir -Force | Out-Null
    try {
        Start-Transcript -LiteralPath (Join-Path $diagnosticDir "startup_$stamp.log") -Force | Out-Null
        $transcribing = $true
    } catch { Write-Host "Unable to save console log: $($_.Exception.Message)" }
    $script:pythonExe = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    $pythonPrefix = @()
    if (-not (Test-Path -LiteralPath $script:pythonExe)) {
        if ($CheckOnly) {
            if (Get-Command py -ErrorAction SilentlyContinue) {
                $script:pythonExe = 'py'; $pythonPrefix = @('-3')
            } elseif (Get-Command python -ErrorAction SilentlyContinue) {
                $script:pythonExe = 'python'
            } else { throw 'Python was not found. Install Python 3.12 or 3.13, then run this check again.' }
            Write-Host 'No project .venv exists; checking the system Python without installing packages.'
        } else {
            Write-Host '[Stage] Create project Python environment'
            if (Get-Command py -ErrorAction SilentlyContinue) { & py -3 -m venv .venv }
            elseif (Get-Command python -ErrorAction SilentlyContinue) { & python -m venv .venv }
            else { throw 'Python was not found. Install Python 3.12 or 3.13, then start again.' }
            if ($LASTEXITCODE -ne 0) { throw 'Unable to create .venv. Keep the existing project and check the Python installation.' }
        }
    }
    Write-Host "Project: $PSScriptRoot"
    & $script:pythonExe @pythonPrefix -c "import sys; print('Python:',sys.executable); print('Version:',sys.version.split()[0])"
    if ($LASTEXITCODE -ne 0) { throw 'The selected Python cannot run. Check the existing .venv before changing it.' }
    if ($ExperimentalThresholds -and $Backend -eq 'candidate') { throw '-ExperimentalThresholds requires -Backend neural.' }
    $env:MODEL_BACKEND = $Backend
    if ($Backend -eq 'neural') {
        if ($ModelDir) { $ModelDir = [System.IO.Path]::GetFullPath($ModelDir) }
        elseif (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'outputs\best\model.pt')) {
            $ModelDir = Join-Path $PSScriptRoot 'outputs\best'
        } else {
            $searchRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
            $found = @(Get-ChildItem -LiteralPath $searchRoot -Recurse -File -Filter model.pt -ErrorAction SilentlyContinue |
                Where-Object { $_.Directory.Name -eq 'best' -and (Test-Path -LiteralPath (Join-Path $_.DirectoryName 'config.json')) })
            if ($found.Count -eq 1) { $ModelDir = $found[0].DirectoryName }
            elseif ($found.Count -gt 1) {
                Write-Host 'Several neural model directories were found:'
                $found | ForEach-Object { Write-Host $_.DirectoryName }
                throw 'Select the intended model with -ModelDir; no model was selected automatically.'
            }
        }
        if (-not $ModelDir) { $ModelDir = Join-Path $PSScriptRoot 'outputs\best' }
        $env:MODEL_DIR = $ModelDir
    }
    $env:RAG_RETRIEVAL = 'hybrid'
    $env:RAG_EMBEDDING_DIR = Join-Path $PSScriptRoot 'models\bge-small-zh-v1.5'
    if (-not $env:KNOWLEDGE_DIR) { $env:KNOWLEDGE_DIR = Join-Path $PSScriptRoot 'knowledge' }
    if (-not $env:RAG_INDEX) { $env:RAG_INDEX = Join-Path $PSScriptRoot 'outputs\rag_index.joblib' }
    Remove-Item Env:NER_THRESHOLDS -ErrorAction SilentlyContinue
    if ($ExperimentalThresholds) { $env:NER_THRESHOLDS = Join-Path $PSScriptRoot 'configs\ner_thresholds_experimental.json' }
    if ($Port -gt 0) { $env:GRADIO_SERVER_PORT = "$Port" }
    if ($CheckOnly) {
        & $script:pythonExe @pythonPrefix -m src.diagnostics --probe --output (Join-Path $diagnosticDir "environment_$stamp.json")
        $exitCode = $LASTEXITCODE
    } else {
        Invoke-ProjectPython 'Check/install project dependencies (existing compatible PyTorch is reused)' @('-m','pip','install','-r','requirements.txt')
        Invoke-ProjectPython 'Check dependencies and selected entity model files' @('-m','src.diagnostics','--skip-index','--startup','--output',(Join-Path $diagnosticDir "before_$stamp.json"))
        Write-Host '[Stage] Rebuild local knowledge index'
        & $script:pythonExe -m src.rag_index --source-dir $env:KNOWLEDGE_DIR --output $env:RAG_INDEX --semantic-model $env:RAG_EMBEDDING_DIR
        if ($LASTEXITCODE -ne 0) {
            Write-Host 'Index rebuild did not finish. The page will show the issue; use Knowledge Management to repair the documents/index.'
        }
        Invoke-ProjectPython 'Verify model loading and environment' @('-m','src.diagnostics','--probe','--startup','--output',(Join-Path $diagnosticDir "environment_$stamp.json"))
        Write-Host "Entity backend: $Backend"
        if ($Backend -eq 'neural') { Write-Host "Neural model: $ModelDir" }
        Write-Host 'Open the localhost URL below. Keep this window open.'
        & $script:pythonExe -m app.demo
        $exitCode = $LASTEXITCODE
    }
} catch {
    $exitCode = 1
    Write-Host "Stopped: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host 'Run check_environment.bat for a report. Use -ModelDir for the original neural model, or -Backend candidate for the bundled baseline.'
} finally {
    Write-Host "Reports/logs: $diagnosticDir"
    if ($transcribing) { Stop-Transcript | Out-Null }
}
exit $exitCode
