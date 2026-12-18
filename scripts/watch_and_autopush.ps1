param(
    [int]$DebounceSeconds = 12,
    [string]$Branch = "main"
)

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " VeriStock Auto-Sync Watcher (Auto-Commit & Auto-Push)" -ForegroundColor Cyan
Write-Host " Repo   : $RepoRoot" -ForegroundColor Gray
Write-Host " Branch : $Branch | Debounce: ${DebounceSeconds}s" -ForegroundColor Gray
Write-Host " Press Ctrl+C to stop watching." -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan

# Ensure post-commit hook path is enabled
git config core.hooksPath .githooks

while ($true) {
    Start-Sleep -Seconds $DebounceSeconds
    $changes = git status --porcelain
    if (-not [string]::IsNullOrWhiteSpace($changes)) {
        $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        $fileCount = ($changes -split "`n" | Where-Object { $_.Trim() -ne "" }).Count
        Write-Host "[$timestamp] Detected $fileCount changed item(s). Staging and syncing..." -ForegroundColor Green

        git add -A
        # Double-check staged changes exist after .gitignore rules
        $staged = git diff --cached --name-only
        if (-not [string]::IsNullOrWhiteSpace($staged)) {
            $msg = "chore(auto-sync): update $fileCount file(s) at $timestamp"
            git commit -m $msg
            if ($LASTEXITCODE -eq 0) {
                # Explicit push fallback in case hooks are disabled
                git push origin $Branch
                if ($LASTEXITCODE -eq 0) {
                    Write-Host "[$timestamp] Auto-push succeeded to origin/$Branch." -ForegroundColor Cyan
                } else {
                    Write-Host "[$timestamp] Push failed (check internet/credentials). Will retry on next cycle." -ForegroundColor Red
                }
            }
        }
    }
}
