[CmdletBinding()]
param(
    [ValidateRange(1, 25)]
    [int] $MaxCycles = 1,

    [ValidateRange(0, 3)]
    [int] $MaxRepairAttempts = 3,

    [ValidateRange(60, 3600)]
    [int] $MaxProcessSeconds = 900,

    [string] $CodexModel = 'gpt-6-luna',

    [ValidateSet('true', 'false', 'True', 'False', '1', '0')]
    [string] $AllowDirtyWorkspace = 'false'
)

$ErrorActionPreference = 'Stop'
$allowDirty = $AllowDirtyWorkspace -match '^(?i:true|1)$'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$gitRoot = (& git -C $repoRoot rev-parse --show-toplevel 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $gitRoot) {
    throw "Cannot identify a Git repository at $repoRoot"
}
$gitRoot = (Resolve-Path $gitRoot.Trim()).Path
if ($gitRoot -ne $repoRoot) {
    throw "Script root does not match repository root: $repoRoot versus $gitRoot"
}

$codexCommand = Get-Command codex -ErrorAction Stop
$roadmapPath = Join-Path $repoRoot 'ROADMAP.md'
$statePath = Join-Path $repoRoot 'docs\PROJECT_STATE.md'
$decisionsPath = Join-Path $repoRoot 'docs\DECISIONS.md'
$metricsPath = Join-Path $repoRoot 'docs\science\METRICS.md'
$verificationPath = Join-Path $repoRoot 'docs\science\VERIFICATION.md'
$skillPath = Join-Path $repoRoot '.agents\skills\galfold-work-cycle\SKILL.md'
$requiredPaths = @($roadmapPath, $statePath, $decisionsPath, $metricsPath, $verificationPath, $skillPath)
foreach ($path in $requiredPaths) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Required persistent context file is missing: $path"
    }
}

$runId = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ') + '-' + [Guid]::NewGuid().ToString('N').Substring(0, 8)
$runRoot = Join-Path $repoRoot (Join-Path 'outputs\codex_cycles' $runId)
New-Item -ItemType Directory -Path $runRoot -Force | Out-Null
$runStatusPath = Join-Path $runRoot 'cycle-status.json'
$cycleResults = [System.Collections.Generic.List[object]]::new()
$overallStatus = 'PASS'
$exitCode = 0

function Get-StatusLines {
    param([string] $Root)
    $status = @(& git -C $Root status --porcelain --untracked-files=normal)
    if ($LASTEXITCODE -ne 0) { throw 'git status failed.' }
    return $status
}

function Get-ReadyWorkPackage {
    param([string] $Path)
    $roadmap = Get-Content -LiteralPath $Path -Raw
    $sections = [regex]::Split($roadmap, '(?m)(?=^###\s)')
    $taskMap = @{}
    $taskList = [System.Collections.Generic.List[object]]::new()
    foreach ($section in $sections) {
        if ($section -match '(?m)^###\s+(?<id>[A-Z][A-Z0-9-]+)\s+—\s+(?<title>.+)$') {
            $taskId = $Matches.id
            $taskTitle = $Matches.title
            $status = 'UNKNOWN'
            if ($section -match '(?im)^- \*\*Status:\*\*\s*(?<status>[A-Z_]+)\s*$') { $status = $Matches.status }
            $task = [pscustomobject]@{ Id = $taskId; Section = $section; Status = $status; Title = $taskTitle }
            $taskMap[$taskId] = $task
            $taskList.Add($task)
        }
    }
    foreach ($task in $taskList) {
        $taskId = $task.Id
        if ($task.Status -ne 'READY') { continue }
        $dependencyLine = ''
        if ($task.Section -match '(?im)^- \*\*Dependencies:\*\*\s*(?<deps>.+)$') { $dependencyLine = $Matches.deps }
        $dependencies = [regex]::Matches($dependencyLine, '\b(?:INFRA-\d{3}|P\d-\d{3})\b') | ForEach-Object { $_.Value }
        $satisfied = $true
        foreach ($dependency in $dependencies) {
            if (-not $taskMap.ContainsKey($dependency) -or $taskMap[$dependency].Status -ne 'VERIFIED') { $satisfied = $false; break }
        }
        if ($satisfied) { return [pscustomobject]@{ Id = $taskId; Title = $task.Title; Section = $task.Section.Trim() } }
    }
    return $null
}

function Get-WorkPackageSection {
    param([string] $Path, [string] $TaskId)
    $roadmap = Get-Content -LiteralPath $Path -Raw
    $sections = [regex]::Split($roadmap, '(?m)(?=^###\s)')
    foreach ($section in $sections) {
        if ($section -match "(?m)^###\s+$([regex]::Escape($TaskId))\s+—\s+") { return $section.Trim() }
    }
    return $null
}

function Write-RunStatus {
    param([string] $Path, [object] $Status)
    $jsonText = $Status | ConvertTo-Json -Depth 10
    [System.IO.File]::WriteAllText($Path, $jsonText, [System.Text.UTF8Encoding]::new($false))
}

for ($cycle = 1; $cycle -le $MaxCycles; $cycle++) {
    $gitStatus = @(Get-StatusLines -Root $repoRoot)
    if ($gitStatus.Count -gt 0 -and -not $allowDirty) {
        $overallStatus = 'BLOCKED'
        $exitCode = 20
        $cycleResults.Add([pscustomobject]@{
            cycle = $cycle; task_id = $null; status = 'BLOCKED'
            reason = 'Dirty workspace; rerun only after review or an explicit -AllowDirtyWorkspace $true.'
            git_status = $gitStatus; attempts = @()
        })
        break
    }

    $workPackage = Get-ReadyWorkPackage -Path $roadmapPath
    if (-not $workPackage) {
        $overallStatus = 'BLOCKED'
        $exitCode = 21
        $cycleResults.Add([pscustomobject]@{
            cycle = $cycle; task_id = $null; status = 'BLOCKED'
            reason = 'No dependency-satisfied READY work package was found.'
            git_status = $gitStatus; attempts = @()
        })
        break
    }

    $head = (& git -C $repoRoot rev-parse HEAD).Trim()
    $stateText = Get-Content -LiteralPath $statePath -Raw
    $decisionsText = Get-Content -LiteralPath $decisionsPath -Raw
    $metricsText = Get-Content -LiteralPath $metricsPath -Raw
    $verificationText = Get-Content -LiteralPath $verificationPath -Raw
    $skillText = Get-Content -LiteralPath $skillPath -Raw
    $attemptResults = [System.Collections.Generic.List[object]]::new()
    $taskStatus = 'FAIL'
    $lastResponse = ''

    for ($attempt = 0; $attempt -le $MaxRepairAttempts; $attempt++) {
        $attemptHead = (& git -C $repoRoot rev-parse HEAD).Trim()
        $attemptGitStatus = @(Get-StatusLines -Root $repoRoot)
        $attemptPackageSection = Get-WorkPackageSection -Path $roadmapPath -TaskId $workPackage.Id
        if (-not $attemptPackageSection) { throw "Assigned package disappeared from ROADMAP.md: $($workPackage.Id)" }
        $stateText = Get-Content -LiteralPath $statePath -Raw
        $decisionsText = Get-Content -LiteralPath $decisionsPath -Raw
        $metricsText = Get-Content -LiteralPath $metricsPath -Raw
        $verificationText = Get-Content -LiteralPath $verificationPath -Raw
        $skillText = Get-Content -LiteralPath $skillPath -Raw
        $attemptName = 'cycle-{0:D2}-attempt-{1:D2}' -f $cycle, $attempt
        $schemaPath = Join-Path $runRoot "$attemptName.schema.json"
        $responsePath = Join-Path $runRoot "$attemptName.response.json"
        $logPath = Join-Path $runRoot "$attemptName.jsonl"
        $statusSchema = @{
            type = 'object'; additionalProperties = $false
            required = @('task_id', 'status', 'summary', 'evidence', 'assumptions', 'decision_conflicts', 'modified_files')
            properties = @{
                task_id = @{ type = 'string' }
                status = @{ type = 'string'; enum = @('PASS', 'FAIL', 'BLOCKED') }
                summary = @{ type = 'string' }
                evidence = @{ type = 'array'; items = @{ type = 'string' } }
                assumptions = @{ type = 'array'; items = @{ type = 'string' } }
                decision_conflicts = @{ type = 'array'; items = @{ type = 'string' } }
                modified_files = @{ type = 'array'; items = @{ type = 'string' } }
            }
        }
        $schemaJson = $statusSchema | ConvertTo-Json -Depth 12
        [System.IO.File]::WriteAllText($schemaPath, $schemaJson, [System.Text.UTF8Encoding]::new($false))
        $remainingRepairs = $MaxRepairAttempts - $attempt
        $repairContext = if ($attempt -eq 0) { 'This is the initial attempt. Do not make speculative fixes.' } else { "This is repair attempt $attempt of at most $MaxRepairAttempts. Root-cause the prior failure and make only the smallest package-scoped correction. Previous structured response: $lastResponse" }
        $prompt = @"
You are the primary GALFOLD orchestrator for one fresh execution cycle. Follow the provided GALFOLD work-cycle skill. Work only on Task ID $($workPackage.Id): $($workPackage.Title). Select no other roadmap task.

Current HEAD: $attemptHead
Current Git status (pre-existing changes must be preserved):
$($attemptGitStatus -join "`n")
Dirty workspace override was explicitly set to: $allowDirty
Repair attempts remaining after this process: $remainingRepairs
$repairContext

Boundaries: use the current native Codex provider; no provider switch, push, commit, merge, external infrastructure changes, large downloads, canonical data access, or writes outside D:\GALFOLD. Do not expose credentials. Use workspace-write sandbox only. Do not edit source/configuration outside the assigned package. Report only work actually done. If permission or capability blocks the task, return BLOCKED and the exact reason.

Persistent project context (authoritative over conversation memory):
<PROJECT_STATE.md>
$stateText
</PROJECT_STATE.md>
<ASSIGNED_ROADMAP_WORK_PACKAGE>
$attemptPackageSection
</ASSIGNED_ROADMAP_WORK_PACKAGE>
<DECISIONS.md_RELEVANT_ENTRIES>
$decisionsText
</DECISIONS.md_RELEVANT_ENTRIES>
<METRICS.md_RELEVANT_DEFINITIONS>
$metricsText
</METRICS.md_RELEVANT_DEFINITIONS>
<VERIFICATION.md_RULES>
$verificationText
</VERIFICATION.md_RULES>
<GALFOLD_WORK_CYCLE_SKILL>
$skillText
</GALFOLD_WORK_CYCLE_SKILL>

On successful verification, update only relevant authoritative memory files as the primary orchestrator, with exact evidence. Do not mark VERIFIED without actual evidence. If this is the final repair attempt and the task still fails, record BLOCKED. Return the schema-required JSON only; status PASS requires all package acceptance criteria and successful process execution.

For this INFRA-002 smoke package, this Codex process is already the one fresh process launched by Invoke-GALFOLDCycle.ps1. Do NOT invoke that runner again and do NOT launch another Codex process. Spawn `scout_summarizer` (role `scout-summarizer`) and `test_validator` (role `test-validator`) concurrently using those exact configured IDs. In EACH agent task message, include the relevant contents of all five supplied memory sources above, including the full assigned package; paths alone are insufficient. Scout must read its packet before source inspection and report architecture within 250–300 words without edits. Test Validator must run `python -m pytest -q` and a deterministic temporary synthetic pytest under `$runRoot\temporary-tests`, then clean only the temporary files it created. Do not let either agent edit authoritative memory or production source. Wait for both results, inspect Git status/diff, and include their actual reports and commands/results in the final evidence.
"@
        $cliArgs = @('exec', '--model', $CodexModel, '--config', 'approval_policy="never"', '--sandbox', 'workspace-write', '--json', '--output-schema', $schemaPath, '--output-last-message', $responsePath, '-C', $repoRoot, '-')
        $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
        $startInfo.FileName = $codexCommand.Source
        $startInfo.WorkingDirectory = $repoRoot
        $startInfo.UseShellExecute = $false
        $startInfo.CreateNoWindow = $true
        $startInfo.RedirectStandardInput = $true
        $startInfo.RedirectStandardOutput = $true
        $startInfo.RedirectStandardError = $true
        $startInfo.StandardInputEncoding = [System.Text.UTF8Encoding]::new($false)
        $startInfo.StandardOutputEncoding = [System.Text.UTF8Encoding]::new($false)
        $startInfo.StandardErrorEncoding = [System.Text.UTF8Encoding]::new($false)
        foreach ($argument in $cliArgs) { [void] $startInfo.ArgumentList.Add([string] $argument) }
        $process = [System.Diagnostics.Process]::new()
        $process.StartInfo = $startInfo
        $finished = $false
        $codexExit = 125
        $startError = $null
        try {
            if (-not $process.Start()) { throw 'Process.Start returned false.' }
        } catch {
            $startError = $_.Exception.Message
        }
        if ($startError) {
            $transcript = "Unable to start codex exec: $startError`r`n"
            [System.IO.File]::WriteAllText($logPath, $transcript, [System.Text.UTF8Encoding]::new($false))
        } else {
            $stdoutTask = $process.StandardOutput.ReadToEndAsync()
            $stderrTask = $process.StandardError.ReadToEndAsync()
            $process.StandardInput.WriteLine($prompt)
            $process.StandardInput.Close()
            $finished = $process.WaitForExit($MaxProcessSeconds * 1000)
            if (-not $finished) {
                try { $process.Kill($true) } catch { }
                $process.WaitForExit()
                $codexExit = 124
            } else {
                $codexExit = $process.ExitCode
            }
            $cliStdout = $stdoutTask.GetAwaiter().GetResult()
            $cliStderr = $stderrTask.GetAwaiter().GetResult()
            $transcript = $cliStdout + "`r`n--- STDERR ---`r`n" + $cliStderr
            if (-not $finished) { $transcript += "`r`nProcess timed out after $MaxProcessSeconds seconds and was terminated.`r`n" }
            [System.IO.File]::WriteAllText($logPath, $transcript, [System.Text.UTF8Encoding]::new($false))
        }
        $process.Dispose()
        $response = $null
        if (Test-Path -LiteralPath $responsePath -PathType Leaf) {
            $lastResponse = Get-Content -LiteralPath $responsePath -Raw
            try { $response = $lastResponse | ConvertFrom-Json } catch { $response = $null }
        }
        if ($response -and $response.task_id -eq $workPackage.Id -and $response.status -in @('PASS', 'FAIL', 'BLOCKED') -and $codexExit -eq 0) {
            $taskStatus = $response.status
        } elseif ($codexExit -ne 0) {
            $taskStatus = 'BLOCKED'
            $lastResponse = "Codex process exited $codexExit without a valid structured response; inspect $logPath. No blind repair retry was started."
        } else {
            $taskStatus = 'BLOCKED'
            $lastResponse = 'Codex process returned no valid structured response; inspect JSONL and final response artifacts. No blind repair retry was started.'
        }
        $attemptResults.Add([pscustomobject]@{
            attempt = $attempt; process_exit_code = $codexExit; status = $taskStatus
            response_file = $responsePath; transcript_file = $logPath; summary = if ($response) { $response.summary } else { $lastResponse }
            evidence = if ($response) { @($response.evidence) } else { @() }
        })

        if ($taskStatus -eq 'PASS') { break }
        if ($taskStatus -eq 'BLOCKED') { break }
    }

    if ($taskStatus -ne 'PASS') {
        $overallStatus = if ($taskStatus -eq 'BLOCKED') { 'BLOCKED' } else { 'FAIL' }
        $exitCode = if ($overallStatus -eq 'BLOCKED') { 22 } else { 23 }
    }
    $gitStatusAfter = @(Get-StatusLines -Root $repoRoot)
    $diffStat = @(& git -C $repoRoot diff --stat)
    $cycleResults.Add([pscustomobject]@{
        cycle = $cycle; task_id = $workPackage.Id; title = $workPackage.Title
        status = $taskStatus; starting_head = $head; git_status_before = $gitStatus
        git_status_after = $gitStatusAfter; tracked_diff_stat_after = $diffStat
        dirty_override = $allowDirty; attempts = @($attemptResults)
    })
    if ($overallStatus -ne 'PASS') { break }
}

$final = [pscustomobject]@{
    run_id = $runId; repository = $repoRoot; codex_cli = (& $codexCommand.Source --version 2>&1 | Out-String).Trim()
    codex_model = $CodexModel
    max_cycles = $MaxCycles; max_repair_attempts = $MaxRepairAttempts
    max_process_seconds = $MaxProcessSeconds
    allow_dirty_workspace = $allowDirty; status = $overallStatus; cycles = @($cycleResults)
    created_utc = [DateTime]::UtcNow.ToString('o')
}
Write-RunStatus -Path $runStatusPath -Status $final
$reportPath = Join-Path $runRoot 'final-report.md'
$reportLines = @(
    "# GALFOLD cycle $runId",
    "",
    "- Status: **$overallStatus**",
    "- Cycles allowed: $MaxCycles",
    "- Repair attempts per package: $MaxRepairAttempts",
    "- Codex model: $CodexModel",
    "- Codex process timeout: $MaxProcessSeconds seconds",
    "- Dirty workspace override: $allowDirty",
    "- Structured status: ``$runStatusPath``",
    "",
    "## Cycle results"
)
foreach ($result in $cycleResults) {
    $reportLines += "- Cycle $($result.cycle), task ``$($result.task_id)``, status **$($result.status)**"
    if ($result.reason) { $reportLines += "  - $($result.reason)" }
    foreach ($attemptResult in $result.attempts) {
        $reportLines += "  - Attempt $($attemptResult.attempt): process exit $($attemptResult.process_exit_code), status $($attemptResult.status); response ``$($attemptResult.response_file)``; transcript ``$($attemptResult.transcript_file)``"
        if ($attemptResult.summary) { $reportLines += "  - $($attemptResult.summary)" }
    }
}
$reportLines | Set-Content -LiteralPath $reportPath -Encoding utf8
Write-Output "GALFOLD cycle status: $overallStatus"
Write-Output "Structured status: $runStatusPath"
Write-Output "Final report: $reportPath"
exit $exitCode
