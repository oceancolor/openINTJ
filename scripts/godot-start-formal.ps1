# Start Godot editor with MCP Toolkit for formal-gate testing.
# Requires: Godot 4.2+ (GDScript). Default: D:\Godot_v4.7\Godot_v4.7-stable_win64.exe
param(
  [string]$GodotExe = $(
    if (Test-Path "D:\Godot_v4.7\Godot_v4.7-stable_win64.exe") {
      "D:\Godot_v4.7\Godot_v4.7-stable_win64.exe"
    } elseif (Test-Path "D:\Godot_v4.4\Godot_v4.4-stable_win64.exe") {
      "D:\Godot_v4.4\Godot_v4.4-stable_win64.exe"
    } else { $env:GODOT_PATH }
  ),
  [string]$ProjectDir = (Join-Path $PSScriptRoot "godot-formal-project")
)

$ErrorActionPreference = "Stop"
if (-not $GodotExe -or -not (Test-Path $GodotExe)) {
  throw "Godot executable not found. Set -GodotExe or GODOT_PATH."
}
if (-not (Test-Path (Join-Path $ProjectDir "project.godot"))) {
  throw "Missing project at $ProjectDir"
}
$addon = Join-Path $ProjectDir "addons\godot_mcp_toolkit\plugin.cfg"
if (-not (Test-Path $addon)) {
  $src = Join-Path $PSScriptRoot "_godot-mcp-toolkit\addons\godot_mcp_toolkit"
  if (-not (Test-Path $src)) {
    Write-Host "Cloning NPGameDev/godot-mcp-toolkit ..."
    git clone --depth 1 https://github.com/NPGameDev/godot-mcp-toolkit.git (Join-Path $PSScriptRoot "_godot-mcp-toolkit")
  }
  New-Item -ItemType Directory -Force -Path (Join-Path $ProjectDir "addons") | Out-Null
  Copy-Item $src (Join-Path $ProjectDir "addons\godot_mcp_toolkit") -Recurse -Force
}

Write-Host "Launching Godot editor: $GodotExe"
Write-Host "Project: $ProjectDir"
Write-Host "Expect Output: [MCPServer] listening on 127.0.0.1:6550"
Start-Process -FilePath $GodotExe -ArgumentList @("--editor", "--path", $ProjectDir)
Write-Host "Waiting up to 45s for :6550 ..."
$ready = $false
for ($i = 0; $i -lt 45; $i++) {
  Start-Sleep -Seconds 1
  $listen = netstat -ano | Select-String ":6550\s+.*LISTENING"
  if ($listen) {
    Write-Host "READY after ${i}s — $listen"
    $ready = $true
    break
  }
}
if (-not $ready) {
  Write-Warning "Port 6550 not listening yet. Enable plugin in Project Settings → Plugins if needed, then re-check."
} else {
  Write-Host "Next:"
  Write-Host '  $env:OPENINTJ_FORMAL_GATES=1; $env:OPENINTJ_GODOT_MCP=1'
  Write-Host "  cd F:\openINTJ\ts\apps\cli; npx vitest run __tests__/godot-mcp.formal.harness.spec.ts"
}
