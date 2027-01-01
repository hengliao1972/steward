# Windows counterpart of setup-dsh-profiles.sh: build the Steward DSH plugins and create
# isolated DeepSeek Harness homes:
#   var\dsh\rsi profile "rsi"  (RSI native decisions)
#   var\dsh\robot-1  profile "ego"   (RSI programmatic tools, from the shipped headless template by default)
#   var\dsh\world    profile "world" (World Harness, from the shipped web template)
# Everything goes through upstream launcher commands; the only installed-file hardening is the
# PTC run_code sandbox patch applied by dsh\scripts\apply-ptc-sandbox.mjs right after install.
. (Join-Path $PSScriptRoot 'steward-env.ps1')
$robotTemplate = if ($env:ROBOT_TEMPLATE) { $env:ROBOT_TEMPLATE } else { 'headless' }
$previousDshHome = $env:DSH_HOME

pnpm --dir (Join-Path $StewardRoot 'dsh') install
Assert-Exit 'pnpm install'
pnpm --dir (Join-Path $StewardRoot 'dsh') run build
Assert-Exit 'Steward DSH plugin build'

# Harden the installed run_code runtime: Node permission model + eval-scoped network guard.
node (Join-Path $StewardRoot 'dsh\scripts\apply-ptc-sandbox.mjs')
Assert-Exit 'PTC sandbox patch'
Assert-DshLauncher

function Add-StewardPlugin([string]$HomeDir, [string]$ProfileName, [string]$Bundle) {
    $env:DSH_HOME = $HomeDir
    & $DshLauncher plugin --profile $ProfileName add (Join-Path $StewardRoot "dsh\packages\$Bundle")
    Assert-Exit "adding $Bundle to $ProfileName"
}

function Initialize-Profile([string]$HomeDir, [string]$ProfileName, [string]$Template, [string]$Bundle) {
    New-Item -ItemType Directory -Force -Path $HomeDir | Out-Null
    $env:DSH_HOME = $HomeDir
    if (-not (Test-Path -LiteralPath (Join-Path $HomeDir "profiles\$ProfileName\package.json"))) {
        & $DshLauncher --profile $ProfileName --from-default-profile $Template --dump-default-config | Out-Null
        Assert-Exit "creating profile $ProfileName"
    }
    if ($ProfileName -in @('ego', 'rsi')) {
        $manifest = Get-Content -Raw (Join-Path $HomeDir "profiles/$ProfileName/package.json") | ConvertFrom-Json
        if ($manifest.dependencies.'@steward/dsh-bundle-ego' -or $manifest.dependencies.'@steward/dsh-bundle-rsi') {
            $managed = @('@steward/dsh-bundle-ego', '@steward/dsh-bundle-rsi', '@steward/dsh-bundle-rgbd-video-gen', '@steward/dsh-bundle-novelanything')
            $retired = @($managed | Where-Object { $manifest.dependencies.PSObject.Properties.Name -contains $_ })
            & $DshLauncher plugin --profile $ProfileName remove @retired
            Assert-Exit "removing obsolete bundles from $ProfileName"
        }
    }
    Add-StewardPlugin $HomeDir $ProfileName $Bundle
    Write-Output "profile $ProfileName ready in $HomeDir"
}

try {
    $robot = Join-Path $DshVar 'robot-1'
    $world = Join-Path $DshVar 'world'
    Initialize-Profile (Join-Path $DshVar 'rsi') 'rsi' 'headless' 'dsh-bundle-doro'
    Initialize-Profile $robot 'ego' $robotTemplate 'dsh-bundle-doro'
    Add-StewardPlugin $robot 'ego' 'dsh-bundle-rgbd-video-gen'
    Add-StewardPlugin $robot 'ego' 'dsh-bundle-novelanything'
    Initialize-Profile $world 'world' 'web' 'dsh-bundle-world'
    Initialize-Profile $world 'world-task' 'headless' 'dsh-bundle-world'
} finally {
    $env:DSH_HOME = $previousDshHome
}
