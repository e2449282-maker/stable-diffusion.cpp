param(
    [string]$BuildDirectory = "build-qwen-vulkan"
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "../..")).Path
if (-not (Test-Path -LiteralPath (Join-Path $Root "ggml/CMakeLists.txt"))) {
    throw "Initialize the pinned submodules with git submodule update --init --recursive."
}
cmake -S $Root -B $BuildDirectory -DSD_VULKAN=ON
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cmake --build $BuildDirectory --config Release --parallel
exit $LASTEXITCODE
