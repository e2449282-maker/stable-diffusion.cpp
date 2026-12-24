param(
    [string]$BuildDirectory = "build-qwen-vulkan",
    [ValidateRange(1, 64)][int]$Jobs = 3,
    [switch]$CheckDevice
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "../..")).Path
if (-not (Test-Path -LiteralPath (Join-Path $Root "ggml/CMakeLists.txt"))) {
    throw "Initialize the pinned backend with git submodule update --init ggml."
}
foreach ($tool in 'cl.exe', 'cmake', 'ninja', 'glslc') {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Missing $tool. Use an x64 Developer PowerShell with Vulkan SDK on PATH."
    }
}
cmake -S $Root -B $BuildDirectory -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS=/bigobj /EHsc" -DSD_VULKAN=ON -DSD_WEBP=OFF -DSD_WEBM=OFF -DGGML_NATIVE=OFF
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cmake --build $BuildDirectory --target sd-cli --parallel $Jobs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($CheckDevice) {
    $cli = Join-Path $BuildDirectory 'bin/sd-cli.exe'
    $devices = & $cli --list-devices 2>&1
    $devices | Write-Output
    if ($LASTEXITCODE -ne 0 -or -not ($devices -match 'Vulkan[0-9]+')) {
        throw "No Vulkan device reported by the source build."
    }
}
