# Pixi runs the native C++ build during installation. Keep the compiler and
# SDK paths available to later steps, including any editable reinstall.
$ErrorActionPreference = 'Stop'
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Visual Studio with the x64 C++ tools is required.' }

& "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
Get-Command cl.exe -ErrorAction Stop
foreach ($name in 'PATH', 'INCLUDE', 'LIB', 'LIBPATH') {
    $value = [Environment]::GetEnvironmentVariable($name)
    if (!$value) { throw "Visual Studio did not set $name." }
    "$name=$value" >> $env:GITHUB_ENV
}
