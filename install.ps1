# Installs the pythia command for this user on Windows, in PowerShell:
#   irm https://raw.githubusercontent.com/PythiaLearning/pythia/main/install.ps1 | iex
# It takes the latest release from GitHub, checks it against the digest GitHub publishes, puts one file in
# %LOCALAPPDATA%\Pythia\bin and adds that folder to this user's PATH. No administrator rights are asked for.
& {
  $ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'; $repo = 'PythiaLearning/pythia'
  [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
  $r = Invoke-RestMethod "https://api.github.com/repos/$repo/releases/latest" -Headers @{ 'User-Agent' = 'pythia-install' }; $tag = $r.tag_name
  $name = "pythia-$tag-x86_64-pc-windows-msvc"; $a = $r.assets | Where-Object { $_.name -eq "$name.zip" }
  if (-not $a) { Write-Host "pythia: $tag has no file for Windows yet."; return }
  Write-Host "Pythia $tag for Windows, $([math]::Round($a.size / 1MB)) MB"
  $tmp = Join-Path ([IO.Path]::GetTempPath()) ("pythia-" + [guid]::NewGuid()); New-Item -ItemType Directory $tmp | Out-Null
  try {
    $zip = Join-Path $tmp "$name.zip"; Invoke-WebRequest $a.browser_download_url -OutFile $zip -UseBasicParsing
    if ($a.digest -and ('sha256:' + (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()) -ne $a.digest) { Write-Host 'pythia: the file does not match what GitHub published. Nothing was installed.'; return }
    Expand-Archive $zip $tmp; $bin = if ($env:PYTHIA_BIN) { $env:PYTHIA_BIN } else { Join-Path $env:LOCALAPPDATA 'Pythia\bin' }; New-Item -ItemType Directory -Force $bin | Out-Null; $exe = Join-Path $bin 'pythia.exe'
    # a program that is running cannot be written over, but it can be moved aside
    if (Test-Path $exe) { Remove-Item "$exe.old" -Force -ErrorAction SilentlyContinue; Rename-Item $exe 'pythia.exe.old' -Force }
    Copy-Item (Join-Path $tmp "$name\pythia.exe") $exe -Force; Remove-Item "$exe.old" -Force -ErrorAction SilentlyContinue
    $p = [Environment]::GetEnvironmentVariable('Path', 'User'); if (($p -split ';') -notcontains $bin) { [Environment]::SetEnvironmentVariable('Path', (($p.TrimEnd(';') + ';' + $bin).TrimStart(';')), 'User') }
    if (($env:Path -split ';') -notcontains $bin) { $env:Path += ";$bin" }
    Write-Host "Installed in $exe"; Write-Host 'Type: pythia'
  } finally { Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue }
}
