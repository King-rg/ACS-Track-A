# Optional, elevated companion experiment. Use Intel's unmodified MLC 3.13 Windows directory.
param([Parameter(Mandatory)][string]$MlcDirectory,
      [Parameter(Mandatory)][string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
$exe = Join-Path (Resolve-Path -LiteralPath $MlcDirectory) 'mlc.exe'
$driver = Join-Path (Split-Path -Parent $exe) 'mlcdrv.sys'
if ((Get-FileHash -LiteralPath $exe).Hash -ne '8D5622BE464C956E161ED9546BF060FE9FF118FEBA082675C160A49358AC280F' -or
    (Get-FileHash -LiteralPath $driver).Hash -ne '9E2F4584F4CFABCD36E20F08C0E6DE080F4D8A7E4702967172B6B73FF0DF41D8') {
    throw 'Expected the binaries from the Intel MLC 3.13 distribution.'
}
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$admin = ([Security.Principal.WindowsPrincipal]$identity).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { throw 'The driver-controlled experiment requires an elevated process.' }
if (Test-Path -LiteralPath $OutputDirectory) { throw 'Select a new output directory for each MLC run.' }
$target = (New-Item -Path $OutputDirectory -ItemType Directory -ErrorAction Stop).FullName
$rows = @()
$started = [DateTimeOffset]::UtcNow
Push-Location (Split-Path -Parent $exe)
try {
    foreach ($rep in 1..4) {
        $sizes = @(16,4096,65536)
        for ($i=0; $i -lt 3; $i++) {
            $size = $sizes[($i+$rep-1)%3]
            $modes = if (($rep+[array]::IndexOf($sizes,$size))%2 -eq 0) { @('-e','-e0') } else { @('-e0','-e') }
            foreach ($mode in $modes) {
                $argList = @('--idle_latency','-c0',"-b$size",'-l64','-t1',$mode,'-v')
                $logName = "r$rep-$size$mode.txt"
                $when = [DateTimeOffset]::UtcNow.ToString('o')
                $ErrorActionPreference = 'Continue'
                $lines = & $exe @argList 2>&1
                $code = $LASTEXITCODE
                $ErrorActionPreference = 'Stop'
                $message = $lines -join [Environment]::NewLine
                [IO.File]::WriteAllText((Join-Path $target $logName), $message)
                if ($mode -eq '-e0' -and $message -match '(?i)driver not open|leaves the hardware prefetchers as they are') {
                    throw "Driver control was ineffective in $logName. Exclude this run from a prefetch on/off comparison."
                }
                if ($code -ne 0 -or $message -match '(?im)(failed|cannot|unable|could not|can.t|not permitted|access is denied|driver.*blocked|driver.*error|switching to random|falling back)') {
                    throw "MLC reported a failure or fallback during $logName. Inspect the saved transcript."
                }
                $timing = [regex]::Match($message, 'Each iteration took\s+([\d.]+) base frequency clocks\s*\(\s*([\d.]+)\s*ns\)')
                if (-not $timing.Success) { throw "No latency measurement in $logName" }
                $rows += [pscustomobject]@{rep=$rep;kib=$size;mode=$mode;cpu=0;stride=64;seconds=1;utc=$when;clocks=$timing.Groups[1].Value;ns_load=$timing.Groups[2].Value;log=$logName}
                $rows | Export-Csv -NoTypeInformation -Path (Join-Path $target 'measurements.csv') -Encoding UTF8
            }
        }
    }
    [IO.File]::WriteAllText((Join-Path $target 'COMPLETE'),"24 MLC measurements")
} catch {
    [IO.File]::WriteAllText((Join-Path $target 'failure.txt'),$_.Exception.Message)
    throw
} finally {
    Pop-Location
    [pscustomobject]@{started_utc=$started.ToString('o');ended_utc=[DateTimeOffset]::UtcNow.ToString('o');
        elevated=$admin;version='3.13';archive_sha256='A8537E8FF3FAD626D75A383FABC224CCC4CC98A0111C9989F7FB26B639F12019';
        control='-e preserves the as-found setting; -e0 requests driver control during idle latency. No independent register readback.'} |
        ConvertTo-Json | Set-Content -Encoding UTF8 -LiteralPath (Join-Path $target 'metadata.json')
}
