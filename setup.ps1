# setup.ps1 — 새 파워셸을 열 때마다 " . .\setup.ps1 " 로 불러온다 (앞의 점 필수)
Set-Location C:\Users\kimyo\Desktop\qsettle
$global:py = "C:\Users\kimyo\miniconda3\envs\qsettle\python.exe"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$OutputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$PSDefaultParameterValues['Out-File:Encoding'] = 'utf8'
Write-Host ("py       : " + $(if (Test-Path $py) {"확인"} else {"★경로없음"}))
Write-Host ("IonQ 키  : " + $(if ($env:IONQ_API_KEY) {"있음"} else {"★없음 — setx IONQ_API_KEY ""키"" 후 새 창"}))
Write-Host ("폴더     : " + (Get-Location))
