# run_all.ps1 — 밤샘 실행 (던져놓고 자면 됨)
#
# 쓰는 법:
#   conda activate qsettle
#   Set-ExecutionPolicy -Scope Process -Bypass
#   .\run_all.ps1
#
# 아침에 DONE.txt 하나만 보면 상태를 다 알 수 있다.
#
# ── 이 판에서 고친 것 ───────────────────────────────────────────────────────
#  1) 시작할 때 이전 JSON·로그를 지운다.
#     안 지우면 이번 실행이 실패해도 옛 파일이 남아 '생성됨'으로 찍힌다(거짓 성공).
#  2) 각 python 실행의 종료코드를 기록한다. 0 이면 정상, 아니면 오류.
#  3) 잠자기 방지를 powercfg 설정 변경에서 SetThreadExecutionState 로 바꿨다.
#     설정을 아예 건드리지 않으므로 되돌릴 것이 없고,
#     스크립트가 중간에 죽어도 원래 상태가 그대로 남는다.
#     (이전 판은 원래 값을 저장만 하고 쓰지 않아, 끝나면 무조건 30분이 됐다)

$ErrorActionPreference = "Continue"
$CSV = "합성데이터_은행거래_202606.csv"

# ── 한글 깨짐 방지 ──────────────────────────────────────────────────────────
# 파이썬이 UTF-8 로 내보내는데 콘솔이 cp949 로 읽으면 깨진다. 둘을 맞춘다.
# (이전 판은 PYTHONIOENCODING 만 바꿔서 오히려 어긋났다)
try { chcp 65001 | Out-Null } catch {}
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

# ── 사전 점검 ───────────────────────────────────────────────────────────────
$need = @("qs_probe2_v3.py", "qs_core.py", "qs_classical.py",
          "qs_ionq.py", "qs_data.py", $CSV)
$missing = $need | Where-Object { -not (Test-Path $_) }
if ($missing) {
    Write-Host "[중단] 파일이 없다: $($missing -join ', ')" -ForegroundColor Red
    Write-Host "       run_all.ps1 을 qs_probe2_v3.py 와 같은 폴더에 두었는지 확인." -ForegroundColor Red
    exit 1
}
$pyPath = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $pyPath) {
    Write-Host "[중단] python 을 찾을 수 없다. conda activate qsettle 했는지 확인." -ForegroundColor Red
    exit 1
}
Write-Host "[점검] 파일 6개 확인 / python = $pyPath" -ForegroundColor Green

# ── 버전 확인 — 파일을 '읽어서' 본다 (import 하지 않는다) ─────────────────
#   import 방식은 numpy/scipy 가 없는 환경에서 실패하고, 그걸 '옛 파일'로
#   오진한다. 실제로 base 환경 python 이 잡혀 그 사고가 났다.
$verMatch = Select-String -Path "qs_probe2_v3.py" -Pattern '__version__\s*=\s*"([^"]+)"' |
            Select-Object -First 1
if (-not $verMatch) {
    Write-Host "[중단] qs_probe2_v3.py 안에 __version__ 이 없다 = 옛 파일이다." -ForegroundColor Red
    Write-Host "       새 파일을 받아 덮어쓴 뒤 다시 실행하라." -ForegroundColor Red
    exit 1
}
$ver = $verMatch.Matches[0].Groups[1].Value
Write-Host "[점검] qs_probe2_v3 버전 = $ver" -ForegroundColor Green
if ($ver -lt "v3.4") {
    Write-Host "[경고] v3.4 미만 — ARPACK 방어와 난이도 통제가 없다." -ForegroundColor Yellow
}

# ── 파이썬 환경 확인 — 필요한 패키지가 실제로 있는지 ────────────────────────
#   base 환경이 잡히면 numpy 부터 없어서 실행이 통째로 실패한다.
$depOut = & python -c "import numpy,scipy,pandas,sys;print(sys.prefix)" 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "[중단] 이 python 으로는 numpy/scipy/pandas 를 못 불러온다." -ForegroundColor Red
    Write-Host "       잡힌 python : $pyPath" -ForegroundColor Red
    Write-Host "       오류        : $depOut" -ForegroundColor Red
    Write-Host "       conda activate qsettle 을 하고 다시 실행하라." -ForegroundColor Red
    Write-Host "       그래도 base 가 잡히면 아래처럼 전체 경로를 직접 쓰면 된다:" -ForegroundColor Yellow
    Write-Host '       $env:PATH = "C:\Users\kimyo\miniconda3\envs\qsettle;" + $env:PATH' -ForegroundColor Yellow
    exit 1
}
Write-Host "[점검] 패키지 확인 완료 / 환경 = $depOut" -ForegroundColor Green

# ── (1) 이전 결과 삭제 — 거짓 성공 방지 ─────────────────────────────────────
Remove-Item "DONE.txt", "probe2_v3_q1.json", "probe2_v3_feas.json",
            "log_q1.txt", "log_feas.txt" -ErrorAction SilentlyContinue
Write-Host "[정리] 이전 결과 삭제 완료" -ForegroundColor Green

# ── (3) 잠자기 방지 — 설정을 바꾸지 않는 방식 ───────────────────────────────
# ES_CONTINUOUS(0x80000000) | ES_SYSTEM_REQUIRED(0x00000001)
# 이 프로세스가 살아 있는 동안만 시스템이 안 잔다. 화면은 꺼져도 된다.
$awake = $false
try {
    if (-not ("QrcPwr" -as [type])) {
        Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class QrcPwr {
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@
    }
    # ES_CONTINUOUS(0x80000000) | ES_SYSTEM_REQUIRED(0x00000001)
    $rc = [QrcPwr]::SetThreadExecutionState(2147483649)
    if ($rc -ne 0) {
        $awake = $true
        Write-Host "[전원] 잠자기 방지 켬 (설정은 건드리지 않음)" -ForegroundColor Cyan
    } else {
        Write-Host "[전원] SetThreadExecutionState 가 0 을 반환 — 수동 설정 권장" -ForegroundColor Yellow
    }
} catch {
    Write-Host "[전원] 잠자기 방지 실패: $($_.Exception.Message)" -ForegroundColor Yellow
    Write-Host "       설정 > 전원 > '절전 안 함' 으로 직접 바꾸고 다시 돌려라" -ForegroundColor Yellow
}

$t0 = Get-Date
Write-Host "[시작] $t0`n" -ForegroundColor Cyan

# ── Q1 — 크기 효과. 모든 크기에 같은 걸음 사다리 ────────────────────────────
Write-Host "[1/2] Q1 (fixed_steps) 시작 — 이게 제일 중요하다" -ForegroundColor Yellow
$t1 = Get-Date
python qs_probe2_v3.py --csv $CSV `
    --mode fixed_steps --ladder 6 8 10 12 14 --max-qubits 16 `
    --steps-points 6 --trials 30 --hardness-target 0.3 --gap-coarse 8 `
    --out probe2_v3_q1.json 2>&1 | Tee-Object -FilePath log_q1.txt
$q1Exit = $LASTEXITCODE
$d1 = (Get-Date) - $t1
Write-Host "[1/2] 종료 — $([int]$d1.TotalMinutes)분 / 종료코드 $q1Exit`n" -ForegroundColor Yellow

# ── 실행 가능성 — 큰 것까지, 시간으로 자름 ──────────────────────────────────
# Q1 이 실패해도 이건 돌린다. 둘은 서로 독립이다.
Write-Host "[2/2] 실행 가능성 (time_budget) 시작" -ForegroundColor Yellow
$t2 = Get-Date
python qs_probe2_v3.py --csv $CSV `
    --mode time_budget --ladder 8 10 12 14 16 --max-qubits 20 `
    --time-budget 300 --trials 30 --hardness-target 0.3 --no-gap `
    --out probe2_v3_feas.json 2>&1 | Tee-Object -FilePath log_feas.txt
$feasExit = $LASTEXITCODE
$d2 = (Get-Date) - $t2
Write-Host "[2/2] 종료 — $([int]$d2.TotalMinutes)분 / 종료코드 $feasExit`n" -ForegroundColor Yellow

# ── 마무리 ──────────────────────────────────────────────────────────────────
$total = (Get-Date) - $t0
$q1Json   = if (Test-Path 'probe2_v3_q1.json')   { '생성됨' } else { '없음!' }
$feasJson = if (Test-Path 'probe2_v3_feas.json') { '생성됨' } else { '없음!' }
$q1Ver    = if ($q1Exit   -eq 0) { '정상 종료' } else { '실행 오류' }
$feasVer  = if ($feasExit -eq 0) { '정상 종료' } else { '실행 오류' }

$summary = @"
시작 : $t0
종료 : $(Get-Date)
전체 : $([int]$total.TotalMinutes)분

Q1   : $([int]$d1.TotalMinutes)분
       종료코드 : $q1Exit  ($q1Ver)
       JSON     : probe2_v3_q1.json  $q1Json

feas : $([int]$d2.TotalMinutes)분
       종료코드 : $feasExit  ($feasVer)
       JSON     : probe2_v3_feas.json  $feasJson

※ 종료코드 0 = 파이썬이 정상 종료. 0 이 아니면 log_*.txt 끝부분을 볼 것.
※ 이번 실행 시작 시 이전 JSON 을 지웠으므로 '생성됨' 은 이번 실행 결과다.
"@
$summary = "코드 버전 : $ver`n" + $summary
$summary | Out-File -FilePath "DONE.txt" -Encoding utf8
Write-Host $summary -ForegroundColor Green

# 잠자기 방지 해제 (ES_CONTINUOUS 만 남겨 원상복구)
if ($awake) {
    $null = [QrcPwr]::SetThreadExecutionState(2147483648)   # ES_CONTINUOUS 만
    Write-Host "[전원] 잠자기 방지 끔" -ForegroundColor Cyan
}