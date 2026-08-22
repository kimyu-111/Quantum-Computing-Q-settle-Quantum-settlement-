#requires -Version 5.1
# ============================================================================
# run_pasqal_0822.ps1 — 8/22 파스칼 실기 단계별 실행
#
#   잔여 200샷. 정확히 100+100 이라 재시도가 없다.
#   그래서 0~3 단계는 전부 0샷이고, 4 단계에서만 샷을 쓴다.
#
#   사용법 (qsettle 폴더에서)
#     .\run_pasqal_0822.ps1 -Step 0     사전 점검      (0샷, 접속 없음)
#     .\run_pasqal_0822.ps1 -Step 1     오프라인 배치   (0샷, 접속 없음)
#     .\run_pasqal_0822.ps1 -Step 2     에뮬 통제쌍     (0샷 예상)
#     .\run_pasqal_0822.ps1 -Step 3     에뮬 A·C 거부   (0샷 예상)
#     .\run_pasqal_0822.ps1 -Step 4     실기 100+100    (200샷, 확인 입력 필요)
#     .\run_pasqal_0822.ps1 -Step 5     결과 회수·채점
#
#   주의
#     · 창을 닫으면 자식 프로세스가 죽는다. 4단계 중에는 창을 닫지 말 것
#     · VS Code 터미널을 클릭하면 출력이 일시정지된다 (Enter 로 해제)
#     · 각 단계 로그는 logs\ 에 남는다
# ============================================================================
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("0", "1", "2", "3", "4", "5")]
    [string]$Step
)

$ErrorActionPreference = "Stop"

# ── 설정 ────────────────────────────────────────────────────────────────────
#   아래 두 경로는 저희 PC 기준입니다. 재현 시 이 두 줄만 바꾸면 됩니다.
$py        = "C:\Users\kimyo\miniconda3\envs\qsettle\python.exe"
$root      = "C:\Users\kimyo\Desktop\qsettle"
$stamp     = "20260822"
$remaining = 200          # 콘솔에서 확인한 실제 잔여 샷
$shotsEach = 100          # 조건당 샷

$env:PYTHONUTF8       = "1"
$env:PYTHONIOENCODING = "utf-8"
# 파이썬이 UTF-8 로 내보내도 콘솔이 CP949 로 읽으면 한글이 깨진다.
# 창마다 한 번 바꿔야 한다 (스크립트가 끝나도 그 창에는 남는다).
try {
    chcp 65001 | Out-Null
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $OutputEncoding = [System.Text.Encoding]::UTF8
} catch {
    Write-Host "출력 인코딩을 UTF-8 로 바꾸지 못했다. 한글이 깨져 보일 수 있다." -ForegroundColor Yellow
}

$outEmuPair = "pasqal_${stamp}_emu_pair.json"
$outEmuAC   = "pasqal_${stamp}_emu_AC.json"
$outQpuPair = "pasqal_${stamp}_qpu_pair.json"
# ★ cloud1_fetch 출력과 score_pair 출력의 이름이 겹치면 서로 덮어쓴다 (함정 6)
$outFetched = "pasqal_${stamp}_qpu_fetched.json"
$outScored  = "pasqal_${stamp}_qpu_scored.json"

Set-Location $root
if (-not (Test-Path "logs"))   { New-Item -ItemType Directory "logs"   | Out-Null }
if (-not (Test-Path "backup")) { New-Item -ItemType Directory "backup" | Out-Null }
$log = "logs\pasqal_${stamp}_step${Step}.log"

# ── 도우미 ──────────────────────────────────────────────────────────────────
function Write-Head($text) {
    Write-Host ""
    Write-Host ("=" * 76) -ForegroundColor Cyan
    Write-Host $text -ForegroundColor Cyan
    Write-Host ("=" * 76) -ForegroundColor Cyan
}

function Test-Need($path, $label) {
    if (Test-Path $path) {
        Write-Host ("  [있음] {0,-34} {1}" -f $path, $label)
        return $true
    }
    Write-Host ("  [없음] {0,-34} {1}" -f $path, $label) -ForegroundColor Red
    return $false
}

function Backup-Result($path) {
    if (Test-Path $path) {
        $t = Get-Date -Format "HHmmss"
        $b = Join-Path "backup" ((Split-Path $path -Leaf) + ".$t.bak")
        Copy-Item $path $b -Force
        Write-Host "  백업 완료: $b" -ForegroundColor Green
    }
}

function Invoke-Py($argList) {
    Write-Host ""
    Write-Host ("실행: " + ($argList -join " ")) -ForegroundColor Yellow
    Write-Host ""
    # 파이썬이 stderr 로 경고만 내도 Stop 정책이면 NativeCommandError 로 죽는다.
    # 이 구간만 Continue 로 낮춘다. 실패 판정은 종료 코드로만 한다.
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    # Tee-Object 의 -Encoding 은 PowerShell 6+ 전용이다 (5.1 에는 없다).
    # -Variable 로 받아서 Out-File 로 저장한다 — 실시간 출력은 그대로 유지된다.
    # pulser_pasqal 의 DeprecationWarning 이 stderr 로 나와 매번 빨간 에러로 보인다.
    # 그 종류만 끈다. 진짜 오류는 여전히 stderr 로 나온다.
    $full = @("-W", "ignore::DeprecationWarning") + $argList
    & $py @full 2>&1 | Tee-Object -Variable captured
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prevEAP
    if ($captured) { $captured | Out-File -FilePath $log -Encoding utf8 }
    if ($code -ne 0) {
        Write-Host ""
        Write-Host "종료 코드 $code — 위 메시지를 확인할 것" -ForegroundColor Red
        exit $code
    }
}

# ── 0단계 · 사전 점검 (접속 없음) ───────────────────────────────────────────
if ($Step -eq "0") {
    Write-Head "0단계 · 사전 점검 — 샷을 쓰지 않는다"
    $ok = $true

    Write-Host "`n[파이썬]"
    if (Test-Path $py) {
        Write-Host "  [있음] $py"
        & $py -c "import sys; print('  버전:', sys.version.split()[0])"
    } else {
        Write-Host "  [없음] $py" -ForegroundColor Red
        $ok = $false
    }

    Write-Host "`n[필수 파일]"
    $ok = (Test-Need "cloud1_pasqal.py"      "발사 스크립트")       -and $ok
    $ok = (Test-Need "cloud1_fetch.py"       "결과 회수")           -and $ok
    $ok = (Test-Need "score_pair.py"         "통제쌍 채점")         -and $ok
    $ok = (Test-Need "shock_friendly.json"   "친화 인스턴스")       -and $ok
    $ok = (Test-Need "shock_unfriendly.json" "비친화 인스턴스")     -and $ok
    $ok = (Test-Need "qs_core.py"            "QUBO 생성")           -and $ok
    $ok = (Test-Need "qs_bridge.py"          "규약 변환·게이지")    -and $ok

    Write-Host "`n[패치 반영 여부]"
    if (Test-Path "cloud1_pasqal.py") {
        # -Encoding UTF8 을 안 주면 PS 5.1 이 CP949 로 읽어 한글 표지를 못 찾는다.
        # 표지 자체도 ASCII 로만 고른다 (인코딩과 무관하게 매칭되도록).
        $src  = Get-Content "cloud1_pasqal.py" -Raw -Encoding UTF8
        $need = @("FRIENDLY", "--remaining", "gauge_flip", "zero = [s for s in args.stages")
        $miss = @($need | Where-Object { $src -notmatch [regex]::Escape($_) })
        if ($miss.Count -eq 0) {
            Write-Host "  [반영] FRIENDLY · --remaining · gauge_flip · 0샷 게이트 확인" -ForegroundColor Green
        } else {
            Write-Host "  [미반영] 패치본으로 교체할 것. 없는 표지: $($miss -join ', ')" -ForegroundColor Red
            $ok = $false
        }
    }

    Write-Host "`n[자격증명 환경변수]"
    foreach ($v in @("PASQAL_USER", "PASQAL_PASS", "PASQAL_PROJECT")) {
        $val = [Environment]::GetEnvironmentVariable($v)
        if ([string]::IsNullOrWhiteSpace($val)) {
            Write-Host ("  [없음] {0}" -f $v) -ForegroundColor Red
            $ok = $false
        } elseif ($v -eq "PASQAL_PROJECT") {
            if ($val -match "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$") {
                Write-Host ("  [있음] {0} = {1}  (UUID 36자 정상)" -f $v, $val) -ForegroundColor Green
            } else {
                Write-Host ("  [형식오류] {0} = '{1}' — 콘솔 복사 아이콘으로 36자 전체를 가져올 것" -f $v, $val) -ForegroundColor Red
                $ok = $false
            }
        } else {
            Write-Host ("  [있음] {0} (길이 {1})" -f $v, $val.Length)
        }
    }

    Write-Host "`n[pulser 설치]"
    & $py -c "import pulser, pulser_pasqal; print('  pulser', pulser.__version__)"
    if ($LASTEXITCODE -ne 0) { $ok = $false }

    Write-Host "`n[결과 파일 충돌]"
    foreach ($f in @($outEmuPair, $outEmuAC, $outQpuPair)) {
        if (Test-Path $f) {
            Write-Host "  [충돌] $f 가 이미 있다 — 게이트가 실행을 막는다. 옮기거나 지울 것" -ForegroundColor Red
            $ok = $false
        } else {
            Write-Host "  [없음] $f  (정상)"
        }
    }

    Write-Head $(if ($ok) { "점검 통과 — 1단계로 진행" } else { "★점검 실패 — 위 빨간 줄을 먼저 해결" })
    if (-not $ok) { exit 1 }
    exit 0
}

# ── 1단계 · 오프라인 배치 점검 ──────────────────────────────────────────────
if ($Step -eq "1") {
    Write-Head "1단계 · 오프라인 배치 점검 — 0샷, 접속 없음"
    Write-Host "확인할 것: 두 줄 모두 '정답지 -2.5 일치' 가 떠야 한다."
    Invoke-Py @("-X", "utf8", "-u", ".\cloud1_pasqal.py", "--offline",
                "--stages", "FRIENDLY", "UNFRIENDLY")
    Write-Head "1단계 끝 — 정답지 두 줄 확인했으면 2단계로"
    exit 0
}

# ── 2단계 · 에뮬 통제쌍 ─────────────────────────────────────────────────────
if ($Step -eq "2") {
    Write-Head "2단계 · 에뮬 통제쌍 (MPS) — 실기 판정의 근거를 만든다"
    Write-Host "에뮬이 샷 예산을 먹는지는 미확인이다."
    Write-Host "실행 직전과 직후에 콘솔 잔여 샷을 반드시 눈으로 확인할 것."
    Write-Host ""
    $before = Read-Host "지금 콘솔에 표시된 잔여 샷을 입력 (확인만, 계속하려면 Enter)"
    if ($before) { Write-Host "  기록: 실행 전 잔여 $before" }

    Invoke-Py @("-X", "utf8", "-u", ".\cloud1_pasqal.py", "--target", "emu",
                "--stages", "FRIENDLY", "UNFRIENDLY", "--emu", "MPS", "--wait",
                "--emu-shots", "2000", "--out", $outEmuPair)
    Backup-Result $outEmuPair

    Write-Head "2단계 채점 — 효과 크기와 검정력"
    Invoke-Py @("-X", "utf8", "-u", ".\score_pair.py", "--in", $outEmuPair)

    Write-Host ""
    Write-Host "판정이 '진행 가능' 이면 3단계, '중단 권고' 면 여기서 멈추고 상의할 것." -ForegroundColor Yellow
    Write-Host "실행 후 콘솔 잔여 샷도 다시 확인할 것 (에뮬이 먹었는지)." -ForegroundColor Yellow
    exit 0
}

# ── 3단계 · 에뮬 A·C 거부 기록 ──────────────────────────────────────────────
if ($Step -eq "3") {
    Write-Head "3단계 · A·C 거부 기록 복구 (에뮬) — 0샷"
    Write-Host "8/15 결과가 8/16 SHOCK 실행에 덮여 분실된 것을 되살린다."
    Write-Host "QPU 로 보내지 않는다 — submit() 이 runs=max(shots,1) 로 올리기 때문."
    Invoke-Py @("-X", "utf8", "-u", ".\cloud1_pasqal.py", "--target", "emu",
                "--stages", "A", "C", "--out", $outEmuAC)
    Backup-Result $outEmuAC
    Write-Head "3단계 끝 — A·C 판정을 기록했다"
    exit 0
}

# ── 4단계 · 실기 100+100 ────────────────────────────────────────────────────
if ($Step -eq "4") {
    Write-Head "4단계 · 실기 $shotsEach + $shotsEach = $($shotsEach*2)샷"

    if (-not (Test-Path $outEmuPair)) {
        Write-Host "★2단계 결과($outEmuPair)가 없다. 에뮬 없이 실기로 가지 말 것" -ForegroundColor Red
        exit 1
    }
    Write-Host "잔여 $remaining 샷 전부를 쓴다. 재시도가 없다." -ForegroundColor Red
    Write-Host "확인할 것:"
    Write-Host "  · 2단계 판정이 '진행 가능' 이었나"
    Write-Host "  · 사전선언 문서를 먼저 고정했나 (에뮬 값을 본 뒤에 예측을 바꾸면 사후 역산이다)"
    Write-Host "  · 대기열이 비어 있나"
    Write-Host ""
    $ans = Read-Host "그렇다면 SHOOT 200 을 그대로 입력"
    if ($ans -ne "SHOOT 200") {
        Write-Host "입력이 다르다. 중단한다." -ForegroundColor Yellow
        exit 1
    }

    Invoke-Py @("-X", "utf8", "-u", ".\cloud1_pasqal.py", "--target", "qpu",
                "--stages", "FRIENDLY", "UNFRIENDLY", "--live", "--wait",
                "--confirm-shots", "$($shotsEach*2)", "--remaining", "$remaining",
                "--out", $outQpuPair)
    Backup-Result $outQpuPair

    Write-Head "4단계 끝 — 결과 파일과 백업을 즉시 확인할 것"
    Write-Host "제출·완료 시각을 따로 적어둘 것 (심사평 5번의 샷 시간 실측 근거)." -ForegroundColor Yellow
    Write-Host "다음: .\run_pasqal_0822.ps1 -Step 5"
    exit 0
}

# ── 5단계 · 회수·채점 ───────────────────────────────────────────────────────
if ($Step -eq "5") {
    Write-Head "5단계 · 결과 회수·채점 — 조회는 크레딧을 쓰지 않는다"
    if (-not (Test-Path $outQpuPair)) {
        Write-Host "★$outQpuPair 가 없다. 4단계를 먼저 할 것" -ForegroundColor Red
        exit 1
    }
    Invoke-Py @("-X", "utf8", "-u", ".\cloud1_fetch.py", "--in", $outQpuPair,
                "--out", $outFetched)
    Backup-Result $outFetched

    Write-Head "실기 채점"
    Invoke-Py @("-X", "utf8", "-u", ".\score_pair.py", "--in", $outQpuPair,
                "--counts-from", $outFetched, "--out", $outScored,
                "--emu-ref", "pasqal_${stamp}_emu_pair_scored.json")
    Write-Head "5단계 끝"
    exit 0
}
