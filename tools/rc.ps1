<#
.SYNOPSIS
    本地管理 AMD Radeon Cloud 实例的小工具（Windows）。

.DESCRIPTION
    把 rcc 的几个命令包一层，解决三个真实痛点：
      1. 本机 `rcc` 很可能指向别的程序（Anaconda 里的 R 编译器也叫 rcc.exe）——
         脚本会挑出 Python 的 Scripts 目录里那个，找不到就明确报错。
      2. 忘了销毁实例 = 白烧积分。`down` 默认要你显式加 -Yes。
      3. 每次会话花了多少小时，事后没人记得。带 -Hours/-Note 会自动记进 docs/ledger.md。

.EXAMPLE
    .\tools\rc.ps1 status
    .\tools\rc.ps1 catalog
    .\tools\rc.ps1 up
    .\tools\rc.ps1 ssh
    .\tools\rc.ps1 down -Yes -Hours 4 -Note "P1 WMMA 第一版"

.NOTES
    未在真实账号上验证（本机是 Windows + RTX 4070 Ti Super）。
    首次使用按报错改，改完提 PR 回来。
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('status', 'catalog', 'up', 'ssh', 'down', 'logs')]
    [string]$Action,

    # rcc.exe 的完整路径（自动探测失败时手动指定）
    [string]$RccPath,

    # 销毁实例时必须显式确认
    [switch]$Yes,

    # 可选：本次会话花了多少 GPU 小时，记进 ledger
    [double]$Hours = 0,

    [string]$Note = ''
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$ledger = Join-Path $repoRoot 'docs\ledger.md'

function Resolve-Rcc {
    if ($RccPath) {
        if (-not (Test-Path $RccPath)) { throw "指定的 rcc 不存在：$RccPath" }
        return $RccPath
    }

    $candidates = @()
    $onPath = Get-Command rcc -ErrorAction SilentlyContinue
    if ($onPath) { $candidates += $onPath.Source }

    # Python 用户级安装的 Scripts 目录（pip install amd-oneclick-sdk 装在这里）
    $globs = @(
        (Join-Path $env:APPDATA 'Python\Python*\Scripts\rcc.exe'),
        (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python*\Scripts\rcc.exe')
    )
    foreach ($g in $globs) {
        $candidates += (Get-ChildItem $g -ErrorAction SilentlyContinue | ForEach-Object FullName)
    }

    foreach ($c in $candidates) {
        # 排除 Anaconda / R / Rtools 里的同名程序（它们也叫 rcc）
        if ($c -match '\\(anaconda|miniconda|Anaconda|Miniconda)3?\\|\\R\\|Rtools') { continue }
        return $c
    }

    throw @"
找不到 AMD Radeon Cloud 的 rcc。

PATH 上的 rcc 可能是 Anaconda 里 R 语言的编译器（同名，不是同一个程序）。

安装 AMD 的 CLI：
    python -m pip install amd-oneclick-sdk
    rcc --version

装完如果还是被 Anaconda 的抢了，用：
    .\tools\rc.ps1 status -RccPath "$env:APPDATA\Python\Python312\Scripts\rcc.exe"
"@
}

function Write-Ledger([double]$h, [string]$note) {
    if ($h -le 0 -and -not $note) { return }
    $date = Get-Date -Format 'yyyy-MM-dd'
    if (-not (Test-Path $ledger)) {
        @(
            '# 积分台账',
            '',
            '| 日期 | 用途 | GPU 小时 | 余额 | 产出 |',
            '|---|---|---|---|---|'
        ) | Set-Content -Path $ledger -Encoding utf8
    }
    $row = "| $date | $note | $($h.ToString('0.0')) | (查 rcc credits status) | |"
    Add-Content -Path $ledger -Value $row -Encoding utf8
    Write-Host "已记账：$row" -ForegroundColor DarkGray
}

$rcc = Resolve-Rcc
Write-Verbose "使用 rcc：$rcc"

switch ($Action) {
    'status' {
        Write-Host '=== 积分 ===' -ForegroundColor Cyan
        & $rcc credits status
        Write-Host ''
        Write-Host '=== 实例（有 running 就是还在烧钱）===' -ForegroundColor Cyan
        & $rcc instance status
        Write-Host ''
        Write-Host '提示：闲置实例照扣积分，用完立刻 down。' -ForegroundColor Yellow
    }

    'catalog' {
        Write-Host '=== 可用环境 / 资源池 / 规格 ===' -ForegroundColor Cyan
        & $rcc catalog list
    }

    'up' {
        Write-Host '启动实例（交互式选择镜像与规格）' -ForegroundColor Cyan
        Write-Host '提醒：启动表单里把「工作区存储」设成 持久化 /workspace，否则销毁即全丢。' -ForegroundColor Yellow
        & $rcc instance create
        Write-Host ''
        Write-Host '就绪后：.\tools\rc.ps1 ssh' -ForegroundColor Green
    }

    'ssh' {
        & $rcc instance ssh
    }

    'logs' {
        & $rcc instance logs
    }

    'down' {
        Write-Host '=== 销毁前确认 ===' -ForegroundColor Cyan
        & $rcc instance status
        if (-not $Yes) {
            Write-Host ''
            Write-Host 'refusing：销毁是删除操作，必须显式确认。' -ForegroundColor Yellow
            Write-Host '确认代码已 push、产物已放进持久化 /workspace 之后，再执行：' -ForegroundColor Yellow
            Write-Host '  .\tools\rc.ps1 down -Yes -Hours 4 -Note "做了什么"' -ForegroundColor Yellow
            return
        }
        & $rcc instance delete --yes
        Write-Ledger -h $Hours -note $Note
        Write-Host ''
        Write-Host '=== 销毁后复查（必须没有 running）===' -ForegroundColor Cyan
        & $rcc instance status
    }
}
