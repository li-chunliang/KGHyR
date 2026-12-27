# 把 KGHyR 推到 GitHub（Windows / PowerShell 7）
#
# 用法（在本机已安装 Git、并在 GitHub 网页上先建好一个空仓库之后）：
#   powershell -File scripts\push_to_github.ps1 -RepoUrl https://github.com/<你的用户名>/KGHyR.git
#
# 可选参数：
#   -Message "commit 说明"     默认 "KGHyR: 知识图谱多跳推理混合路径搜索"
#   -Branch  main             默认 main
#   -Force                     仓库里已有 .git 时仍然继续（默认会直接复用已有仓库）

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$RepoUrl,
    [string]$Message = "KGHyR: 知识图谱多跳推理混合路径搜索",
    [string]$Branch = "main",
    [switch]$Force
)

$ErrorActionPreference = "Stop"

function Fail($msg) {
    Write-Host "[x] $msg" -ForegroundColor Red
    exit 1
}

# 1) 定位仓库根目录（本脚本在 KGHyR\scripts 下）
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
Write-Host "[i] 仓库目录：$root"

# 2) 检查 git
$git = Get-Command git -ErrorAction SilentlyContinue
if (-not $git) {
    Fail "未找到 git。先安装：winget install --id Git.Git -e --source winget ，然后重开一个 PowerShell 再运行本脚本。"
}
Write-Host "[i] $(& git --version)"

# 3) 检查 .gitignore（避免把 1 GB 模型传上去）
if (-not (Test-Path ".gitignore")) {
    Fail "缺少 .gitignore，可能会把 tools\ 下的模型一起提交。请先从课程资料里恢复该文件。"
}

# 4) 初始化仓库
if (Test-Path ".git") {
    if (-not $Force) { Write-Host "[i] 检测到已有 .git，复用该仓库（如要重建可先删除 .git 或加 -Force）" }
} else {
    & git init -b $Branch | Out-Null
    Write-Host "[+] git init -b $Branch"
}

# 5) 提交身份（只在本仓库生效，不动全局配置）
$name = (& git config user.name)
if (-not $name) { & git config user.name "Li Chunliang"; Write-Host "[+] 本仓库 user.name = Li Chunliang" }
$mail = (& git config user.email)
if (-not $mail) { & git config user.email "202425220514@stu.scau.edu.cn"; Write-Host "[+] 本仓库 user.email = 202425220514@stu.scau.edu.cn" }

# 6) 暂存并检查体积
& git add -A
$staged = (& git diff --cached --name-only)
if (-not $staged) { Write-Host "[i] 没有需要提交的改动" }
else {
    Write-Host "[i] 本次新增/修改文件数：$((($staged -split "`n") | Where-Object { $_ }).Count)"
    # 提醒任何超过 20 MB 的文件（GitHub 单文件上限 100 MB）
    Get-ChildItem -Recurse -File | Where-Object { $_.Length -gt 20MB -and $_.FullName -notmatch "\\\.git\\" } |
        ForEach-Object { Write-Host ("[!] 大文件（确认不会被提交）：{0}  {1:N1} MB" -f $_.FullName.Replace($root + "\", ""), ($_.Length / 1MB)) -ForegroundColor Yellow }
}

# 7) 提交
$hasCommit = (& git rev-parse --verify HEAD 2>$null)
if (-not $hasCommit) {
    & git commit -m $Message | Out-Null
    Write-Host "[+] 首次提交完成"
} elseif ($staged) {
    & git commit -m $Message | Out-Null
    Write-Host "[+] 提交完成"
}

# 8) 关联远端并推送
$existing = (& git remote)
if ($existing -contains "origin") {
    & git remote set-url origin $RepoUrl
    Write-Host "[i] 已更新 origin = $RepoUrl"
} else {
    & git remote add origin $RepoUrl
    Write-Host "[+] 已添加 origin = $RepoUrl"
}
& git push -u origin $Branch
if ($LASTEXITCODE -ne 0) {
    Fail "推送失败。常见原因：仓库没建、用户名/密码（Personal Access Token）不对、或远端已有提交。按提示处理后重跑本脚本。"
}

# 9) 打印最终链接
$web = $RepoUrl -replace "\.git$", ""
Write-Host ""
Write-Host "[ok] 推送成功，仓库地址：$web" -ForegroundColor Green
Write-Host "     把这一行填进论文封面的“代码与数据”即可。"
