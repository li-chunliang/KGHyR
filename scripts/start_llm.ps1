# 启动本地 llama.cpp 推理服务（Qwen2.5-1.5B-Instruct, Q4_K_M, CPU）
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root "tools\llama\llama-server.exe"
$model = Join-Path $root "tools\qwen15b_q4km.gguf"
if (-not (Test-Path $exe)) { throw "缺少 llama-server.exe，请先按 README 第 5 节准备工具链" }
if (-not (Test-Path $model)) { throw "缺少 GGUF 模型文件" }
Write-Host "[KGHyR] 启动 llama-server :8099 ..."
& $exe -m $model -c 2048 -t 10 --port 8099 --host 127.0.0.1 -ngl 0
