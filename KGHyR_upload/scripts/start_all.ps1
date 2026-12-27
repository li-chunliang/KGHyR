# 一键拉起：大模型服务 + 后端 + 浏览器
$root = Split-Path -Parent $PSScriptRoot
Start-Process -FilePath "powershell" -ArgumentList "-NoExit","-File","`"$PSScriptRoot\start_llm.ps1`""
Start-Sleep -Seconds 12
Start-Process -FilePath "python" -ArgumentList "-X","utf8","-m","uvicorn","backend.app:app","--host","127.0.0.1","--port","8000" -WorkingDirectory $root
Start-Sleep -Seconds 6
Start-Process "http://127.0.0.1:8000"
