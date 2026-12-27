# KGHyR 一分钟演示视频（录制包 v2 · 题目与输出已在本机实测）

> 本文件里的两个演示题目、答案与计划，都是 2026-12-27 在本机 llama-server(:8099) + 后端(:8000) 上真实跑出来的，录屏时照抄即可得到同样的画面。
> 全片 ≤ 60 秒，口播合计约 215 字（正常语速 3.5～4 字/秒）。

## 0. 录制前 30 秒的准备

```powershell
cd "C:\Users\LCL\Doubao\chats\2026-12-26\new-chat\KGHyR"
powershell -File scripts\start_llm.ps1      # 窗口 1：llama-server，:8099
python -X utf8 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000   # 窗口 2：后端
```

浏览器打开 `http://127.0.0.1:8000`，先确认 `http://127.0.0.1:8000/api/health` 里 `"llm": true`（否则答案会退化成纯先验搜索）。

关掉微信/QQ 通知，桌面上只留浏览器与两个终端窗口。

## 1. 分镜与口播（60 秒）

| 时间 | 画面 | 口播 |
| --- | --- | --- |
| 0:00–0:05 | 标题卡：`KGHyR：面向知识图谱多跳推理的混合路径搜索` / 李春良 202425220514 / 华南农业大学 软件工程 | "知识图谱多跳推理，难在路径组合爆炸，也难在走错一步无从回顾。" |
| 0:05–0:12 | 浏览器开仓库页 `github.com/li-chunliang/KGHyR`，鼠标划 `engine/ backend/ experiments/` | "KGHyR 让大模型只出关系计划，边打分交给校准过的先验，搜索交给 A 星与蒙特卡洛树。" |
| 0:12–0:19 | 终端窗口 1、2 已跑起来，切到 `http://127.0.0.1:8099/health` 显示 `{"status":"ok"}` | "整套系统纯本地：llama.cpp 跑量化 Qwen2.5-1.5B，CPU 推理，不连任何在线接口。" |
| 0:19–0:33 | 前端左侧：问题框粘贴<br>`which person directed the movies starred by [John Krasinski]`<br>主题实体 `John Krasinski`，跳数 2，预算 200，点 **开始推理** | "两跳问题：先沿主演关系反向找到影片，再沿导演关系正向定位导演。答案卡片给出 Luke Greenfield、Sam Mendes、Ken Kwapis。" |
| 0:33–0:45 | 右侧"推理路径"出现 `John Krasinski —starred_actors→ 影片 —directed_by→ 导演` 的 SVG 路径；鼠标停在候选池统计上 | "每个答案都带一条可核验的路径，末跳关系与计划一致才输出；计划对不上就拒答，而不是硬答。" |
| 0:45–0:55 | 换 3 跳题：`the films that share directors with the film [Catch Me If You Can] were in which languages`，主题 `Catch Me If You Can`，点 **开始推理**；答案出现 Mende / Japanese / Polish | "三跳问题同样走通：同导演的影片，再查语言。候选池一百多个实体，重排器挑出三条语言答案。" |
| 0:55–1:00 | 点 **对比模式**，左右两栏同时出结果；画面停在双栏对照 + 底部"离线评测快照" | "左栏是未校准的先验，右栏是完整系统，差距肉眼可见；全部数字由一条命令复现。" |

## 2. 实测参考输出（用于对字幕/核对，不必念）

- 2 跳题：计划 `starred_actors → directed_by`，候选 26 个实体，答案 4 条，首答 `Luke Greenfield`。
- 3 跳题：计划 `directed_by → directed_by → in_language`，候选 165 个实体，答案 3 条：`Mende`、`Japanese`、`Polish`，单次端到端约 1.7 s（含一次大模型计划）。
- 若把 1 跳题（如 `who starred in [Wild Geese II]`）放进去，v5 提示常给出 2 跳的错计划，系统会**拒答**——这可以作为"选择性拒答"的反例镜头，但别放在开头。

## 3. 三种录法，任选其一

**A. Xbox Game Bar（零安装，最快）**
`Win + G` 打开 → 点"捕获"面板的圆点开始（或直接 `Win + Alt + R`）→ 录完再按一次 `Win + Alt + R` 停止；文件在 `C:\Users\<你>\Videos\Captures`。
录前在 `Win + G` → 设置里勾选"录制麦克风"，并把麦克风音量调到 70%。

**B. PowerPoint 屏幕录制（可带旁白，导出 mp4）**
新建空白演示 → 插入 → 屏幕录制 → 框选浏览器区域 → 录制 → `Win + Shift + Q` 停止 → 右键视频 → 另存为媒体 → 选 MP4。

**C. ffmpeg 自动录制（需先装 ffmpeg，一条命令）**
`winget install --id Gyan.FFmpeg -e` 装好后可用 `ffmpeg -f gdigrab -framerate 30 -i desktop -c:v libx264 -crf 20 demo.mp4` 全屏录制；装好后告诉我，我可以把"启动服务→自动操作页面→录制→配音→合成 60 秒 MP4"整条流水线跑完，你只需要在旁边看。

## 4. 交付规格与自检

- 文件名：`202425220514_李春良_KGHyR_一分钟演示.mp4`
- 规格：MP4 / H.264 / 1920×1080 / 30fps / **时长 ≤ 60 s** / 建议 ≤ 80 MB
- 自检六条：① 时长没超 60 秒；② 画面里没有微信、邮箱等私人窗口；③ 能看清答案卡片上的实体名；④ 至少一个 2 跳正例、一个 3 跳正例；⑤ 语音清楚、无明显电流声；⑥ 结尾的对比模式两栏都出结果。
- 上传：学习通"课程论文"提交页的附件栏；若平台限大小，可传 B 站（设为"仅通过链接可见"）并在论文末尾附链接。

## 5. 45 秒备用口播

"KGHyR 把大模型的关系计划、校准后的边先验、A 星与蒙特卡洛树搜索装进同一份预算里。纯本地 CPU 运行，答案必须带可核验路径，计划对不上就拒答。MetaQA 三百题每跳的采样上，边级期望校准误差从 0.235 降到 0.090，而瓶颈被定位在'从数百候选里选对哪一个'。所有脚本与结果都在仓库里，一条命令复现。"
