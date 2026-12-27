# KGHyR — 面向知识图谱多跳推理的混合路径搜索

知识图谱多跳问答的本地可复现实现：**大模型关系先验 + 小样本特征校准 + A\*/MCTS 双引擎搜索 + 遗传算法调参 + 接地校验与选择性拒答**。

本仓库是《人工智能》期末课程论文（主线 A / 方法型）的配套系统实现，全部实验均在本机（RTX 4050 Laptop，Windows 11）跑出。

## 1. 快速开始

```powershell
# 0) 依赖（Python ≥ 3.10）
python -m pip install -r requirements.txt

# 1) 启动本地大模型服务（llama.cpp，Qwen2.5-1.5B-Instruct Q4_K_M）
powershell -File scripts/start_llm.ps1          # 监听 127.0.0.1:8099

# 2) 启动后端 + 前端
python -X utf8 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

也可以直接运行 `powershell -File scripts/start_all.ps1` 一次拉起两个服务并打开浏览器。

## 2. 目录结构

```
engine/            推理内核（与论文第 3 章一一对应）
  kg.py            图谱容器（MetaQA 三元组 -> 邻接表）
  plan.py          问题 -> 推理计划（跳数 + 关系序列），LLM 唯一调用点
  llm.py           llama.cpp /v1/chat/completions 客户端 + 磁盘缓存
  models.py        特征、校准器、价值模型、ECE、反向 BFS 标注
  search.py        A*、MCTS/PUCT、双引擎 + 共享记忆、GA-Path
  embed.py         TransE（numpy SGD，无需深度学习框架）
backend/app.py     FastAPI 接口（/api/ask、/api/compare、/api/metrics、/api/graph）
frontend/          Vue3 + 自绘 SVG 路径图（vendor 内置，离线可用）
experiments/       实验脚本（拟合、评测、GA 调参、出图）
data/metaqa/       MetaQA 知识库与测试/开发集
results/           模型参数、缓存、评测 JSON、日志、图
scripts/           启动与补丁脚本
```

## 3. 复现实验

```powershell
python -X utf8 -m engine.embed                  # TransE：约 20 s
python -X utf8 experiments\fit_models.py        # 小样本校准 + 价值模型；输出 results/fit_report.json
python -X utf8 experiments\run_eval.py --n 300 --hops 1,2,3 --tag main `
       --methods bfs_subgraph,transe_beam,llm_beam,astar,mcts,kghyr
python -X utf8 experiments\run_eval.py --n 200 --hops 2,3 --tag ablation `
       --methods kghyr,kghyr_nocalib,kghyr_nomem,kghyr_novalue,kghyr_noplan,kghyr_defparams,kghyr_nogapath
python -X utf8 experiments\run_ga.py            # GA-Opt：输出 results/ga_opt.json + ga_params.json
python -X utf8 experiments\run_budget2.py       # 预算扫描：results/budget2.json
python -X utf8 experiments\run_sweep2.py        # 超参敏感度：results/sweep2.json
python -X utf8 experiments\mk_calib2.py         # 校准留出集复核：results/calib_report.json
```

论文里的插图由本地脚本 `build/figs2.py` 依据 `results/*.json` 绘制（随论文提交，不入本仓库）。

所有 LLM 输出按问题缓存到 `results/llm_cache.jsonl`，重跑不会重复推理。

## 4. 方法与论文的对应关系

| 论文小节 | 代码位置 | 说明 |
|---|---|---|
| 3.3 问题分解与关系先验 | `engine/plan.py` | 一次调用给出跳数与有序关系序列，解析失败退回文本扫描 |
| 3.4 小样本特征校准 | `engine/models.py::Calibrator` | 50 题、5 328 条边样本上拟合 7 维逻辑回归，输出可剪枝概率 |
| 3.5 A* 引擎 | `engine/search.py::AStar` | f = 路径代价 + λ·(1−V(s))·剩余跳数；预算按扩展节点数计 |
| 3.6 MCTS/PUCT | `engine/search.py::MCTS` | PUCT 选择 + 先验贪心模拟 + 价值模型回传 |
| 3.7 双引擎与共享记忆 | `engine/search.py::DualEngine` | 共享先验缓存、死路集合、前沿迁移 |
| 3.8 GA-Opt / GA-Path | `experiments/run_ga.py`、`search.py::ga_path` | 离线进化 5 维搜索超参；在线重组候选路径 |
| 3.9 接地校验与拒答 | `backend/app.py::ask`、`run_eval.py` | 答案必须附带路径且末跳关系与计划一致，否则拒答 |

## 5. 数据

MetaQA（movie 域）：`kb.txt` 含 134 741 条三元组、43 234 个实体、9 种关系；测试集 1/2/3 跳各 14 872 / 14 872 / 14 274 题，实验按固定随机种子抽取 300 题/跳。数据来自公开镜像，仅用于课程实验。

## 6. 已知限制（与论文第 6、7 章一致）

- 关系先验由 1.5B 量化模型在 CPU 上给出，关系类型的首跳命中率约 67%，是当前精度的主要瓶颈。
- 图谱只有 9 种关系，计划约束一旦出错就难以由搜索补救。
- 拒答阈值、答案集合的容忍度（0.5 nats）是启发式设定，未做交叉验证。
- 前端为单页演示界面，未做鉴权、并发与增量图更新。

## 7. 数据与模型的获取（不入库，需自行准备）

为了不让仓库超过 GitHub 的体积限制，`data/` 与 `tools/` 均未上传，按下表放到对应路径即可复现。

| 需要的东西 | 放到哪里 | 来源 |
|---|---|---|
| MetaQA 电影图谱 `kb.txt`、`qa_test_{1,2,3}hop.txt`、`qa_dev_{1,2,3}hop.txt` | `data/metaqa/` | Hugging Face 镜像 `camazlucas/MetaQA`（https://hf-mirror.com/datasets/camazlucas/MetaQA） |
| llama.cpp Windows CPU 版（release b13718） | `tools/llama/llama-server.exe` | https://github.com/ggml-org/llama.cpp/releases |
| Qwen2.5-1.5B-Instruct Q4_K_M（约 1 065 MB） | `tools/qwen15b_q4km.gguf` | Hugging Face `Qwen/Qwen2.5-1.5B-Instruct-GGUF` |
| TransE 等权重 | `results/*.npz` | 由 `python -X utf8 -m engine.embed`、`experiments/fit_models.py` 重新生成 |

若只想看论文数字，`results/*.json` 已随仓库提交，无需重新训练。

## 8. 代码仓库

本项目的公开仓库：**https://github.com/li-chunliang/KGHyR**

克隆与继续开发：

```powershell
git clone https://github.com/li-chunliang/KGHyR.git
cd KGHyR
git remote -v          # 应显示 origin 为该地址
```

若在自己机器上从零建立本地仓库并推送（`git` 已安装时）：

```powershell
git init -b main
git add -A
git commit -m "KGHyR: 知识图谱多跳推理混合路径搜索"
git remote add origin https://github.com/li-chunliang/KGHyR.git
git push -u origin main
```
