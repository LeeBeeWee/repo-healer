# RepoHealer

RepoHealer 接收本地 Python 仓库和 Issue，在独立工作区中定位问题、生成补丁、执行测试并记录每一步。可以通过命令行运行单个任务，打开 Web 工作台审批补丁，也可以用同一套修复图批量比较不同实验预设。

## 先跑一次离线评测

在项目根目录打开 PowerShell。需要 Python 3.12、Git 和 uv。已有开发环境可直接运行第三条命令。

```powershell
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
.venv\Scripts\repo-healer.exe eval --dataset micro --preset exp0 --preset exp3 --workers 2
```

`micro` 随包提供购物车优惠、标签解析和分页计算 3 个缺陷。它使用脚本模型和本地词向量替身，实际执行检索、MCP 调用、Git 编辑、pytest 和独立判分。安装完成后无需 API Key、网络、向量模型下载或 Docker。即使配置了 OTLP，也会关闭该批次的外部导出。

输出路径由命令打印。每个批次在 `eval_outputs/` 下单独保存，打开 `report.md` 即可查看对比结果。

## 架构与边界

```text
CLI run / resume     FastAPI + SSE     eval（2～4 路并发）
          └──────────────┼───────────────┘
                   RepairEngine
                         │
Locate → Reproduce → Patch → [HumanReview] → Verify → 成功
   ↑                   ↑                       │ 失败
   └── 重新定位 ───────┴── 继续修复 ── Reflect / Rollback
                         │
            SQLite Checkpoint + Trace
```

| 模块 | 职责 |
| --- | --- |
| [graph](src/repo_healer/graph) | 薄层 LangGraph `StateGraph` 与异步节点控制转移。`interrupt()` 在补丁生成后挂起，SQLite 按 `thread_id` 保存状态，`Command(resume=...)` 继续执行。 |
| [retrieval](src/repo_healer/retrieval) | Tree-sitter 符号索引和 RepoMap、BM25、本地 CPU fastembed 向量检索。混合模式通过加权 RRF 合并排序。 |
| [mcp_servers](src/repo_healer/mcp_servers) | 使用 MCP SDK 2.3 的 `MCPServer`。Locate 只访问仓库读工具，复现阶段只允许模型创建测试，补丁阶段只允许模型提交 SEARCH/REPLACE。控制器负责运行命令、查看差异和回滚。 |
| [llm](src/repo_healer/llm) | 原生 `AsyncOpenAI` 调用 DeepSeek。Exp 3 在定位、复现时使用快模型，在补丁生成和反思时使用强模型。固定消息前缀，截断过长的工具输出，按模型和缓存用量估算人民币成本。 |
| [sandbox](src/repo_healer/sandbox) | 工作区有独立 Git 索引，保留源仓库未提交的源码。写入前先做语法检查。验证失败则回滚，再根据反思决定重试补丁或重新定位。Docker 默认断网，限制内存、CPU、进程数和命令时长。 |
| [observability](src/repo_healer/observability) | 记录每次运行、阶段、模型、工具和沙箱的 Span、事件与用量。配置 `REPO_HEALER_OTLP_ENDPOINT` 可将完成的 Trace 通过 OTLP/HTTP JSON 导出。 |
| [api](src/repo_healer/api) | FastAPI 托管 HTML、Tailwind 样式和原生 JavaScript。SSE 推送任务进展，支持历史回放和断点续订。 |
| [eval](src/repo_healer/eval) | `asyncio.Semaphore` 控制并发。每个题目与预设组合分配独立工作区、运行 ID 和沙箱，强制关闭 HITL。原始基线、修复、独立验收共用一个 Trace。 |

[ExperimentConfig](src/repo_healer/config.py) 默认上限为每次运行 25 步、3 次补丁重试、180,000 Token 或预估 3 元。单次沙箱命令默认限时 120 秒。单步预设禁用补丁重试。预算按每条轨迹计算，多题多预设会累加。价格取自本地配置，使用其他模型或费率时应先核实计价表。

## 真实任务与 Web 工作台

先在本机配置凭据。已有 `.env` 时保留原文件。

```powershell
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

在 `.env` 中填写 `REPO_HEALER_LLM_API_KEY`。默认地址为 `https://api.deepseek.com`，默认模型为 `deepseek-chat` 和 `deepseek-reasoner`。真实运行会向模型服务提交题面及相关代码片段，产生 API 费用。向量检索第一次使用时可能下载本地模型权重。

### Docker 与单次修复

启用复现时，控制器会记录每个用例的完整 pytest node ID 和执行结果。补丁必须让原失败用例真实通过，并保持原通过用例继续通过。跳过、预期失败或参数化用例消失都无法代替通过。验收读取结构化结果，不依赖截断后的日志。升级前已暂停的任务如缺少逐项基线，需要重新运行。

首次构建会下载依赖。通用镜像包含 Python 3.12、Git、ripgrep 和 pytest。目标项目若依赖其他包，请预装到自定义镜像并设置 `REPO_HEALER_SANDBOX_IMAGE`。运行时只使用本地镜像。

```powershell
docker build -f docker/generic-python.Dockerfile -t repo-healer-python:3.12 docker
$repo = 'E:\projects\your-python-repo'
.venv\Scripts\repo-healer.exe run --repo $repo --issue "最后一个非空分页应计入总页数" --preset exp3 --backend docker --hitl
```

可用 `--regression-command "python -B -m pytest -q tests/test_paging.py"` 指定容器内回归命令。`--backend local` 仅适用于可信仓库，子进程会在宿主机上执行代码。HITL 审批发生在补丁生成后，不能隔离此前的复现测试。

输出 `paused` 后，使用打印的 `thread_id` 选择一项操作。打回后可再次审批。

```powershell
$id = '<thread_id>'
.venv\Scripts\repo-healer.exe resume $id --decision approve
.venv\Scripts\repo-healer.exe resume $id --decision revise --feedback "请保留空输入返回零的行为"
.venv\Scripts\repo-healer.exe resume $id --decision abort
```

默认数据目录为 `.repo_healer/`，可用 `REPO_HEALER_DATA_DIR` 更改。恢复任务时请保持同一个目录。`checkpoints.db` 保存断点，`traces.db` 保存事件和 Trace，`runs/<thread_id>/patch.diff` 保存补丁。`patched` 表示仅生成补丁，`succeeded` 表示通过了启用的验证。审核差异后，可在源仓库检查并手动应用。

```powershell
$patch = (Resolve-Path ".repo_healer\runs\$id\patch.diff").Path
git -C $repo apply --check $patch
if ($LASTEXITCODE -eq 0) { git -C $repo apply $patch }
```

### Web 与 HTTP

```powershell
.venv\Scripts\repo-healer.exe serve --host 127.0.0.1 --port 8000
```

打开 [本地工作台](http://127.0.0.1:8000/) 或 [接口文档](http://127.0.0.1:8000/docs)。左侧选择任务与策略，中间查看时间线和审批请求，右侧检查 Diff、缓存、成本、延迟和模型调用分布。服务可读取本机仓库路径，Trace 可能含代码和命令输出，请限于可信本机使用。

| 接口 | 用途 |
| --- | --- |
| `GET /api/presets` | 查看预设、默认模型和凭据配置状态 |
| `POST /api/runs` | 提交 `repo_path`、`issue` 及可选的预设、检索、路由、沙箱和 HITL 设置 |
| `GET /api/runs/{run_id}/events` | SSE 实时推送。支持 `Last-Event-ID` 请求头和 `after` 参数 |
| `POST /api/runs/{run_id}/resume` | 提交 `decision`，打回时还需提供 `feedback` |
| `GET /api/runs` | 查询历史任务 |
| `GET /api/runs/{run_id}/trace` | 获取完整 Span 树、事件时间线和补丁 |

## 批量评测

| 预设 | 定位 | 修复流程 | 模型策略 |
| --- | --- | --- | --- |
| `exp0` | 关键词 | 一次生成 | 统一快模型 |
| `exp1_vector` | 向量 | 一次生成 | 统一快模型 |
| `exp1_bm25_ast` | BM25 + AST | 一次生成 | 统一快模型 |
| `exp1_hybrid` | 三路 RRF | 一次生成 | 统一快模型 |
| `exp2` | 三路 RRF | 复现、验证、反思及重试 | 统一强模型，关闭固定前缀布局 |
| `exp3` | 三路 RRF | 复现、验证、反思及重试 | 按阶段路由，启用固定前缀布局 |
| `exp3_bm25_ast` | BM25 + AST | 复现、验证、反思及重试 | 和 `exp3` 相同，省去全仓库向量编码 |

Exp 1 对排名前三的文件各读取一次源码，每次最多 120 行。向量组从文件内得分最高的代码块开始读。BM25 + AST 组优先找题面明确提到的符号，命中类时优先读构造函数，否则按签名词项重合度选择。混合组在缺少明确符号时优先用向量命中块。无法确定位置时回退到文件开头。三组均只生成一次补丁，不启用探索、复现或修复重试。编辑器会在写入前拒绝内容未变的替换。

### 离线复现实验

```powershell
.venv\Scripts\repo-healer.exe eval --dataset micro --workers 3 --preset exp0 --preset exp1_vector --preset exp1_bm25_ast --preset exp1_hybrid --preset exp2 --preset exp3
```

下面是一次 Windows 本机三路并发实测。3 题 × 6 组共完成 18 条轨迹。**模型按脚本回复，Token、命中率和成本为模拟值，实际 API 费用为 0 元。** 延迟是本次运行的墙钟时间。小型仓库只有少量候选文件，这组数据用于验证流程，无法衡量真实模型或检索策略的优劣。

| 预设 | 题数 | Pass@1 | Localization Recall@5 | 平均步数 | 平均 Token | DeepSeek 缓存命中率 | 平均成本（元） | 平均延迟（秒） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| exp0 | 3 | 100.00% | 100.00% | 2.00 | 409.0 | 0.00% | 0.000856 | 6.20 |
| exp1_vector | 3 | 100.00% | 100.00% | 2.00 | 395.0 | 0.00% | 0.000828 | 5.26 |
| exp1_bm25_ast | 3 | 100.00% | 100.00% | 2.00 | 445.3 | 0.00% | 0.000928 | 5.63 |
| exp1_hybrid | 3 | 100.00% | 100.00% | 2.00 | 445.3 | 0.00% | 0.000928 | 5.20 |
| exp2 | 3 | 100.00% | 100.00% | 5.00 | 2571.0 | 0.00% | 0.005258 | 11.74 |
| exp3 | 3 | 100.00% | 100.00% | 5.00 | 2512.0 | 22.94% | 0.004150 | 11.53 |

### SWE-bench Verified 子集

[固定样本与来源](src/repo_healer/eval/datasets/VERIFIED.md) 包含 Flask 1 题、Requests 1 题、pytest 7 题、SymPy 15 题，共 34 条 FAIL_TO_PASS 和 794 条 PASS_TO_PASS。样本取自 [SWE-bench Verified 固定版本](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified/tree/78f471bf655a3137b2e8a75af1501690ec009ec3)，保留原题面、基础提交、测试补丁和测试标识。数据随包分发，加载时无需联网。

`--image-mode` 支持 `official`、`fallback` 和 `auto`。默认逐题优先查找官方镜像，再尝试本地回退镜像。缺失时会在调用模型前列出镜像，评测器不会尝试拉取或构建。每题先检查 `/testbed` 的 HEAD，再从 Git 导出对应提交。镜像准备可参考 [SWE-bench 评测说明](https://www.swebench.com/SWE-bench/guides/evaluation/) 和[四仓库回退镜像说明](docker/swebench_fallback/README.md)。

下列命令离线列出题号并预览构建计划。

```powershell
.venv\Scripts\python.exe docker\swebench_fallback\build.py --list
.venv\Scripts\python.exe docker\swebench_fallback\build.py --dry-run pallets__flask-5014
```

确认允许下载和真实计费后，选择一种镜像来源。已有官方镜像可跳过下载。以下示例一次只评测同一题和同一预设。

```powershell
# 方案 A，使用官方镜像
docker pull swebench/sweb.eval.x86_64.pallets_1776_flask-5014:latest
.venv\Scripts\repo-healer.exe eval --dataset verified --live --instance-id pallets__flask-5014 --image-mode official --preset exp3 --workers 2

# 方案 B，按指定提交构建回退镜像
.venv\Scripts\python.exe docker\swebench_fallback\build.py --build pallets__flask-5014
.venv\Scripts\repo-healer.exe eval --dataset verified --live --instance-id pallets__flask-5014 --image-mode fallback --preset exp3 --workers 2
```

重复传入 `--instance-id` 和 `--preset` 可以选择多题、多组。省略题号会运行全部 24 题，省略预设默认 `exp3`。`--timeout-sec` 默认每条轨迹 900 秒。并发范围为 2～4，默认 2。

本机 Flask 单题联调使用以下进程级设置。先设置变量，再运行上面的回退镜像评测命令。`REPO_HEALER_EVAL_MAX_COST_CNY` 只能降低每条轨迹的预设预算。两款模型均按 [DeepSeek 公布的高峰时段价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) 预留和估算费用，实际扣费以账单为准。

```powershell
$env:REPO_HEALER_FAST_MODEL = 'deepseek-flash'
$env:REPO_HEALER_STRONG_MODEL = 'deepseek-v4-pro'
$env:REPO_HEALER_EVAL_MAX_COST_CNY = '2.96'
```

### Flask-5014 六组消融复现

在新的 PowerShell 会话中，确认本地已有上面的 Flask 回退镜像和模型密钥，再执行以下命令。会向 DeepSeek 发起真实请求。Exp 0 和三个 Exp 1 组使用快模型，Exp 2 统一使用强模型，Exp 3 按阶段路由。Verified 评测使用当前配置的模型 ID。

```powershell
$env:REPO_HEALER_FAST_MODEL = 'deepseek-flash'
$env:REPO_HEALER_STRONG_MODEL = 'deepseek-v4-pro'
$env:REPO_HEALER_EVAL_TOTAL_BUDGET_CNY = '3.00'
$env:REPO_HEALER_EVAL_PRESET_BUDGETS_CNY = '{"exp0":0.10,"exp1_vector":0.10,"exp1_bm25_ast":0.10,"exp1_hybrid":0.10,"exp2":1.30,"exp3":1.30}'
$env:FASTEMBED_CACHE_PATH = Join-Path (Get-Location) '.repo_healer\fastembed_cache'
.venv\Scripts\repo-healer.exe eval --dataset verified --live --instance-id pallets__flask-5014 --image-mode fallback --workers 2 --preset exp0 --preset exp1_vector --preset exp1_bm25_ast --preset exp1_hybrid --preset exp2 --preset exp3
```

每条轨迹取预设、单次限额和分组限额中的最小值。启动前按题目数乘以各组限额之和预留预算，超过批次上限时整批停止。未用余额不会转给其他组。启用批次上限时，连接错误不会触发模型请求的自动重发，图内的补丁重试仍按预设执行。向量检索在每个 Worker 内使用 3 个 CPU 线程，按 16 个片段分批编码。

首次六组实测时，Exp 0、Exp 2、Exp 3 的补丁分别通过全部 60 条测试。Exp 2 和 Exp 3 生成了相同补丁，Exp 3 首次请求就命中缓存，因此无法把成本差异单独归因于模型路由。三个 Exp 1 组均把目标文件排进前三，却只读取了文件前 120 行，漏掉 `Blueprint.__init__`。三组都提交了完全相同的搜索块与替换块，导致 Git 差异为空。

**Exp 1 独立复测**使用相同的 Flask 回退镜像和 `deepseek-flash`。按命中位置选取源码并更新补丁提示词后，各组前五个候选文件及顺序保持不变，三组均读到了第 172～206 行。每组单次生成，无重试。三份补丁相同，在干净副本上复验均将基线的 1 败 59 过修复为 60 过。

| 检索 | 目标文件排名 | 首次输入 Token | 复测输入 Token | 复测高峰估算（元） |
| --- | ---: | ---: | ---: | ---: |
| 向量 | 3 | 4,847 | 1,565 | 0.003708 |
| BM25 + AST | 3 | 7,297 | 3,808 | 0.008696 |
| 混合 RRF | 2 | 7,255 | 3,607 | 0.003276 |

本次复测仅覆盖同一题，不能据此比较三种检索策略在整个数据集上的表现。

### Requests、pytest 和 SymPy 跨仓库实测

固定代码版本 `410d2c4`，三个仓库各取一题，单次组和多步组使用相同的 BM25 + AST 检索。候选补丁在独立副本上评分，三个仓库的原始缺陷均已复现。

| 配置 | Requests #1142 | pytest #7571 | SymPy #23950 | 通过题数 | 总估算成本 |
| --- | --- | --- | --- | ---: | ---: |
| `exp1_bm25_ast` | 目标测试失败 | 引入回归 | 导出差异失败 | 0/3 | ¥0.025466 |
| `exp3_bm25_ast` | 6 项全通过 | 生成的 fixture 不兼容 | 生成的测试未复现问题 | 1/3 | ¥0.254720 |

两组的首次定位 Recall@5 均为 2/3。提高 Git 操作时限后，离线重放 SymPy 单次组的原始编辑成功导出了差异，但核心测试仍未通过。详见[评测设计与失败分析](docs/evaluations/cross-repo-410d2c4.md)和[逐项复验明细](docs/evaluations/cross-repo-410d2c4.json)。这些是小样本本地结果，每题每组只跑一次。

### 24 题子集结果

单次生成通过 **3/24**，多步修复通过 **8/24**。其中 1 题两组都通过，2 题仅单次组通过，7 题仅多步组通过，14 题两组都未通过。本轮共 48 次真实运行，估算费用 ¥7.521967。

| Verified 预设 | 题数 | Pass@1 | Recall@5 | 平均步数 | 平均 Token | 缓存命中率 | 平均成本（元） | 平均延迟（秒） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp1_bm25_ast` | 24 | 12.50% | 25.00% | 2.00 | 4305.3 | 16.53% | 0.008944 | 89.57 |
| `exp3_bm25_ast` | 24 | 33.33% | 25.00% | 10.42 | 98602.5 | 68.86% | 0.304471 | 258.41 |

评测代码为 `599d13b`，两组均采用 BM25 + AST。每题每组重新运行一次，18 份送验补丁均在干净副本离线复验，结果一致。两组同时改变了模型、验证流程与预算。24 题中有 15 题来自 SymPy，使用本地回退镜像和 pytest 探针，不能外推为官方全集成绩。

[逐题对比与失败分析](docs/evaluations/verified24-599d13b.md) · [测试和用量明细](docs/evaluations/verified24-599d13b.json) · [离线核验脚本](scripts/verify_verified_results.py)

### 判分与产物

1. 将 `test_patch` 应用到独立基线副本。要求 FAIL_TO_PASS 全部真实失败、PASS_TO_PASS 全部通过。环境异常或无法复现会直接记录失败，跳过模型调用。
2. 修复图只读取原始源码和题面。Verified 图内回归仅选择原始仓库已有的 PASS_TO_PASS 测试，避免旧断言阻止正确修复。参考修复文件路径只用于统计召回率。
3. 将候选补丁和 `test_patch` 应用到另一份干净副本。全部指定测试必须通过，缺失、跳过、重名、预期失败或收集错误均不算通过。所有预设沿用同一判分器。这里使用本地 pytest 探针，成绩仅供子集比较。正式评估可将预测文件交给[官方评测工具](https://github.com/SWE-bench/SWE-bench/blob/main/swebench/harness/grading.py)复核。

| 批次产物 | 内容 |
| --- | --- |
| `results.jsonl` | 逐题追加运行 ID、题号、预设、提交、实际镜像、基线状态、结果、用量、耗时及失败原因。按运行 ID 可查 SQLite Trace。 |
| `predictions-<preset>.jsonl` | 分组输出 `instance_id`、`model_name_or_path`、`model_patch`，无补丁时保留空字符串。 |
| `report.md` | 可直接放入 README 的分组指标与六类失败计数表。用 `--output-dir` 修改批次输出根目录。 |

Pass@1 每题每组只采样一条轨迹，包含预设允许的内部重试。Localization Recall@5 为首次定位前五个文件覆盖参考修复文件的比例，再逐题平均。缓存命中率按总命中 Token 除以总 Prompt Token 计算。平均延迟含准备、基线、修复和判分，排除排队时间。

失败归因为 `localization_miss`、`repro_failed`、`patch_apply_error`、`regression_broken`、`budget_exceeded`、`timeout`。可在明细中结合 `stage`、`error` 和 Trace 区分实际失败位置。

## 开发验证

```powershell
.venv\Scripts\ruff.exe check src tests
.venv\Scripts\pytest.exe -v
```

自动化测试使用临时仓库、本地沙箱、模拟 LLM 和模拟 Docker 客户端。镜像测试覆盖镜像选择、提交检查、挂载、隔离与清理。真实容器中的历史项目依赖需要另行实测。
