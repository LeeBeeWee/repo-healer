# RepoHealer 跨仓库实测

**本次多步流程通过 1/3，单次流程通过 0/3。** 两组都在首次检索的前五个候选中找到了 Requests 和 pytest 的目标文件，都漏掉了 SymPy 的参考文件。pytest 的失败说明，找对文件之后，复现测试能否在目标版本上运行仍会影响修复。

## 结果与开销

| 同一批 3 题 | 通过题数 | Recall@5 | 模型调用 | 总 Token | 估算费用 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单次修复 `exp1_bm25_ast` | 0/3 | 2/3 | 3 | 11,744 | ¥0.025466 |
| 多步修复 `exp3_bm25_ast` | 1/3 | 2/3 | 19 | 206,469 | ¥0.254720 |
| 合计 | 1/6 次运行 | — | 22 | 218,213 | ¥0.280186 |

两组均用 BM25 和 Tree-sitter AST 定位。单次组由 `deepseek-flash` 一次生成补丁，多步组使用相同的快模型探索和复现，再由 `deepseek-v4-pro` 生成补丁并运行验证。多步组允许重试，三题实际补丁重试次数均为 0。本次新增的 `exp3_bm25_ast` 沿用 `exp3` 的流程，省去本机大仓库的向量编码开销。结果仅适用于表中的两种配置。

费用按 22 次返回的输入、缓存命中和输出 Token，使用 [DeepSeek 公布的高峰费率](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) 逐次估算。单次组每题上限 0.10 元，多步组每题 0.88 元，合计预留 2.94 元，批次上限 3 元。实际扣费以服务商账单为准。

## 每个仓库发生了什么

| 题目 | 修复前 | 单次修复 | 多步修复 |
| --- | --- | --- | --- |
| Requests #1142，GET 请求的 Content-Length | 1 失败、5 通过 | 目标测试仍失败，5 通过 | **6 项全部通过** |
| pytest #7571，caplog 日志级别恢复 | 1 失败、14 通过 | 9 失败、1 错误、5 通过 | 复现脚本依赖此版本不提供的 `pytester` fixture，未产生补丁 |
| SymPy #23950，Contains.as_set 的返回值 | 1 失败、4 通过 | Git 差异导出约 30 秒后失败，首轮未产生可评分补丁 | 自生成的两个测试在改动前就通过，未复现问题，流程停止 |

- **Requests** 的两条轨迹都把 `requests/models.py` 排在首位。单次补丁新增了条件分支，仍保留会覆盖结果的赋值。多步补丁将原赋值改为条件执行，修复了指定用例，并保留其余 5 项的行为。
- **pytest** 的独立基线用例正常运行。多步组使用了较新版本的 fixture 名称。在本次 6.0 系列的环境中，插件提供的是 `testdir`。基线使用的原仓库测试可以加载 `testdir` 并正常运行。
- **SymPy** 的初始前五名均未包含 `sympy/sets/contains.py`。单次组实际编辑了 `sympy/logic/boolalg.py`。首轮原始记录将差异导出失败归到 `patch_apply_error`，跟踪记录显示 `git_diff` 执行了约 30 秒。

## 验证方式

本地数据版本为 [SWE-bench Verified 固定快照](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified/tree/78f471bf655a3137b2e8a75af1501690ec009ec3)。从尚未覆盖的三个仓库中各选一题，优先选择测试规模较小、可在断网容器中运行的样本。此前用于调试的 Flask 单题单独保留。

首轮评测代码为 `410d2c4fb847a1bf51b49ad1135b8bfd7fe2a21e`。批次为 `verified-20261225-134804-5cbfc139`。三组 Docker 回退镜像均检查了原始 Git 提交。pytest 镜像根据清单补充了浅克隆缺失的版本元数据。独立判分和公开回归测试显式加载了项目需要的 pytester 插件。

每次运行都先用独立副本验证原缺陷确实失败，其他指定测试通过。修复过程中模型只获得题面和原始代码，评测用的测试补丁留在判分副本中。生成的候选补丁必须在干净副本上通过全部指定用例。没有候选补丁的运行计为失败。首轮结束后，重新导出三个仓库并复验所有已保存的候选补丁，结果一致。

### SymPy 的额外离线复验

在 `cfe2bbe` 中，Git 差异导出和回滚都改用沙箱命令时限，默认 120 秒。复验时直接重放原始单次组的编辑参数，不再请求模型。此次 `git diff` 用时 40.311 秒，成功导出补丁。独立复验仍有 `test_as_set` 失败，另外 4 项通过。超时问题已解决，这份补丁仍然未修复原始缺陷。首轮成绩保持不变。

### 如何解读结果

仅有 3 道不同题目，每种配置每题运行一次。两组同时改变了模型策略、上下文和验证步骤，无法单独估计其中某一项的收益。成绩采用项目自建的 pytest 判分器，仅供本地小样本比较，不能外推成完整 24 题的成绩或官方榜单指标。

## 复现首轮

在首轮代码版本、项目依赖和镜像就绪后，在项目根目录的新 PowerShell 窗口执行下列命令。重新运行会产生新的 API 费用，模型与缓存状态可能变化。密钥沿用本地配置。

```powershell
$env:REPO_HEALER_FAST_MODEL = 'deepseek-flash'
$env:REPO_HEALER_STRONG_MODEL = 'deepseek-v4-pro'
$env:REPO_HEALER_EVAL_TOTAL_BUDGET_CNY = '3.00'
$env:REPO_HEALER_EVAL_PRESET_BUDGETS_CNY = '{"exp1_bm25_ast":0.10,"exp3_bm25_ast":0.88}'
.\.venv\Scripts\repo-healer.exe eval --dataset verified --live --image-mode fallback --workers 2 --preset exp3_bm25_ast --preset exp1_bm25_ast --instance-id psf__requests-1142 --instance-id pytest-dev__pytest-7571 --instance-id sympy__sympy-23950
```

[逐题结果与离线复验明细](cross-repo-410d2c4.json)包括版本、镜像、用量、费用、候选补丁摘要及逐项用例状态。原始结果保存在项目的 `eval_outputs/cross_repo_410d2c4/`，该目录由 Git 忽略。
