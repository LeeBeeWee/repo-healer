# SWE-bench Verified 固定样本

[`verified.jsonl`](verified.jsonl) 取自 [SWE-bench 官方 Verified 数据集](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified) 的 `default` 配置、`test` 划分，固定到[提交 `78f471bf655a3137b2e8a75af1501690ec009ec3`](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified/tree/78f471bf655a3137b2e8a75af1501690ec009ec3)。下载时逐页核对了 Hugging Face Rows API 的 `X-Revision`，入选记录均无截断字段。

| 上游仓库 | 版本 | 题数 |
| --- | --- | ---: |
| [pallets/flask](https://github.com/pallets/flask) | 2.3 | 1 |
| [psf/requests](https://github.com/psf/requests) | 1.1 | 1 |
| [pytest-dev/pytest](https://github.com/pytest-dev/pytest) | 5.0、5.1、5.2、5.4、6.0、6.2、7.2 | 7 |
| [sympy/sympy](https://github.com/sympy/sympy) | 1.9 至 1.12 | 15 |

这 24 题适合在同一固定样本上比较消融实验。样本偏向 SymPy，结果不能外推为完整 500 题的官方得分。

## 选题与核验

每题只涉及一个测试模块，原始 `FAIL_TO_PASS` 和 `PASS_TO_PASS` 均非空，合计分别有 34 和 794 条测试记录。选题排除了测试标识明显残缺或无法唯一确定模块的记录。保留原始 pytest 节点标识和 SymPy 的短函数名，后者在 `test_patch` 指定的模块内匹配。

初次整理时已按各题的 `base_commit` 读取上游测试文件，逐段比对并应用测试补丁，再用 Python AST 核对函数和类方法。828 个标识均能对应唯一的函数或方法。这项静态检查未执行上游代码，参数化用例的收集、依赖环境和运行结果仍需在目标容器中验证。

## 字段与复现

原样保留 `instance_id`、`repo`、`version`、`base_commit`、`environment_setup_commit`、`image`、`problem_statement`、`test_patch`、`FAIL_TO_PASS` 和 `PASS_TO_PASS`。额外字段 `gold_files` 从参考补丁的文件头提取，只用于计算定位召回率。文件中不包含参考修复补丁、提示或上游执行脚本。

评测直接加载本地 JSONL。只有重新生成样本才需要联网，在项目根目录执行以下命令。

```powershell
.venv\Scripts\python.exe scripts\refresh_verified.py
Get-FileHash -Algorithm SHA256 src\repo_healer\eval\datasets\verified.jsonl
```

[重建脚本](../../../../scripts/refresh_verified.py) 固定了题号和行顺序。如果上游版本变化、缺题、重复或字段截断，脚本会停止写入。UTF-8、LF 行尾的生成文件 SHA-256 为 `290cd87047464cf5458ddfee94c7981d4dc45a005e8f6c385e5fb5cc4f67748e`。
