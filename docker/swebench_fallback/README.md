# SWE-bench Verified 轻量回退镜像

这些 Dockerfile 只面向[随项目提供的 24 道题](../../src/repo_healer/eval/datasets/verified.jsonl)。每道题对应一个源码提交，同一仓库的不同题目可以共享基础镜像和依赖层。构建只浅拉取选中的提交，不下载完整提交历史。

## 选择题目

在 RepoHealer 根目录打开 PowerShell。下面两条命令只读取本地清单，无需 Docker 和网络。

```powershell
.venv\Scripts\python.exe docker\swebench_fallback\build.py --list
.venv\Scripts\python.exe docker\swebench_fallback\build.py --dry-run pallets__flask-5014 psf__requests-1142
```

确认允许下载后再运行构建。首次构建需要 Linux 容器环境，并会访问 Python 基础镜像仓库、Debian 软件源、PyPI 和 GitHub。构建上下文限定在本目录。无需提供模型 API Key。

```powershell
.venv\Scripts\python.exe docker\swebench_fallback\build.py --build pallets__flask-5014
```

多道题用空格分隔。省略 `--build` 仅显示计划。脚本会先检查所有题目 ID，遇到未知 ID 时不执行任何构建。评测时选择相同的题目和 `fallback` 镜像模式，或用 `auto` 优先匹配本地官方镜像。评测进程不会自动构建或拉取镜像。

## 镜像约定

pytest 的浅克隆不包含 setuptools-scm 所需的版本标签。构建脚本从题目清单读取主次版本号，如缺少 `src/_pytest/_version.py`，就生成带提交号的本地版本标识和 pytest 7.2 导入时需要的 `version_tuple`。这个标识仅用于加载源码，不能代替正式发布版本。评测器在导出提交后单独复制该文件，题目源文件和测试仍来自指定提交。

| 仓库 | 清单版本 | Python | 测试依赖 |
| --- | --- | --- | --- |
| `pytest-dev/pytest` | 5.0、5.1、5.2、5.4、6.0、6.2、7.2 | 3.9 | 直接运行当前提交的 pytest，配套 pluggy 0.13.1 和 mock |
| `psf/requests` | 1.1 | 3.9 | 使用仓库内置的 HTTP 和编码库，仅运行清单中的本地用例 |
| `pallets/flask` | 2.3 | 3.11 | Werkzeug 2.3、Jinja2 3.1 和 Flask 测试依赖 |
| `sympy/sympy` | 1.9 至 1.12 | 3.9 | mpmath 1.3.0 和 pytest 7.2.2，#21612 的 LaTeX 解析另需 antlr4-python3-runtime 4.7.2 |

镜像标签格式为 `repo-healer-<仓库名>:<base_commit 前 12 位>`，例如 `repo-healer-flask:7ee9ceb71e86`。构建时使用完整 40 位提交号，检查 `/testbed` 的 HEAD、源码导入路径、`python -m pytest --version`、`git archive HEAD` 和工作区状态。依赖安装在镜像的 Python 环境中。评测时独立工作区挂载到 `/testbed`，`PYTHONPATH=/testbed/src:/testbed` 让测试读取当前补丁。

回退镜像按历史版本选取依赖，适合隔离、断网的本地评测。系统包、Python 补丁版本和可选依赖可能与官方环境不同。构建检查通过仅表明环境可启动，题目通过情况仍以实际执行的 `FAIL_TO_PASS` 和 `PASS_TO_PASS` 为准。比较实验时请固定镜像模式并保留实际镜像标签。依赖选取参考 [SWE-bench 的 Python 环境配置](https://github.com/SWE-bench/SWE-bench/blob/2f621d545de944b174bf81894d9d11936b5bb8ae/swebench/harness/constants/python.py)、[Flask 测试依赖](https://github.com/pallets/flask/blob/7ee9ceb71e868944a46e1ff00b506772a53a4f1d/requirements/tests.txt)和 [pytest 早期版本依赖](https://github.com/pytest-dev/pytest/blob/cb828ebe70b4fa35cd5f9a7ee024272237eab351/setup.py)。
