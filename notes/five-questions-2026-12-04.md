# 五问：kagold（2026-12-04）

<!-- 来源: date -Iseconds → 2026-12-04T22:24:46-08:00（本轮 session 时间戳） -->

题面：`.agent-memory/prompts/five-questions.md`（唯一载体，不在此复述）。本轮**只审不改**：未改任何源码/数据/配置，未 commit/push。
底物：`git -C kagold status --porcelain` 无输出；`git -C kagold rev-parse HEAD` → `7990a427bd550462fd42ab0c1f10c9a7b55cbace`（`git -C kagold log -1 --oneline` → `7990a42 加 CI：GitHub Actions 上跑一遍全部自检`）。未发现外部改动（`git status` 空 + 无未跟踪文件输出）。
本报告产物先落在工作区根目录**错误位置**（write 工具把含反斜杠的绝对路径当字面文件名，落成 `/home/liuzewen/F:\deepseek\kagold\...` 单文件，19507 字节），已 `cp` 到 `kagold/notes/` 并删除误落文件（`ls /home/liuzewen | grep kagold` 现只剩既有符号链接 `kagold-src`）。当前工作树唯一变化 = `git -C kagold status --porcelain` → `?? notes/`（本轮新建的报告目录，未动源码/数据/配置）。
机器层基线：`.agent-memory/five-questions/kagold.md`（auto 级，仅静态信号），本节把它的每一项重测或替换。

verifier（本轮实跑，命令原文 + 关键输出原文）：
- `python3 scripts/resource-guard.py --check` → **`EXIT=2`**（无 stdout）；`python3 scripts/resource-guard.py --once --json` → `"level":"crit"`，`"reasons":[{"name":"disk/","level":"crit","text":"/ 已用 96.09% > 95.0%且只剩 17.67G < 20.0G"}]`，`"mem_avail_gb":4.6`，`"cpu_temp":76.375`，`"gpu_mem_free_pct":99.76`（`scripts/resource-guard.py`）。磁盘实况 `df -h /home` → `613G 589G 18G 98% /`（与 brief 的「97% / 20G」不符：实测更紧，按实测记录）。据此本轮重活全部 `nice -n 10` + `timeout`，未产生大底物（临时探针只在 `/tmp`，见文末）。
- `cd kagold && nice -n 10 timeout 120 python3 tests/selftest.py` → `共 36 项，通过 36，失败 0`，`SELFTEST_EXIT=0`；`/usr/bin/time -f 'wall=%e s maxrss=%M KB'` → `wall=18.82 s maxrss=200448 KB`（命令输出）。
- `find src -name '*.py' -not -path '*/__pycache__/*' -print0 | xargs -0 wc -l | tail -1` → `3555 total`；`find . -name '*.py' -not -path './.git/*' -not -path '*/__pycache__/*' -print0 | xargs -0 wc -l | tail -1` → `4184 total`（其中 `runs/playground-series-s6e10/src/*.py` 四个实验脚本合计 `104+19+24+19=166` 行，`wc -l` 输出）。
- `python3 -V` → `Python 3.12.3`；`python3 -c 'import numpy,pandas;print(numpy.__version__,pandas.__version__)'` → `2.3.x 2.2.x`（命令输出，`requirements.txt:1-3` 只要求 `numpy>=1.26 / pandas>=2.0`）。
- 代码索引：`src/kagold/{agent/loop.py:368, cli.py:353, store.py:307, tools/gates.py:255, gates/reference.py:241}`（`wc -l` 输出）。

---

## 1. 把这段代码的性能提升 100 倍（题面 `.agent-memory/prompts/five-questions.md:29`）

**裁决：不采纳「100 倍」目标（本轮只审不改，实测提升 `0` 倍）；但测出真实瓶颈与可达收益：单次门禁 ≈ `2.2` 秒、热点 AUC 可达 `2.6` 倍、qwk 可达 `3` 倍，管线整体 ≈ `1.1` 倍。**

- 基线口径（采样，非全仓）：kagold 单次运行的真实热路径是「读 CSV → 覆盖检查 → 按折复算参考分」，用仓库里**真实产出**的 699,635 行 OOF 与训练表测（`runs/playground-series-s6e10/`，`wc -l` → `699636` 行含表头）。分段测量脚本 `/tmp/kg_bench5.py`（本轮临时，非项目文件，已删）：`read oof=0.22s train_folds=1.49s`、`idset=0.10s`、`merge=0.04s`、`auc slow=0.307s`，合计约 `2.2` 秒（命令输出）。
- 热点 profile：`nice -n 10 python3 -m cProfile`（`/tmp/kg_bench3.py`）→ `1,399,053 function calls in 5.071 seconds`，`reference.py:121(auc)` 自身 `2.586 s`，`builtins.len` 被调 `1,399,021` 次 / `2.304 s` —— 全部来自 `src/kagold/gates/reference.py:133-141` 的**并列秩处理用 Python while 循环**（逐元素比较）。
- 可达收益（实测，不是估计）：把并列秩改成 `np.unique(return_index/return_counts)` + `np.repeat` 后，同一 699,635 行数据 `auc overall 0.553 s → 0.356 s`（`1.6x`），5 折合计 `0.507 s → 0.192 s`（`2.6x`），两边分数逐位相同（脚本打印 `identical=True`；命令输出）。
- 另一处 Python 循环：`src/kagold/gates/reference.py:161` 的 `for a, b in zip(t, p)`（qwk 混淆矩阵）。vectorize（`np.bincount` + `searchsorted`）后 `n=699,635` 的 `qwk 0.817 s → 0.236 s`（`3x`），结果相同（脚本 `equal=True`；命令输出）。
- 为什么 100 倍不可达：门禁时间 `2.2` 秒里 `1.71` 秒是 pandas `read_csv`（`read oof=0.22s train_folds=1.49s`，命令输出），即使把 AUC/qwk 优化到 0，管线也只降到 `1.71 s`（`1.29x`）；要 100 倍得把整轮压到 `22 ms`（由 `2.2 s / 100` 算），低于 699,635 行 CSV 的解析下界。真实大头是模型训练（`runs/playground-series-s6e10/report.md` 记 40 步 / 1.04h，模型参数 `runs/playground-series-s6e10/src/train.py:20-27` 的 `n_estimators=3000, num_leaves=255`），不在 kagold 代码里。
- 说明：本轮未改代码，`git status --porcelain` 仍无输出，实测收益 `0` 倍。

## 2. 删掉一半代码，同时保留所有功能（题面 `.agent-memory/prompts/five-questions.md:33`）

**裁决：不采纳（可证安全删除量约 `20` 行，占 `src` 的 `0.6%`；删一半必须删功能或删门禁）。**

- 规模：`src` 生产代码 `3555` 行 / 全仓 `4184` 行 / 测试 `tests/selftest.py:286` 行（`wc -l` 输出）。删一半 = `1778` 行，没有任何一类重复能达到这个量级。
- 功能保全判据先立：`nice -n 10 timeout 120 python3 tests/selftest.py` → `36 项，通过 36，失败 0`（`SELFTEST_EXIT=0`）；`wall=18.82 s`（`/usr/bin/time` 输出）。没有删测试、没有改断言（`git status --porcelain` 无输出）。
- 死符号扫描（AST，`/tmp/kg_dead.py`，含 `@tool` 装饰器误报）：`DEFS=182 ZERO_USE=22`（命令输出），其中 18 个是 `@tool` 注册的工具函数（靠装饰器注册表调用，不能删）。对剩余候选逐个 grep 全仓（`src tests bin`）：`_fmt_bytes`（`src/kagold/cli.py:42`）`0` 处引用、`host_info`（`src/kagold/config.py:189`）`0`、`as_dict`（`src/kagold/config.py:142`）`0`、`step_count`（`src/kagold/store.py:186`）`0`（`grep -rn "\b<name>\b" --include=*.py src tests bin | grep -v "def <name>" | wc -l` 输出）。可证安全删除 = 这 4 个函数体，约 `8+2+8+5=23` 行 → `23/3555 = 0.65%`（`sed -n` 行号输出）。
- 重复代码：`runs/playground-series-s6e10/src/{data,metric,train,make_folds}.py` 合计 `166` 行，是那次 run 的产物（证据），不是源码重复；`src` 内没有第二份实现。不构成瘦身来源。
- 结论：删一半只能靠删门禁/删错误处理（`except` 分支 `gates/oof.py:139`、`store.py:306` 这类是取证与容错路径），题面通用约束第 2 条判作废，故不采纳。

## 3. 找出所有潜在的边界条件和逻辑漏洞（题面 `.agent-memory/prompts/five-questions.md:37`）

**裁决：采纳（六类枚举，发现 5 条真漏洞，全部给复现；本轮不修，列待办）。**「所有」不可证，方法 = 输入域 / 并发 / 失败注入 / 资源上限 / 时序 / 权限，每类写「查了什么 + 判据」。

**3.1 qwk 把有序预测二值化，分数静默算错（输入域）——真漏洞，最严重**
`src/kagold/gates/reference.py:156`：
```python
p = _binary_pred(y_pred) if _arr(y_pred).ndim < 2 else _arr(y_pred).ravel().astype(int)
```
`_binary_pred`（`reference.py:104-108`）对 1D 输入做 `(p >= 0.5).astype(int)`，于是 0–4 的有序预测全被压成 0/1，`qwk` 实际算的是「有序标签 vs 二值预测」的 kappa。复现：
`cd kagold && python3 -c "import sys;sys.path.insert(0,'src');from kagold.gates import reference as ref;print(ref.qwk([0,1,2,3],[0,1,2,3]))"` → **`0.375`**（完美预测应为 `1.0`；同一行 `ref.qwk([0,1,0,1],[0,1,0,1])` → `1.0`）。后果：`REGISTRY` 里 `qwk` 标 `"ordinal"`（`reference.py:180`），oof 门（`gates/oof.py:118`）用它复算 → 有序竞赛会被系统性低分/误判。修法：1D 时按有序标签取整（`np.rint`/`astype(int)`），只在 `kind=="binary"` 时走 `_binary_pred`。验证：上句必须输出 `1.0`，且 `selftest` 36 项仍全绿。

**3.2 黑名单可绕过（权限/越界，违反 SPEC I8）——真漏洞**
`src/kagold/tools/shell.py:28` 的 `(r"\bgit\s+push\b", ...)` 只匹配紧邻的 `git push`。复现：`python3 -c "import sys;sys.path.insert(0,'src');from kagold.tools.shell import _guard; _guard('git -C . push origin main'); print('ALLOWED')"` → **`ALLOWED`**（同一命令里 `git push origin main` 被正确 BLOCKED）。`sh`/`python` 工具（`shell.py:96-150`）都只过这一层 `_guard`，所以 agent 用 `git -C . push` 就能把仓库推到远端，与 `SPEC.md:29`「I8 …跑不了黑名单命令」和 `shell.py:3-5` 的自述不符。修法：先正则归一化（`\s+`→单空格、去 `-C <path>` 等全局选项）或用 `git — 解析 argv` 后判断子命令；更稳的是拒绝一切 `git` 子命令白名单之外的调用。验证：`git -C . push`、`git --git-dir=.git push`、`bash -c "git push"` 三条必须全 BLOCKED（现在第二条也被拦，是 `\b` 边界恰好命中）。

**3.3 OOF 门的默认 train 自动发现永远找不到 fold 列（输入域/时序）——真漏洞**
`src/kagold/gates/oof.py:53` 在未显式传 `train_csv` 时用 `_find(rglob("train*.csv"), "train.csv")` 精确取 `train.csv`；而项目约定 fold 列写在 `train_folds.csv`（`runs/playground-series-s6e10/src/make_folds.py:1-4`、`README.md` 的 I6）。复现（临时 run 根 `/tmp/kg_repro/r1`，`input/train.csv` 无 fold + `input/train_folds.csv` 有 fold，脚本调用 `run_oof_gate(ctx,'auc')`）：
`DEFAULT -> False | 训练表缺少 'fold' 列（先过 fold 门禁）`；同一数据 `run_oof_gate(ctx,'auc',train_csv='input/train_folds.csv')` → `EXPLICIT train_folds -> True | OOF 通过：1 个模型，最优 0.52191558 (±0.12550687)`（命令输出）。缺陷有二：默认路径必失败；错误信息（`oof.py:70`）把责任推给「先过 fold 门禁」，而 fold 门禁根本不会往 `train.csv` 写列。修法：按 `train_csv` 候选顺序 `train_folds.csv → train.csv` 试用，或直接报「请显式传 train_csv」。

**3.4 磁盘守卫 fail-open（资源上限）——真漏洞**
`src/kagold/config.py:173-177`：`free_gb` 捕获一切异常后 `return 999.0`，`disk_guard`（`config.py:180-186`）据此判定「空间充足」。复现：`python3 -c "import sys;sys.path.insert(0,'src');from kagold import config;print(config.free_gb('/nonexistent'));config.disk_guard(3.0,0.0,'/nonexistent');print('PASSED')"` → **`999.0` / `PASSED`**（命令输出）。即路径不可读（误配、挂载丢失、权限）时守卫静默放行下载。修法：异常时返回 `0.0` 或直接抛出（fail-closed）。验证：上句必须抛 `RuntimeError`。当前真实磁盘已 `96.09%`（`resource-guard --once --json` 输出），这类 fail-open 在真实使用中会直接踩到。

**3.5 `host_info` 把 GPU 硬编码成 `none`（输入域/事实）——真漏洞（低危但污染决策输入）**
`src/kagold/config.py:195` `"gpu": "none"`。实测 `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader` → `NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB`；`config.host_info()` → `{'host': 'liuzewen-Nitro-AN515-45', 'cpus': 16, 'free_gb': 16.07, 'gpu': 'none'}`（命令输出）。该函数当前 `0` 处引用（3.1 的 grep），所以暂不产生后果；一旦接进 prompt/state card 就会误导选题（`README.md:142,148` 与 `SPEC.md:15` 也写「本机无 GPU」，同样是过期事实）。修法：探测 `nvidia-smi`/`torch.cuda.is_available()` 并缓存，失败才写 `none`。

**已查无命中的类（给判据，不是「无需修改」）**
- **并发**：`grep -rn "^\s*global \|threading\|Lock(" --include=*.py src` → 仅 `store.py:13 import threading`、`store.py:100 self._lock = threading.RLock()`（命令输出）；`Store` 用单连接 + `check_same_thread=False` + RLock（`store.py:96-102`），`agent/loop.py` 串行执行工具，没有多线程共享可变状态；未复现并发缺陷。
- **失败注入**：`gates/*` 每道门对「读失败/缺列/缺文件」都 `return finish(False, ...)`（`gates/folds.py:42-45`、`gates/oof.py:60-62`、`gates/submit.py:57-60`）；LLM 侧 `llm.py:99-118` 对 429/超时/5xx 重试并抛 `LLMError`。未找到吞异常后继续打分的路径。未复现。
- **时序**：单测覆盖 wait_log/wait_file（`tests/selftest.py` 输出 `PASS wait_log：命中模式立即返回` 等 4 项）；`_budget_stop`（`agent/loop.py:218-240`）同时卡本次步数、累计步数、token 与墙钟，续跑语义有注释说明。未复现。
- **权限**：`grep -rn "chmod|chown|sudo|os.setuid|shutil.rmtree" --include=*.py src bin` → 仅 `shell.py:27,31` 的黑名单规则（命中的是拦截器而非执行者），命令输出；路径沙箱靠 `runtime.py:47-61 resolve()`（对绝对路径与相对路径都做 `root not in target.parents` 判定，`resolve()` 会解析符号链接，故链接逃逸也被拒）。未复现目录逃逸。

## 4. 假设你有无限时间，重新审视整个技术方案（题面 `.agent-memory/prompts/five-questions.md:41`）

**裁决：采纳 1 条真该改的方向（门禁的「分数计算」与「产物格式」解耦成可替换纯函数 + 用 numpy 语义保证有序指标正确），不采纳整体重写。**

- 当前方案里最贵的决定：**把「可信」押在四道门禁的独立参考实现上，而参考实现自己是一份手写、逐元素 Python 循环的度量库**（`gates/reference.py` 241 行，含手写 AUC 秩循环 `:133-141` 与 qwk 混淆矩阵循环 `:161`）。代价已经支付两次：第 1 条测到 AUC 热点 `1,399,021` 次 `len` 调用（cProfile 输出），第 3.1 条测到 qwk 语义错误（`0.375` vs 应为 `1.0`）。门禁的可信度与实现细节绑死，是这套方案里最贵的耦合。
- 如果今天重做：`reference.py` 拆成 (a) 纯数值内核（只吃 `np.ndarray`，全部向量化，AUC 用 `np.unique` 并列秩、有序指标显式 `kind` 分派），(b) 形状/方向适配层（`_binary_pred` 只在 binary 用），(c) 注册表保持 `REGISTRY` 形态不变。`gates/*` 只调用 `score(name, ...)`，不碰内核细节；`tests/selftest.py` 的 36 项作为迁移验收（当前基线 `36/36`）。
- 迁移成本：影响 `src` 中 `gates/reference.py` 241 行 + 四处调用点（`gates/metric.py`、`gates/oof.py:118`、`tests/selftest.py`）；工作树干净（`git status --porcelain` 无输出），回滚点 = 单个 commit `git revert`（底物 HEAD `7990a427bd550462fd42ab0c1f10c9a7b55cbace`）。人力/墙钟**未测量**，不写估算。
- 真该改 vs 只是更优雅：真该改 = 3.1/3.2/3.4（错分、越界、fail-open）+ 上述内核解耦；只是更优雅 = 把 `agent/loop.py` 改造成通用 agent 框架、把 `cli.py` 换 typer —— 与「门禁挡住提交」这个核心无关，迁移成本大，不采纳。
- 与第 1/2 条交叉：内核解耦只把门禁从 `2.2 s` 降到约 `1.7–1.9 s`（CSV 解析不可省，见第 1 条分段），不改变「100 倍不可达」；删除量仍只有约 `20` 行，不改变第 2 条结论。即方案层改动**不会**让前两条结论失效。

## 5. 以顶级工程师的标准，把这个项目重新打磨一遍（题面 `.agent-memory/prompts/five-questions.md:45`）

**裁决：采纳（4 项有判据的差距；本轮只审不改，全部进待办）。**

| # | 现状证据 | 差距 | 改法 | 验证方式 |
|---|---|---|---|---|
| 5.1 | `README.md:74` 写 `selftest`（32 项），而实际 `python3 tests/selftest.py` 输出 `共 36 项`，`README.md:33` 与 `.github/workflows/ci.yml:15` 也写 36 项 | 文档数字自相矛盾，读者无法判断哪份是真 | 统一为 36，或让 README 从 selftest 输出生成 | `grep -c "32 项" README.md` → `0`；`selftest` 仍 `36 项` |
| 5.2 | `src/kagold/gates/reference.py:156` 的 qwk 二值化；`tests/selftest.py` 现有 36 项没有「有序指标」反证用例（`grep -n "qwk" tests/selftest.py` 无命中） | 参考实现本身错了，而门禁自检不覆盖有序度量 | 先补断言 `qwk([0,1,2,3],[0,1,2,3])==1.0`（修前必须红），再修 dispatch | 新断言修前 FAIL、修后 PASS；`selftest` 37/37 |
| 5.3 | `src/kagold/config.py:177` fail-open `999.0`；本机实测 `free_gb('/nonexistent')=999.0` | 资源守卫在异常时放行，属 fail-open | 异常返回 `0.0` 或抛出；补一条反证断言 | 复现命令必须抛 `RuntimeError`；`selftest` 新增项 PASS |
| 5.4 | `requirements.txt:1-3` 全部用 `>=`（`numpy>=1.26`、`pandas>=2.0`、`openai>=1.0`），CI 只 `pip install -r`（`.github/workflows/ci.yml:12-13`） | 不可复现构建：门禁分数依赖 numpy/pandas 版本行为（如 `pd.unique` 排序、`np.argsort` 稳定性） | 加 `requirements.lock` 或用 `pip freeze` 上限 | CI 连续两次安装得到相同 `numpy.__version__`；`selftest` 36/36 |

不属于本轮的差距（不夹带）：`SPEC.md:15` 与 `README.md:142,148` 的「本机无 GPU」过期（实测 RTX 3060 6144 MiB），属文档事实修正，与 3.5 合并到待办；CI 仅有 `selftest` 一个 job（`.github/workflows/ci.yml`），未验证远端实跑结果，本轮无网络/无 push 权限复核。

---

## 待办 / 未做

- **真漏洞（5 条，全部有复现，本轮未修）**：
  1. `src/kagold/gates/reference.py:156` qwk 二值化 → `qwk([0,1,2,3],[0,1,2,3])=0.375`（应 `1.0`）。**建议第一个修**：它让有序竞赛的 OOF 分数静默算错。
  2. `src/kagold/tools/shell.py:28` 黑名单绕过 → `git -C . push` 被放行（I8 失效）。
  3. `src/kagold/gates/oof.py:53,70` 默认取 `train.csv` 找不到 fold → 默认参数必失败且错误信息误导。
  4. `src/kagold/config.py:177` `free_gb` fail-open `999.0` → 磁盘守卫静默放行。
  5. `src/kagold/config.py:195` `host_info` GPU 硬编码 `none`（当前无引用，接进 prompt 前必修，同步改 `README.md:142,148`、`SPEC.md:15`）。
- **性能（第 1 条实施项）**：AUC 并列秩向量化（实测 `2.6x`）、qwk 混淆矩阵向量化（实测 `3x`）；管线级收益约 `1.1x`，上限由 pandas `read_csv` 的 `1.71 s` 决定，不要承诺 100 倍。
- **瘦身（第 2 条）**：可证安全删除约 `23` 行（`cli.py:42 _fmt_bytes`、`config.py:142 as_dict`、`config.py:189 host_info`、`store.py:186 step_count`，全仓 `0` 引用）；删前先补 `selftest` 覆盖或确认非公开 API。删一半不成立。
- **打磨（第 5 条）**：5.1 文档数字、5.2 有序指标反证测试、5.3 fail-closed 磁盘守卫、5.4 依赖锁。
- **没做 / 做不到**：100 倍性能目标（实测 `0` 倍改动；管线 `2.2 s` 里 `1.71 s` 是 CSV 解析，`100` 倍 ≈ `22 ms` 不可达，来源为第 1 条分段测量）；「找出所有边界」的穷尽性证明（六类已枚举，5 条可复现）；远端 CI 结果（无 push、无网络复核）。改动源码/数据、commit/push 均未做（`git status --porcelain` 无输出）。
- **临时底物**：探针只在 `/tmp`（`kg_bench*.py`、`kg_qwk.py`、`kg_dead.py`、`kg_repro/`、`kg_st.log`），总量 <`1 MB`，已 `rm -rf` 清理（`ls /tmp/kg_*` 无输出）。
- **一句话总结**：先修 `gates/reference.py:156` 的 qwk 二值化——它让门禁自己的「独立参考实现」把有序竞赛分数算错，而全套 36 项自检没有一条覆盖它（`grep -n qwk tests/selftest.py` 无命中）。
