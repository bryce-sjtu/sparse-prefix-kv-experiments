# SGLang 稀疏前缀 KV 回载实验

**950 上先跑完已排队的 GLM-5.3，再用修复包单独跑 HY4。** 新包保留 HY4 已融合的 `gate_up_proj.weight` 参数名，避免重复改名。真实权重加载仍需在 950 上验证。两组均由后台线程逐层提交 BF16 Indexer K，主 KV 保持 FP8。

1. **GLM-5.3** 继续使用原包和 `results/950/night-glm53`，目标 163 条。保留首次双模型队列的 `results/950/night` 供排查，前三条结果单独保存。
2. **HY4** 按[内网更新](EXPERIMENTS_950.md#内网更新)复用旧包生成新目录，再按[单独补跑 HY4](EXPERIMENTS_950.md#hy4-修复验证)运行。使用 `results/950/night-hy4`，首批 3 条计入 183 条全量。每条请求在 main 和 dev 各计时 5 次。

从零开始跑两个模型时，可用[双模型完整队列](EXPERIMENTS_950.md#双模型完整队列)。默认顺序如下。

| 优先级 | 任务 | 输出 |
|---|---|---|
| 1 | 单卡字节检查、GLM 前 3 条、[HY4 W4A4 检查](EXPERIMENTS_950.md#hy4-修复验证)、HY4 前 3 条 | 首批配对、启动错误和校验日志 |
| 2 | 先跑完 GLM，再跑完 HY4，首批各 3 条计入全量 | 每批更新累计 TTFT、首 token 一致率、选行量和提交耗时 |
| 3 | 两个模型的代表请求分别交换执行顺序、测试 8192 和 4096 行分块 | 各自独立的配对报告 |
| 4 | 1、2、4、8 个进程的传输微基准 | Host 提交和含设备同步的耗时 |

在对应离线包目录运行 `bash run.sh overnight950 --status --out results/950/night-hy4` 查看 HY4 进度，GLM 单模型队列用 `--out results/950/night-glm53`。双模型队列默认目录是 `results/950/night`。使用相同环境和启动命令可续跑。可设置 `--hours`，脚本会在请求之间检查时限。

只比较两个支持层间计算与传输重叠的方案，分别是 **main 逐层全量 SDMA** 和 **dev 按 Top-K 稀疏回载**。`smoke` 和 `full` 都只启动这两组，不运行旧的全层 H2D 基线。[revisions.json](revisions.json) 固定 [官方 SGLang](https://github.com/sgl-project/sglang) 的 main 和 [开发分支](https://github.com/bryce-sjtu/sglang/tree/dev) 的两个提交。每次运行在临时源码副本里应用兼容改动，并保存 `compat.diff`。

> **请重新打包，停用旧的 ACL 对照包。** 旧包会自行设置子进程的 Host 后端，仅在终端导出 `none` 无法修正旧包。曾出现整机失联的节点需由运维确认健康后再使用。切换传输路径尚未经过本版实卡验证，原故障的根因仍待确认。

两个分组均使用 `kernel_ascend`、`page_first_kv_split` 和 `SGLANG_HICACHE_HOST_MEM_BACKEND=none`，Host 池使用普通锁页内存。两侧写回沿用 `transfer_kv_dim_exchange(impl="aclrt")`。下表适用于 950 的 `--indexer bf16`。两侧的 Indexer K 均由 CANN Runtime 的 `aclrtMemcpy2dAsync` 搬运。

| 路径 | main + SDMA 适配 | dev |
|---|---|---|
| 预热写回 D2H | 全层整页 SDMA | 同左 |
| Indexer K | 每层主 KV 提交后复制该层的 Indexer K，再记录本层事件 | 同一套页段和层槽位映射，只复制该层的 Indexer K，再记录本层事件 |
| 主 KV | 每层搬运全部命中页 | 按 Top-K 选行，独立流执行分组提交和逐层 scatter |
| 计算流等待 | 本层的联合完成事件 | 本层 Indexer K 事件，随后在 attention 前等本层主 KV |

[兼容脚本](benchmarks/compat.py) 保留固定 main 的 Host 布局和 L2 传输流，在两组的传输入口接入 [后台线程](benchmarks/background_h2d.py) 和 [SDMA 适配器](benchmarks/layer_sdma.py)。950 使用 `--indexer bf16` 时，每次 L2 提交只计算一次物理页段。源、目标页号都连续递增才合并。每层复用上游的层视图，用 Host 实际页跨度作为源 pitch、单页有效字节数作为目标 pitch、段内页数作为 height，向当前 H2D 流异步提交。主 KV 和 Indexer K 使用各自的层槽号。单段、78 层且每层有 Indexer K 时共 156 次二维调用。碎片会增加调用数。910 与原生量化 Indexer 继续使用原有逐层适配。

950 BF16 的 dev 在每个请求上保存逐层事件。复用 Top-K 的层也按层等待，紧凑存储下没有物理槽位的层不复制 Indexer K。全层尾事件用于释放 Host 页、异常回退和补齐。稀疏主 KV 使用独立的传输流，首组可以在后续层的 Indexer K 仍在传输时入队。前台提交一次任务后即可进入 forward。每层先等后台记录本层事件，再由计算流等待该事件。最后一层的事件和整批完成通知分别保护计算和缓存回收。910 和 950 原生量化 Indexer 的 dev 沿用整批回载。

950 BF16 的 dev 在 Top-K 产生后异步回传掩码。独立的主 KV 线程等待掩码、选行并排队整组拷贝，前台可以同时提交独立的 Q 投影。每个 Top-K 组复用一份设备暂存。950 默认每块最多 16384 行，910 默认 4096 行。可用 `--chunk-size 4096`、`8192` 或 `16384` 对照，只影响 dev 主 KV。

报告中请标注 `main + background per-layer SDMA` 与 `dev + background selective restore`。逐层 SDMA 会增加主机提交次数。两组均允许计算和后续层搬运交叠，实际重叠时间需通过设备时间线确认，结果不能直接代表官方默认 AIV 路径。

本仓库只保存脚本、配置和版本号。输入、权重、日志、源码归档和实验结果均保留在本地。这里没有任何实卡性能结论。

| 目标 | 配置 | 模型与精度 | 验证范围 |
|---|---|---|---|
| [910 A3](configs/ascend_910/profile.json) | 双芯片卡，TP16 | GLM-5.3 W4A8 ModelSlim，INT8 主 KV，INT8 Indexer K 与 FP16 scale | 已加入空分片校验，仍需在 A3 上验证 |
| [950 A5](configs/ascend_950/profile.json) | TP8 | GLM-5.3 和实验性 HY4，FP8 主 KV，原生或 BF16 Indexer K | 仅在已确认健康的节点上执行 |

## 1. 开发机上检查和打包

使用 Python 3.10+、NumPy、Git、Bash 和 tar。仓库根目录执行下列命令。自测使用合成数据，无需权重或设备。安装 PyTorch 后会额外检查 CPU 张量逐层搬运结果。源代码适配测试在带有两份 SGLang 归档的离线包中运行。

```bash
bash run.sh selftest
git clone --branch dev https://github.com/bryce-sjtu/sglang.git ../sglang-dev
python3 scripts/package.py --sglang ../sglang-dev --inputs /path/to/inputs
# 同时导出两组模型输入时用下面这条替换上一条
python3 scripts/package.py --sglang ../sglang-dev --inputs /path/to/inputs --model both
```

已有 SGLang 仓库且包含两个固定提交时，可以直接指定其路径。输入目录可以沿用旧对照包的 `inputs/`。默认导出 GLM-5.3，加入 `--model both` 可同时携带 HY4。若只有历史 A 组的原始 CSV 和 token 文件，可先用以下命令在本地生成相同结构。

```bash
python3 scripts/prepare_inputs.py --model glm53 --csv /path/to/requests_full.csv --tokens /path/to/token_ids
```

每个模型的目录包含 `cases.json` 和按 case 命名的一维 `.npy`。清单记录 case、history、suffix、sha256 四个字段。GLM-5.3 有 163 条，HY4 有 183 条。打包脚本从三个 Git 提交导出代码，校验全部请求和两份源码归档，运行自测，输出到 `dist/`。同版本包已存在时不会覆盖。离线包包含真实输入，请只在获授权的环境流转。

## 2. 在已分配的服务器上执行

传入压缩包和相邻的校验文件。在对应 CANN、驱动、torch_npu、sgl-kernel-npu、DeepEP 环境下解包。权重需为本地可信 checkpoint，运行器使用 `--trust-remote-code`。命令中的路径和设备号是示例。

```bash
BUNDLE=prefix-kv-glm53-xxxxxxxxxx  # 替换成压缩包去掉 .tar.gz 后的名字
sha256sum -c "$BUNDLE.tar.gz.sha256"
tar -xzf "$BUNDLE.tar.gz"
cd "$BUNDLE"
bash run.sh verify
bash run.sh selftest
bash run.sh plan --target 910
```

以下命令以 910 为例。已有完整运行环境时可以跳过 `source`。按实际情况设置 `PYTHON_BIN` 和 `CANN_ENV_SCRIPT`。先只分配一个空闲逻辑 NPU，运行选行、decode 补齐和写回往返的字节测试。这一步不加载权重。

```bash
source configs/ascend_910/env.sh
export ASCEND_RT_VISIBLE_DEVICES=0
bash run.sh bytes --target 910
```

确认两项都通过且无跳过后，再在独占的 TP16 机器上进行真实请求实验。每个 rank 默认保留 16 GiB Host 池，16 个 rank 合计约 256 GiB，另需为加载权重和通信留出空间。先核实空闲内存、锁页限额和设备映射。双芯片机按逻辑编号除以 2 得到物理卡号，余数为芯片号。若设备映射不同，请先调整检查逻辑。

```bash
export GLM53_MODEL=/path/to/glm53-w4a8
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
bash run.sh imports --target 910
bash run.sh smoke --target 910
cat results/910/smoke-native/glm53/summary.json
```

`imports` 只检查参数和依赖导入。示例中的 `smoke` 回放 cd-311，历史长度 101248，后缀长度 99。确认 `complete` 为真且配对数为 1 后，再按需执行全量实验。

```bash
bash run.sh full --target 910
bash run.sh report --out results/910/full-native
```

### 950 的 GLM-5.3 对照

在新包根目录执行。先运行 `verify`、`selftest`，确认 `plan` 输出 `Host backend: none (both arms)` 和 `main H2D: memcpy2d_async`。请使用新结果目录。可通过 `AB_VENDOR_DIR` 指定自定义算子目录。950 单卡字节测试还会用真实的二维 SDMA 接口检查跨层跨度、乱序页、紧凑 Indexer K、未选中的页与逐层事件。

```bash
bash run.sh plan --target 950 --indexer bf16 --cases cd-311 --repeats 1
source configs/ascend_950/env.sh
export ASCEND_RT_VISIBLE_DEVICES=0
bash run.sh bytes --target 950
bash run.sh bytes --target 950 --indexer bf16
```

两项 dev 测试、`PASS: page-first asynchronous 2D SDMA` 和 `PASS: background full, Indexer K and sparse main KV, host released` 均通过后，使用已分配的 8 个设备。先检查导入，再回放一个 GLM-5.3 请求。每个 rank 默认申请 16 GiB Host 池，另需为权重、通信和系统预留内存。

```bash
export GLM53_MODEL=/path/to/glm53
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash run.sh imports --target 950 --indexer bf16
bash run.sh smoke --target 950 --indexer bf16
cat results/950/smoke-bf16/glm53/summary.json
```

仅 950 支持 `--indexer bf16`，主 KV 保持 FP8。HY4 需要带两份输入的新版包。两组都应用 ModelSlim 的 RMSNorm 关键字传参修正和 HY4 的 MoE 适配。导入预检不构造模型，HY4 的门控、sink 和量化 attention 接口仍需实卡验证。

对于带正数 `swiglu_limit=L` 的 HY4 W4A4 路由专家，保留非融合 W13，按 `SiLU(min(gate, L)) * clamp(up, -L, L)` 计算。中间计算使用 FP32，结果转回 W13 的输出类型，交给 W2 原生的 MXFP4 动态量化。保留模型配置中的 L，不改共享专家或 GLM。额外的激活计算和临时张量可能影响绝对耗时与峰值显存。两组使用同一实现。

```bash
export HY4_MODEL=/path/to/hy4
bash run.sh imports --target 950 --indexer bf16 --model hy4
bash run.sh smoke --target 950 --indexer bf16 --model hy4
# GLM-5.3 三条不同选行量的请求，各 5 轮
bash run.sh full --target 950 --indexer bf16 --model glm53 \
  --cases cd-311,cd-85,lb-66ebd3ba5a08c7b9b35e0446 --repeats 5 \
  --chunk-size 16384 --out results/950/glm53-3cases-16k
bash run.sh report --out results/950/glm53-3cases-16k
```

运行器在启动前检查设备进程。设备占用或无法确认空闲时会退出。这项检查不能代替调度器的独占分配。脚本不会终止其他用户的进程、重置设备或清理系统缓存。遇到整机失联、复位等异常应暂停实验并联系运维。

## 3. 如何解读结果

- 每条请求先写入历史前缀，再淘汰本引擎的设备缓存，保留 Host 副本。回放要求 Host 命中等于历史长度，HBM 命中为零。每次生成一个 token，计时不包含后续 decode。
- 核对 `manifest.json` 中的 `host_backends`、`main_h2d` 和 `chunk_size`。950 BF16 的 `summary.json` 应显示 `page-first per-layer SDMA (paired runs)`。每条记录的 `warmup_sdma_writes` 给出各 rank 预热时成功提交的 D2H 次数。
- main 的 `layer_copies` 记录每层事件前提交的组件数。950 BF16 另记 `page_runs` 中的总页数、连续段数、二维 Runtime 调用数和首层提交耗时。`layer_waits` 应依序覆盖全部层。单次全层 H2D 或空回调会导致检查失败。
- `paired.csv` 的 `main_submit_ms_slowest_rank` 在 950 BF16 下是每轮最慢 rank 后台提交耗时的中位数，不包含显式设备同步。`dev_mean_main_chunks` 按实际组行数和块上限计算，`dev_main_fraction` 按组层数加权，仅计主 KV。
- 950 BF16 需要 `background_h2d=true` 和 `index_h2d=per_layer_2d`。前台派发、后台提交和首层等待时序见 [夜跑指标说明](EXPERIMENTS_950.md#如何判断前台是否提前返回)。dev 的 `index_waits` 逐层记录 Indexer K 等待，`layer_waits` 记录主 KV 的等待。每个实际存在的 Indexer K 层对应一次组件提交。单段且有 78 个物理 Indexer K 层时，main 共 156 次二维调用，dev 的 Indexer K 共 78 次。原生量化对照仍检查一次整批提交。
- `dev_index_submit_ms_slowest_rank` 只统计 dev 的 Indexer K 提交。main 的计时包含两个组件。二者都包含 L2 函数内的准备和可能的队列等待，不能相减得到主 KV 的设备耗时。
- TP16 下 cd-311 最后一个 rank 可能只有填充行。程序核对每个锚点实际使用的 Top-K 范围与有效 Query 数，只允许确实没有本地 Query 的组跳过选行。平均选择比例只包含实际提交的 rank 和组。
- 第一次回放不计时。全量默认每个分组实测 5 次，按 case 计算中位耗时比 main/dev。大于 1 表示 dev 更快。计时为离线 Engine 的单 token 请求耗时，无法单独证明设备上的计算和传输重叠时长。
- 结果目录包含 `manifest.json`、`jobs/`、`records/`、`paired.csv` 和 `summary.json`。相同参数再次运行可跳过已完成的 case。支持 `--order dev,main`、`--out`、`--cases` 和 `--repeats`。更换配置请使用新目录。报告可能包含内网路径和日志，不要提交到 GitHub。

## 4. 代码位置

| 目录 | 内容 |
|---|---|
| [benchmarks](benchmarks) | 运行器、请求回放、逐 rank 证据和 950 兼容适配 |
| [configs](configs) | 芯片拓扑、TP、KV 格式、环境脚本 |
| [scripts](scripts) | 本地输入整理、版本化离线打包、单卡测试 |
| [analysis](analysis) | 配对统计、首 token 一致率和报告汇总 |
| [tests](tests) | 无设备自测与负例 |
