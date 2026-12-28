# SGLang 稀疏前缀 KV 回载实验

只比较两个支持层间计算与传输重叠的方案，分别是 **main 逐层全量 SDMA** 和 **dev 按 Top-K 稀疏回载**。`smoke` 和 `full` 都只启动这两组，不运行旧的全层 H2D 基线。[revisions.json](revisions.json) 固定 [官方 SGLang](https://github.com/sgl-project/sglang) 的 main 和 [开发分支](https://github.com/bryce-sjtu/sglang/tree/dev) 的两个提交。每次运行在临时源码副本里应用兼容改动，并保存 `compat.diff`。

> **请重新打包，停用旧的 ACL 对照包。** 旧包会自行设置子进程的 Host 后端，仅在终端导出 `none` 无法修正旧包。曾出现整机失联的节点需由运维确认健康后再使用。切换传输路径尚未经过本版实卡验证，原故障的根因仍待确认。

两个分组均使用 `kernel_ascend`、`page_first_kv_split` 和 `SGLANG_HICACHE_HOST_MEM_BACKEND=none`，Host 池使用普通锁页内存。整页读写显式调用 `transfer_kv_dim_exchange(impl="aclrt")`。这里的 `aclrt` 指运行时 SDMA 拷贝，不注册供 AIV 直接访问的 Host 映射。环境必须提供这个旧算子。遇到接口不兼容时停止，不要切回 `acl`。

| 路径 | main + SDMA 适配 | dev |
|---|---|---|
| 预热写回 D2H | 全层整页 SDMA | 同左 |
| 历史前缀回载 H2D | 每层提交全部命中页的主 KV，有 Indexer K 的层再提交对应的 K 和可选 scale | 先用 SDMA 回载 Indexer K 和可选 scale，主 KV 按 Top-K 选行 |
| 逐层就绪 | HiCache 在本层所有拷贝入队后记录事件，计算流等本层事件 | CPU gather、锁页缓冲区 H2D、NPU scatter，整组提交、逐层就绪 |

[兼容脚本](benchmarks/compat.py) 保留 main 的 L2 传输流、逐层回调和等待逻辑，使用共用的 `mla_sdma.py` 写回历史，并把 [逐层适配器](benchmarks/layer_sdma.py) 接到 H2D。适配器把锁页池的页和层合并为一个维度，通过 `物理页号 × 存储层数 + 层槽号` 定位数据。主 KV 和紧凑 Indexer K 分别使用自身的层数和槽号，复用 Top-K 的层没有 Indexer K 时只搬主 KV。

报告中请标注 `main + per-layer SDMA` 与 `dev + selective restore`。逐层 SDMA 会增加主机提交次数。两组均允许计算和后续层搬运交叠，实际重叠时间需通过设备时间线确认，结果不能直接代表官方默认 AIV 路径。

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

在新包根目录执行。先运行 `verify`、`selftest`，确认 `plan` 输出 `Host backend: none (both arms)` 和 `Main: per-layer SDMA`。旧的全层回载包和结果目录不能复用。可通过 `AB_VENDOR_DIR` 指定自定义算子目录。单卡字节测试使用合成数据，覆盖 dev 的选行、补齐和整页写回，无法替代 main 的多卡验证。

```bash
bash run.sh plan --target 950 --indexer bf16 --cases cd-311 --repeats 1
source configs/ascend_950/env.sh
export ASCEND_RT_VISIBLE_DEVICES=0
bash run.sh bytes --target 950
```

两项字节测试均通过且确认整机健康后，使用已分配的 8 个设备。先检查导入，再回放一个 GLM-5.3 请求。每个 rank 默认申请 16 GiB Host 池，另需为权重、通信和系统预留内存。不要复用旧结果目录。

```bash
export GLM53_MODEL=/path/to/glm53
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash run.sh imports --target 950 --indexer bf16
bash run.sh smoke --target 950 --indexer bf16
cat results/950/smoke-bf16/glm53/summary.json
```

仅 950 支持 `--indexer bf16`，主 KV 保持 FP8。使用 HY4 时需携带两份输入、设置 `HY4_MODEL` 并加上 `--model hy4`。BF16 和 HY4 适配对两个分组同时生效。HY4 的门控、sink 和量化 attention 接口及原生 MX scale 搬运仍需实卡验证。

运行器在启动前检查设备进程。设备占用或无法确认空闲时会退出。这项检查不能代替调度器的独占分配。脚本不会终止其他用户的进程、重置设备或清理系统缓存。遇到整机失联、复位等异常应暂停实验并联系运维。

## 3. 如何解读结果

- 每条请求先写入历史前缀，再淘汰本引擎的设备缓存，保留 Host 副本。回放要求 Host 命中等于历史长度，HBM 命中为零。每次生成一个 token，计时不包含后续 decode。
- 核对 `manifest.json` 中的 `host_backends`、`page_transfer` 和 `baseline`。新报告的 `summary.json` 应显示 `full-page SDMA (per layer)`。每条记录的 `warmup_sdma_writes` 给出各 rank 预热时成功提交的 D2H 次数。
- main 的 `layer_copies` 记录每层事件前提交的 SDMA 接口调用次数。每层有一次主 KV 拷贝，`index_layers` 中的层额外调用一次搬运 Indexer K 和可选 scale。`layer_waits` 应依序覆盖全部层。单次全层 H2D 或空回调会导致检查失败。
- dev 的 `sdma` 中应有一次 Indexer K 的 H2D。额外检查按组搬运的层范围、逐层等待和全量回退。稀疏主 KV 的行拷贝通过 staging 完成，单独记录。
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
