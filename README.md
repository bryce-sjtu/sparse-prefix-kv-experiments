# SGLang 稀疏前缀 KV 回载实验

比较 Ascend 上原生 HiCache 与按 Top-K 选择主 KV 行的实现。实验代码和模型运行时独立管理。[revisions.json](revisions.json) 固定 [官方 SGLang](https://github.com/sgl-project/sglang) 的 main 和 [开发分支](https://github.com/bryce-sjtu/sglang/tree/dev) 的两个提交。分支向前推进时，已有结果仍能追溯到具体源码。

本仓库只保存脚本、配置和版本号。输入、权重、日志、源码归档和实验结果均保留在本地。这里没有任何实卡性能结论。

| 目标 | 配置 | 模型与精度 | 验证范围 |
|---|---|---|---|
| [910 A3](configs/ascend_910/profile.json) | 双芯片卡，TP16 | GLM-5.3 W4A8 ModelSlim，INT8 主 KV，INT8 Indexer K 与 FP16 scale | 已加入空分片校验，仍需在 A3 上验证 |
| [950 A5](configs/ascend_950/profile.json) | TP8 | GLM-5.3 和实验性 HY4，FP8 主 KV，原生或 BF16 Indexer K | 仅在已确认健康的节点上执行 |

## 1. 开发机上检查和打包

使用 Python 3.10+、NumPy、Git、Bash 和 tar。仓库根目录执行下列命令。自测使用合成数据，无需权重或设备。源代码适配测试在带有两份 SGLang 归档的离线包中运行。

```bash
bash run.sh selftest
git clone --branch dev https://github.com/bryce-sjtu/sglang.git ../sglang-dev
python3 scripts/package.py --sglang ../sglang-dev --inputs /path/to/inputs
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

950 可选用 [环境脚本](configs/ascend_950/env.sh)，自定义算子目录通过 `AB_VENDOR_DIR` 指定。使用 8 个已分配设备和相应权重，将目标改为 `--target 950`。HY4 另外指定 `--model hy4` 和 `HY4_MODEL`。仅 950 支持 `--indexer bf16`。BF16 和 HY4 适配均在两个分组的临时副本内执行，差异记录在 `compat.diff`。HY4 的门控、sink 和量化 attention 接口尚需独立实卡验证。

运行器在启动前检查设备进程。设备占用或无法确认空闲时会退出。这项检查不能代替调度器的独占分配。脚本不会终止其他用户的进程、重置设备或清理系统缓存。遇到整机失联、复位等异常应暂停实验并联系运维。

## 3. 如何解读结果

- 每条请求先写入历史前缀，再淘汰本引擎的设备缓存，保留 Host 副本。回放要求 Host 命中等于历史长度，HBM 命中为零。每次生成一个 token，计时不包含后续 decode。
- 主线使用 ACL 注册的 Host 内存，检查逐层回调与独立传输流。dev 使用普通 pinned Host 内存，检查 Indexer K 回载、各组提交范围、逐层等待以及是否发生全量回退。两组 Host 后端有差异，速度变化不能全部归因于整组提交。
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
