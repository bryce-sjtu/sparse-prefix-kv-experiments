# Ascend 950 本轮实验清单

**本轮只需先复测 GLM-5.3 三条请求。** main 和 dev 都用逐层二维 SDMA 回载 BF16 Indexer K，按层记录和等待事件。dev 的稀疏主 KV 使用独立传输流，避免首组排在最后一层 Indexer K 后面。保留 page-first、FP8 主 KV 和 16384 行分块。旧版 dev 的整批结果可做历史对照，请用新目录重跑两组。

## 更新与复测

在实验仓库的 `main` 分支操作。激活原有的 950 Python、CANN 和 ATB 环境。把 `OLD` 换成上次**已解压**的双模型目录，卡号换成已分配的空闲设备。

```bash
git pull --ff-only origin main
export PYTHON_BIN="$(command -v python3)"
OLD=/path/to/prefix-kv-both-7a01a9cbb5
"$PYTHON_BIN" scripts/package.py --reuse-bundle "$OLD" --model both
```

等到自测通过且打印 `Ready` 后进入新目录。可复用 `7a01a9cbb5`、`c5e29dfc67` 或 `3e0be669ec` 的归档和输入。更新器校验归档和提交号，只导出当前 Git 提交的脚本。已生成过相同版本时直接进入该目录。

```bash
cd "dist/prefix-kv-both-$(git rev-parse HEAD | cut -c1-10)"
export ASCEND_RT_VISIBLE_DEVICES=0
bash run.sh plan --target 950 --indexer bf16 --cases cd-311 --repeats 1
bash run.sh bytes --target 950 --indexer bf16
```

确认计划显示 `Indexer K H2D: per_layer_2d`。单卡检查使用合成页，先验证全量路径，再经 dev 的 L2 和逐层事件检查紧凑 Indexer K。看到 `PASS: BF16 per-layer Indexer K` 后，有八张卡时在同一目录运行以下命令。

```bash
export GLM53_MODEL=/path/to/glm53
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
OUT="results/950/glm-index-$(date +%Y%m%d-%H%M%S)"
bash run.sh full --target 950 --model glm53 --indexer bf16 --chunk-size 16384 \
  --cases cd-311,cd-85,lb-66ebd3ba5a08c7b9b35e0446 --repeats 5 --out "$OUT"
cat "$OUT/glm53/summary.json"
cat "$OUT/glm53/paired.csv"
```

保留自动生成的 `$OUT-report.tar.gz`。检查 `complete=true`、`paired=3`、每条 `first_token_agree=5`。单段、78 个物理 Indexer K 层时，`main_mean_2d_calls` 应为 156，`dev_index_mean_2d_calls` 应为 78。运行器也验证紧凑层映射、每层等待与稀疏主 KV 路径。复用 Top-K 不会跳过已分配的 Indexer K 副本。

比较 `main_submit_ms_slowest_rank` 和 `dev_index_submit_ms_slowest_rank` 时，前者包含主 KV 与 Indexer K，后者只含 Indexer K。两者都统计 Host 提交函数耗时。CPU 仍需提交所有层才能启动当前 Forward，设备上的重叠时长需看时间线。

## HY4 修复验证

以下为可选的 HY4 检查。在上面的新版目录中执行。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
bash run.sh hy4-moe --target 950
```

单卡测试依次检查 main 和 dev。它用两个合成的 MXFP4 专家执行真实的 W13 和 W2 分组矩阵乘。中间激活覆盖 gate 上界、up 正负边界。参考路径将同一 W13 输出传回 CPU 独立计算限幅激活，再交给同一 NPU W2 量化和投影。需要看到 `PASS main` 和 `PASS dev`。失败时保留 `results/950/hy4-moe/<分组-编号>/` 下的日志和 `compat.diff`。这一步不使用模型权重，也没有验证路由、权重加载或 attention。

有八张卡时在**新目录**只重试 HY4 的 cd-311。不要从旧包运行 `run.sh`，它没有新的 MoE 适配。

```bash
export HY4_MODEL=/path/to/hy4
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
RUN="results/950/hy4-retry-$(date +%Y%m%d-%H%M%S)"
bash run.sh smoke --target 950 --indexer bf16 --model hy4 --out "$RUN"
cat "$RUN/hy4/summary.json"
cat "$RUN/hy4/paired.csv"
```

核对 `complete=true`、`paired=1` 和 `first_token_agree=1`，并保留自动生成的 `$RUN-report.tar.gz`。如果权重加载、门控、sink 或 attention 后续报错，保留 `$RUN/hy4/jobs/*/engine.log`。

## 本轮其他实验

| 手头资源 | 先做什么 | 重点看什么 |
|---|---|---|
| 没有空闲卡 | 更新仓库，运行 `--plan` | 固定提交能否导出 |
| 1 卡 | 字节校验，再跑一次微基准 | 乱序页、事件、未选行、写回与补齐 |
| 2 或 4 卡 | 同步起跑的多进程微基准 | 全量路径变化、分块大小、并发争用 |
| 8 卡 | GLM-5.3 和 HY4 各一个 cd-311，再跑三条 GLM | 加载、首 token、TTFT 和逐层等待 |

## 1. 内网更新与准备

以下命令使用 Bash。首次使用先克隆公开仓库。已经克隆的用户直接进入实验仓库的 `main` 分支。

```bash
git clone --depth 1 https://github.com/bryce-sjtu/sparse-prefix-kv-experiments.git
cd sparse-prefix-kv-experiments
```

激活上次成功运行 GLM-5.3 的 Python 环境。已有 CANN 和 ATB 环境时可跳过 source。示例设备号都要换成**分配给你的空闲卡**。

```bash
git pull --ff-only origin main
export PYTHON_BIN="$(command -v python3)"
source configs/ascend_950/env.sh
bash run.sh selftest
export ASCEND_RT_VISIBLE_DEVICES=0
SRC=(--fetch-dev)  # 已有上次离线包时，可换成下文的 --bundle
bash run.sh quick950 "${SRC[@]}" --plan
```

`--plan` 只校验源码和参数，不访问 NPU。看到 `Source verified` 即可。快速测试无需模型权重、原始输入或完整 main 源码。脚本从 [revisions.json](revisions.json) 读取 dev 提交，使用临时目录导出，不切换本地工作分支。

在 Bash 中从以下三种来源选一项设置 `SRC`，后续命令复用同一个数组。更换终端后要重新设置。

- `SRC=(--fetch-dev)` 从公开 fork 下载一次固定提交，缓存在 `archives/quick950.git`。已缓存时不联网。
- `SRC=(--bundle /path/to/prefix-kv-both-7a01a9cbb5)` 复用上次解压目录。校验其中的 `dev.tar.gz` 和 `SHA256SUMS`，运行当前仓库里的测试脚本。GitHub 下载慢时优先用这个。
- `SRC=(--sglang /path/to/sglang-dev)` 使用包含固定提交的本地 Git 仓库。未提交的改动不参与测试。

启动前会用 npu-smi 检查所选设备，发现占用或状态不明即停止。使用普通 pinned Host 内存和 `SGLANG_HICACHE_HOST_MEM_BACKEND=none`，勿切换到映射 Host 的 ACL/AIV 路径。遇到设备复位、失联或内核异常时停止运行并联系管理员。

## 2. 白天跑 1 至 4 卡

先用一张卡检查字节。通过后再测性能。所有 `--bench` 命令都会先重复字节检查。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
bash run.sh quick950 "${SRC[@]}"
bash run.sh quick950 "${SRC[@]}" --bench --repeats 5
```

有四张卡时使用下面的命令。只有两张时把列表缩成两个编号。各进程只看自己的卡，每轮计时前通过 CPU 屏障对齐，没有 HCCL 通信。这项测试模拟多卡同时读 Host 时的争用，不执行 TP4 模型推理。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
bash run.sh quick950 "${SRC[@]}" --bench --repeats 5
```

输出目录为 `results/950/quick/<运行编号>/`。保留 `plan.json`、`device-*.json`、`summary.json` 和终端错误信息。只有全部进程成功才写出 `checks=passed`。仅做字节校验时耗时表为空是正常现象。微基准使用 4 层、791 页、每页 128 个 token，合成数据覆盖与 GLM cd-311 相同的历史长度。行数取历史统计，行位置为固定种子的随机样本。

| `summary.json` 中的 `median_slowest_ms` | 如何判断 |
|---|---|
| `full.legacy` 和 `full.paired_runs` | 同时搬主 KV 与 Indexer K。比较旧逐页提交和新连续页段二维 SDMA，越小越好 |
| `index.paired_runs` | 只用逐层二维 SDMA 搬 Indexer K，检查主 KV 保持全零。计时包含设备同步 |
| `sparse.rows6459.chunk*` | 中位选行量。比较 4096、8192、16384 三档 |
| `sparse.rows13224.chunk*` | P95 选行量。检查分块收益是否稳定 |

每轮先取最慢卡，再取各轮中位数，单位 ms。优先选两档选行量都稳定的分块值。接近时先保留 16384 并用八卡复核。稀疏计时只含主 KV staging，不含 Indexer K、生成 Top-K、Mask 回传或模型计算。不要用 full 除以 sparse 报 TTFT 加速比。快速测试也不能验证真实 Attention 的重叠时长。

## 3. 晚上跑 TP8

进入上方升级后的目录，或按 [打包说明](README.md#1-开发机上检查和打包) 生成带两组模型输入的新版离线包。**不要用更早的 ACL 映射 Host 对照包**，这类包会覆盖外部后端设置。下面命令在**新版离线包根目录**执行，沿用已设置的 Python 和 CANN 环境。已经完成的 smoke 可以跳过。

```bash
export GLM53_MODEL=/path/to/glm53
export HY4_MODEL=/path/to/hy4
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
RUN="results/950/check-$(date +%Y%m%d-%H%M%S)"
CHUNK=16384
bash run.sh verify
bash run.sh imports --target 950 --indexer bf16 --model both --out "$RUN/imports"
bash run.sh smoke --target 950 --indexer bf16 --model glm53 --chunk-size "$CHUNK" --out "$RUN/smoke"
bash run.sh smoke --target 950 --indexer bf16 --model hy4 --chunk-size "$CHUNK" --out "$RUN/smoke"
```

逐项确认两侧都启动成功、`summary.json` 中 `complete` 为真、`paired` 为 1，且 `paired.csv` 两侧首 token 一致。HY4 要实际跑到生成阶段，检查 RMSNorm 构造、sink 和输出门控。失败时保留出错模型的 `jobs/*/engine.log`、`compat.diff`、`plan.json`。单个首 token 一致只支持基础正确性判断。

GLM smoke 通过后跑三条请求，覆盖典型、低、高选行量。沿用同一终端的 RUN 和 CHUNK。改分块时换一个输出目录。

```bash
bash run.sh full --target 950 --model glm53 --indexer bf16 --chunk-size "$CHUNK" \
  --cases cd-311,cd-85,lb-66ebd3ba5a08c7b9b35e0446 --repeats 5 --out "$RUN/glm-$CHUNK"
bash run.sh report --out "$RUN/smoke"
bash run.sh report --out "$RUN/glm-$CHUNK"
```

重点核对 `main_submit_ms_slowest_rank`、`main_mean_segments`、`main_mean_2d_calls`、`dev_mean_main_chunks`、`dev_main_fraction` 和配对 TTFT。提交时间反映 Host 开销，逐层事件反映依赖顺序。要量化计算和传输同时执行了多久，仍需单独采集设备时间线。

## 4. 带回哪些结果

白天保留对应的单卡和多卡运行目录。夜间保留 `$RUN` 下的两个报告压缩包和失败日志。报告可能包含内网路径，留在授权环境内，不要提交到公开仓库。确认三条 GLM 和 HY4 smoke 的结果之后再决定是否扩到 163 条 GLM 和 183 条 HY4。
