# Ascend 950 本轮实验清单

本轮先确认逐层 SDMA 的正确性和提交效率，再选择稀疏主 KV 分块大小。保留 page-first 布局、BF16 Indexer K 原有回载方式和 FP8 主 KV。先不重跑全量数据。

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
| `sparse.rows6459.chunk*` | 中位选行量。比较 4096、8192、16384 三档 |
| `sparse.rows13224.chunk*` | P95 选行量。检查分块收益是否稳定 |

每轮先取最慢卡，再取各轮中位数，单位 ms。优先选两档选行量都稳定的分块值。接近时先保留 16384 并用八卡复核。稀疏计时只含主 KV staging，不含 Indexer K、生成 Top-K、Mask 回传或模型计算。不要用 full 除以 sparse 报 TTFT 加速比。快速测试也不能验证真实 Attention 的重叠时长。

## 3. 晚上跑 TP8

进入上次的 `prefix-kv-both-7a01a9cbb5` 解压目录，或按 [打包说明](README.md#1-开发机上检查和打包) 生成带两组模型输入的新版离线包。主实验的源码版本没有变化。**不要用更早的 ACL 映射 Host 对照包**，这类包会覆盖外部后端设置。下面命令在**离线包根目录**执行，沿用已设置的 Python 和 CANN 环境。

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
