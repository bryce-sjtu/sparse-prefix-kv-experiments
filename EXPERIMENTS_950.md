# Ascend 950 全量对照和夜间运行手册

**本轮修复 HY4 融合 MLP 权重加载。** 已在 `b3ff35f955` 包排队或运行的 GLM 任务可以继续。复用该包的源码归档和输入生成新目录，按 [HY4 修复验证](#hy4-修复验证) 单独运行 HY4。

在原包目录用 `bash run.sh overnight950 --status --out results/950/night-glm53` 查看 GLM 单模型进度。保留原双模型目录 `results/950/night` 供排查。各队列有独立的 `night.json`，切换模型或改参数时使用新目录。汇总时分别使用 GLM 的 163 条和 HY4 的 183 条配对结果，避免重复统计首次双模型队列的前三条。

## 内网更新

在已克隆的 [实验仓库](https://github.com/bryce-sjtu/sparse-prefix-kv-experiments) 根目录执行。激活之前成功运行 GLM 的 Python、CANN 和 ATB 环境。把 `OLD` 改为上次**已解压**的双模型包目录，内含 `SHA256SUMS`、两份源码归档和 `inputs/`。可以复用 `b3ff35f955`、`f6a3aa815f`、`a01602c138`、`7a01a9cbb5`、`c5e29dfc67` 或 `3e0be669ec` 的归档与输入。

```bash
git pull --ff-only origin main
export PYTHON_BIN="$(command -v python3)"
OLD=/path/to/prefix-kv-both-b3ff35f955
"$PYTHON_BIN" scripts/package.py --reuse-bundle "$OLD" --model both
```

看到 `Ready` 后进入新目录。如果提示该版本已生成，可直接进入已有目录。新目录有独立的脚本和结果，保留旧目录供查询。没有旧包时按 [打包说明](README.md#1-开发机上检查和打包) 准备两份源码和两个模型的原始输入。

```bash
cd "dist/prefix-kv-both-$(git rev-parse HEAD | cut -c1-10)"
bash run.sh overnight950 --model hy4 --full-only --out results/950/night-hy4 --plan
```

确认预览中有 `background L2 + sparse staging` 和 `hy4-full 1-3/183`。预览校验两个源码版本和 163 + 183 条输入，不访问设备。**已有 GLM 队列时，直接转到 [HY4 修复验证](#hy4-修复验证)。**

## 双模型完整队列

从零开始时使用。默认串行运行两个模型，346 条请求在 main 和 dev 各测 5 次，共 3460 次全量计时，随后运行补充实验。可先用 `bash run.sh overnight950 --plan` 预览完整队列。

将两个权重目录换成内网实际路径，均应含有 `config.json`。卡号换成分配给自己的 8 个空闲逻辑 NPU。TP8 默认每个 rank 分配 16 GiB Host 池，合计 128 GiB，另需预留权重、通信和系统内存。沿用健康节点上的普通锁页内存和 SDMA，子进程固定 `SGLANG_HICACHE_HOST_MEM_BACKEND=none`。停用此前会映射 Host 的 ACL/AIV 包。

```bash
export GLM53_MODEL=/path/to/glm53
export HY4_MODEL=/path/to/hy4
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
umask 077
mkdir -p results/950
nohup bash run.sh overnight950 >>results/950/night.log 2>&1 </dev/null &
tail -f results/950/night.log
```

看到开始加载模型后可按 Ctrl+C 退出 `tail`。默认串行跑到队列结束。若作业有时间限制，在 `overnight950` 后加 `--hours 8` 等本次可用时长，给引擎关闭和报告写入留出余量。时限在请求和阶段之间检查，无法中断正在启动的引擎或卡住的算子。共享节点仍按实际分配时段使用。

| 可选参数 | 用途 |
|---|---|
| `--full-only` | 只跑单卡检查和全量对照，跳过顺序、分块和微基准 |
| `--model glm53` 或 `--model hy4` | 只准备了一个模型的权重时使用 |
| `--out results/950/another-night` | 新配置独立存放。查看进度和续跑时也要指定此目录 |

## 实际执行顺序

每批先跑 main，再跑 dev，反序实验例外。每批每组启动一次引擎，批内复用权重。两模型的前三条先配对，直接计入各自全量，不重复测。每个请求先构建历史前缀，再从 HBM 驱逐，保留 Host 副本。回放 1 次不计时，随后计时 5 次，每次只生成一个 token。程序逐次检查完整 Host 命中、HBM 零命中、逐层传输与等待、dev 稀疏选行和无全量回退。

| 顺序 | 实验 | 范围和目的 |
|---|---|---|
| 1 | 单卡 BF16 字节检查 | 第一张卡，检查后台全量、独立 Indexer K、稀疏主 KV 分块与未选行、Host 释放 |
| 2 | GLM-5.3 前 3 条 | `cd-311`、`cd-85`、`lb-66ebd3ba5a08c7b9b35e0446`，复核此前三个选行比例不同的样本 |
| 3 | HY4 单卡 MoE 和前 3 条 | 两组专家激活检查，再跑 `cd-311`、`cd-341` 和上面同名的 LongBench 样本。HY4 清单中没有 `cd-85` |
| 4 | GLM-5.3 余下 4 批，每批 40 条 | 最终 163 条，含 InfiniteBench Code.Debug 96 条、LongBench v2 67 条 |
| 5 | HY4 余下 4 批，每批 45 条 | 最终 183 条，含 Code.Debug 117 条、LongBench v2 66 条 |
| 6 | 反序对照 | 每模型前三条，改为 dev 先跑，main 后跑，观察运行顺序影响 |
| 7 | 主 KV 分块对照 | 每模型前三条，依次测试 8192 和 4096 行。与全量中的 16384 行同名样本比较，检查分块次数和 TTFT |
| 8 | 传输微基准 | 依次跑 1、2、4、8 个独立进程，各 5 轮，区分 Host 提交与含同步耗时 |

全量和补充实验分别落盘。两组同为 TP8、FP8 主 KV、BF16 Indexer K、`page_first_kv_split`，每页 128 个 token。main 逐层用二维 SDMA 回载主 KV 和 Indexer K。dev 用同样的方式逐层回载 Indexer K，主 KV 在独立流上按 Top-K 选行、整组提交、逐层等待。16384 是 dev 每块最多搬的主 KV 行数，模型的 chunked prefill 仍为 2048。历史版本 dev 整批回载 Indexer K 的数据单独保留。

## 查看双模型结果

重新登录后进入**同一新版包**，查看进度无需权重或空闲卡。

```bash
bash run.sh overnight950 --status
tail -n 40 results/950/night.log
OUT=results/950/night
cat "$OUT/glm53-full/glm53/summary.json"
cat "$OUT/hy4-full/hy4/summary.json"
```

`--status` 读取两侧已落盘的记录数、实时配对数，以及最近一次批次汇总的样本数、加速比和首 token 一致率。运行中的批次还会增加配对数。每批结束、正常暂停或受控退出时刷新当前累计报告，未开始的阶段没有汇总文件。意外断电后 `status.json` 可能仍显示 `running`，请结合日志时间和实际进程判断。

| 先看什么 | 如何判断 |
|---|---|
| `status.json` | `complete` 为计划完成，`paused` 为暂停，`partial` 表示跳过了失败的模型，`stopped` 表示故障停机。失败信息见 `failures` 或 `error` |
| 两份 `summary.json` | 全量要求 `complete=true`，`paired` 分别为 163 和 183。未满时只能报告已配对的子集。按 `groups.all/cd/lb` 看加速比中位数、P10、P90、dev 胜出数和首 token 一致率 |
| 同目录的 `paired.csv` | 逐条对比 `main_ms`、`dev_ms`、`speedup`、`dev_main_fraction` 和 `dev_mean_main_chunks`。先看每条 5 次的 TTFT 中位数之比，再跨请求取中位数 |
| 首 token 差异 | `first_token_agree` 小于 5 时查 `main_tokens/dev_tokens` 和 `main_unique/dev_unique`。差异会记录并提示，保留样本继续测。首 token 一致仅验证首步输出 |
| 传输证据 | `index_h2d=per_layer_2d`。单段且 78 个物理 Indexer K 层时，`main_mean_2d_calls=156`，`dev_index_mean_2d_calls=78`。分段和层数变化都会影响调用数 |

## 如何判断前台是否提前返回

先确认两份 `summary.json` 的 `background_h2d=true`。两组都在前台记录起始依赖，把整次 L2 提交交给本 rank 的后台线程，前台随即可进入 forward。每层计算只需要本层事件。dev 的主 KV 依赖 Top-K，掩码回传后由另一条后台线程选行、分组搬运并逐层记录事件。整次 L2 完成通知用于保护缓存回收。

```text
main 前台      派发 → forward → 等 L0 事件 → L0 计算 → 等 L1 事件 → L1 计算 …
main 后台             L0 主 KV + Indexer K → L1 主 KV + Indexer K → …

dev  前台      派发 → forward → 等 L0 索引 → Top-K → Q 投影 → 等 L0 主 KV → attention …
dev  索引线程          L0 Indexer K → L1 Indexer K → L2 Indexer K → …
dev  主 KV 线程                                等掩码 → 选行 → L0 → L1 → …
```

按请求看 `paired.csv`。前三项中，main 包含两个组件，dev 的 L2 只搬 Indexer K。

| 字段 | 含义 |
|---|---|
| `main_dispatch_ms`、`dev_index_dispatch_ms` | 前台调用到任务返回，按每轮最慢 rank 取中位数 |
| `main_submit_ms_slowest_rank`、`dev_index_submit_ms_slowest_rank` | 后台开始执行到完成全部层的提交，包含准备和可能的排队等待，取每轮最慢 rank 的中位数 |
| `main_layer0_lead_ms`、`dev_index_layer0_lead_ms` | 后台记录末层事件的时间减去前台发出首层等待并返回的时间，取各 rank 和轮次的中位数。正值表明首层等待返回时，后续提交还在进行 |
| `dev_group_lead_ms` | 组内末层事件开始记录与首层等待返回的时间差，跨多层组、rank 和轮次取中位数。没有多层共享组时留空 |

提前量为零或负时，可能是后台早已提交完，也可能存在其他阻塞。查看原始 `records` 中各 rank 的 `h2d_dispatch_us`、`h2d_submit_us`、`h2d_layer0_lead_us` 和 `group_lead_us`。上述指标只描述 CPU 时序。判断 SDMA 和 attention 在设备上重叠多久仍需 NPU 时间线。TTFT 只覆盖生成第一个 token。

优先保留 `$OUT/glm53-full-report.tar.gz`、`$OUT/hy4-full-report.tar.gz`。补充实验的报告名带 `reverse`、`chunk8192`、`chunk4096`。单卡检查在 `$OUT/bytes/` 和 `$OUT/hy4-moe/`，微基准在 `$OUT/quick-*/<编号>/`。这些报告和日志可能包含内网路径，请在授权环境内保存。

## 暂停、恢复和失败处理

- 主动暂停可执行 `touch results/950/night/STOP`。等状态变成 `paused` 后，续跑前执行 `rm results/950/night/STOP`。时间到自动暂停时无需删除文件。
- 恢复相同环境、设备号和启动参数，再执行原来的 `nohup` 命令。可调整本次 `--hours`。单卡检查会重跑，已完成的请求按模型和分组跳过，未完成 5 轮的请求从头测。同目录只允许一个夜跑进程。更换版本、权重、设备、模型选择或实验配置时使用新目录。
- 单卡字节检查失败、卡忙或状态不明、异常信号、未知错误会停止队列。模型运行时识别到导入、缺少方法或调用签名等 Python 兼容错误时，会保留日志并跳过该模型剩余任务。遇到设备复位、失联或内核异常时，联系管理员检查节点后再恢复。脚本不会抢占设备、重置卡或清理其他进程。
- 查看故障时先找 `night.log` 给出的 `engine.log`，同时保留同目录的 `plan.json`、`exit_code` 和 `compat.diff`。硬中断后，确认任务已退出，可用 `bash run.sh report --out results/950/night/glm53-full` 从已完成记录重建报告。HY4 换成 `hy4-full`。

## HY4 修复验证

`hy4-preview-w4a4` 的 dense MLP 已保存为 `gate_up_proj.weight`。main 和 dev 在导出 HY4 时保留已注册的融合参数名，由原有加载器处理 TP 分片。分开存储的 `gate_proj` 和 `up_proj` 照常加载。单卡 MoE 检查只覆盖合成专家，验证加载仍需要真实权重。

在[内网更新](#内网更新)生成的新包中，等同一组卡上的 GLM 作业结束、分配的 8 张卡空闲后再启动。请替换权重路径和设备号。单卡字节检查、两组 MoE 检查后，脚本先跑 3 条再自动跑 4 批，每批 45 条。合计 183 条，跳过反序、分块和微基准。续跑请保持同一目录和参数。

```bash
export HY4_MODEL=/path/to/hy4-preview-w4a4
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
umask 077
mkdir -p results/950
nohup bash run.sh overnight950 --model hy4 --full-only --out results/950/night-hy4 \
  >>results/950/night-hy4.log 2>&1 </dev/null &
```

在新包目录查看进度。首批结束后检查两组的 `compat.diff`、`engine.log` 和 `hy4-full/hy4/paired.csv`，确认两组均成功加载并生成首 token。若再次出现相同的权重名错误，保留日志并停止重试。

```bash
bash run.sh overnight950 --status --out results/950/night-hy4
tail -n 40 results/950/night-hy4.log
```

全量完成时，`results/950/night-hy4/hy4-full/hy4/summary.json` 应有 `complete=true` 且 `paired=183`。保留新包的 `results/950/night-hy4/hy4-full-report.tar.gz` 和原包的 `results/950/night-glm53/glm53-full-report.tar.gz`，分别核对首 token 一致率和配对 TTFT。

夜跑已包含单卡 MoE 检查。单独排查时，在空闲的分配卡上执行。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
bash run.sh hy4-moe --target 950
```

两组合成 W4A4 MXFP4 专家都应打印 `PASS`。用相同 W13 输出在 CPU 上独立计算带限幅的激活，再交给同一 W2 量化和投影进行比较。模型配置保留 `swiglu_limit=10`。仍需通过真实权重验证 RMSNorm、路由、sink 和 attention。需要单条排错时恢复 8 卡和 `HY4_MODEL`，执行 `bash run.sh smoke --target 950 --model hy4 --indexer bf16`。

## 单独跑传输微基准

资源有限时，可以单独使用 1、2、4 或 8 张已分配卡。无需权重。离线包会读取固定的 dev 归档。在实验仓库根目录直接执行时，另加 `--bundle "$OLD"`，或用 `--fetch-dev` 获取固定 dev 提交。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
bash run.sh quick950 --bench --repeats 5
```

微基准直接调用传输函数，单独测量提交成本，不经过模型的后台队列。每进程一张卡，CPU 屏障同步起跑，无 TP 通信。4 层、791 页，每页 128 个 token。合成选行量为 6459 和 13224，位置由固定随机种子生成。独立运行输出到 `results/950/quick/<编号>/`。只有全部进程通过校验才写 `summary.json`。

- `median_slowest_submit_ms` 统计从开始调用到 Host 函数返回，包含准备、排队和函数内部的等待。`median_slowest_ms` 统计到设备同步返回。两项分别按每轮最慢进程取中位数，原始配对值见 `device-*.json` 中的 `submit_ms` 和 `ms`。
- 对比 `full.legacy`、`full.paired_runs` 和 `index.paired_runs`。后两者的二维行数分别是 6328 和 3164。将对应提交毫秒数乘 1000 再除以行数，对照不同进程数下的每行微秒数，检查并发争用假设。
- `sparse.rows*.chunk*` 单测主 KV staging，覆盖 4096、8192、16384 三档。这里没有模型 forward、Indexer 计算和 Top-K 回传，不能由此推算端到端 TTFT 加速比。
