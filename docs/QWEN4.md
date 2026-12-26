# 在 Pedal 上运行 Qwen4-35B-A3B

本路径针对 Windows、单张 RTX 3080 Ti、单并发及 Unsloth UD-IQ4_XS。默认构建仍是 Qwen3.8。两者使用不同的构建目录和运行配置。

## 版本选择

在 Ryzen 9 5900X 上建议从稳定版开始，参见[优化复盘](QWEN4-2026-12-26.md)。两个版本都保留 MTP 3、固定调度、3200 槽、4 个工作线程和参与计算的主线程。启动前确认逻辑核心 14、16、18、20 与主线程 22 共享 L3，并检查桌面显存占用。其他硬件请另行验证。

| 生成参数 | 用途 |
|---|---|
| `--edition stable` | 日常使用，10 分片，保留已验证的双内核 |
| `--edition experimental` | 仅新增 Gate/Up 单 token 与多 token 解码，Down 不变 |

两个版本需要分别生成本地配置，切换前先停止上一个服务。固定 3200 槽的专家缓存约占 5.08 GiB。12 GiB 显卡同时承担桌面渲染时可能出现显存不足、GPU 等待激增和系统卡顿。启动前及长上下文运行中均需检查空闲显存，出现低显存警告时先排除并行图形负载，再用独立配置测试更小的缓存。

## 构建与验证

使用 x64 MSVC 2022 开发环境、CUDA 13.0、Git、CMake 3.24+ 及 Ninja。在项目根目录运行以下命令。首次配置需要访问 GitHub。默认编译目标为 SM 86，使用 8 行构建。该构建允许提示词匹配使用独立的 12 token 窗口。生成配置时加 `--no-lookup` 可以关闭扩展窗口，对齐本次参考引擎的 5 token 验证窗口。

```powershell
cmake -G Ninja -S . -B build-q4-win -DPEDAL_QWEN4=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-q4-win --target pedal-qwen4-bin --parallel 7
ctest --test-dir build-q4-win -R '^parity-' --output-on-failure
python -B -m unittest discover -s tests -p 'test_pedal_*.py'
```

也可以用 `-S qwen4` 单独配置。离线构建可传 `-DFETCHCONTENT_SOURCE_DIR_QWEN4_BASE=<已校验源码根目录>`，目录内应有 engine/ 和 LICENSE。此模式跳过下载校验，需自行核对归档。CTest 过滤器只选择 Pedal 的 parity 测试，依赖还会注册未编译的上游测试。

## 启动

先准备一份在兼容 Strata Control 上可运行的本地 JSON 配置。需要模型名 `qwen4-35b-a3b-ud-iq4_xs`、架构 `qwen4exp_q4_lite`、40 层主干与 native_experts.txt、PLE 分片、专家热度表、分词器、Q8 MTP 目录、CUDA DLL 目录和 Control 目录。测试使用了 Control 0.1.96、MTP 3。只使用可信配置，其 cwd、lib_dirs 和环境变量会传给本地进程。以下假设配置在仓库的 configs/local/iq4.json，且 Control 目录包含随包 Python。

```powershell
python -B tools/pedal_qwen4.py --source configs/local/iq4.json --engine build-q4-win/pedal-qwen4.exe --out build-q4-win/pedal.json --edition stable
$path = (Resolve-Path build-q4-win/pedal.json).Path
$cfg = Get-Content -LiteralPath $path -Raw -Encoding utf8 | ConvertFrom-Json
Push-Location $cfg.cwd
try {
    & .\python\python.exe -B -u -m serve.server --engine strata --config $path --host 127.0.0.1 --port $cfg.port --offline --no-api-key --parallel 1
} finally {
    Pop-Location
}
```

配置工具只写新文件。实验版把 `stable` 换为 `experimental`，把两处 `pedal.json` 换为 `experimental.json`。使用干净的 Control 源配置和终端，避免继承其他模型的 PEDAL_* 或 STRATA_* 变量。首次请求后检查配置中 log 指向的文件，首行应给出 pedal-qwen4.exe 的完整路径。服务绑定 `http://127.0.0.1:18739/v1`，按 Ctrl+C 退出。

两个版本的 `PEDAL_Q4_SCHEDULE=0`，动态分片由 `PEDAL_Q4_TILES=10` 指定。内部沿用 memory-fixed-test 基础预设。后文手调和历史实验均须省略 `--edition`，不能与命名版本混用。省略版本且不传参数仍使用早期手调默认值，不能用它复现稳定版。

## 性能复测

在另一个终端使用装有 requests 的 Python 运行以下命令。文件仅写计时和检查结果，模型生成的 Python 代码不执行。SQL 在只读的内存 SQLite 测试库中检查。

```powershell
python -B tools/bench_qwen4.py build-q4-win/pedal.json --run build-q4-win/pedal.results.json
python -B tools/bench_qwen4.py build-q4-win/pedal.results.json
```

比较 Strata 时先停止 Pedal，换用参考配置和同一测试程序。每次重启服务，保持同一权重、采样、MTP、KV 和预算。自动校准会改变 CPU 与 GPU 的分工。固定对照时在生成配置时传入 `--slots 2304 --pcie 0.30 --prefetch 2048`。参考配置也需设置相同的 `--expert-cache`、`--pcie-frac` 和预取环境变量，保留原始 exe 和单独日志。固定槽数会替代自动显存估算，其他显卡及桌面占用下需核对剩余显存。自动模式可用 `--reserve-mib` 调整预留量。

`--schedule` 控制 Pedal 的静态专家分片。0 沿用原始分片和量化，1 对齐四行边界，2 让最后完成该专家的线程立即量化，3 同时启用两项。L3 预取和实际计算采用相同分片。Qwen3.8 的加权切分针对动态任务，这里的工作线程每个都处理相同的专家列表。保留了上周的量化重叠策略，针对新权重重新实现分片。未启用 IQ3 专用搬运槽及 IQ4_NL 专用读法。

## 模型专用配置

| 模型 | 入口 | 专家缓存和草稿长度 |
|---|---|---|
| Qwen3.8 Flash Next IQ3_S | [原配置工具](../tools/pedal_profile.py) | 640 槽、MTP 4，另有 IQ3 专用复用槽 |
| Qwen4-35B-A3B UD-IQ4_XS | stable / experimental | 3200 槽、MTP 3 |
| Qwen4-35B-A3B UD-IQ4_XS | 旧版 3080 Ti + 5900X 预设 | 2688 槽、MTP 3 |
| Qwen4-35B-A3B UD-IQ4_XS | 3080 Ti + 5900X 内存实验 | 3200 槽、MTP 3 |
| Qwen4-35B-A3B UD-IQ4_XS | 原 fast.json | 2304 槽、MTP 3 |

在 3080 Ti 12 GiB 和 5900X 上，使用以下命令生成独立配置。源配置来自同一模型。工具会校验模型名、架构和 40 层专家格式，拒绝混入其他引擎调优项或命令行覆盖参数。预设按名称显式选择，不检测硬件，也不会改写系统环境变量。启动和测试时把上文的 pedal.json 换成 iq4xs-3080ti.json。

```powershell
python -B tools/pedal_qwen4.py --source configs/local/iq4.json --engine build-q4-win/pedal-qwen4.exe --out build-q4-win/iq4xs-3080ti.json --preset qwen4-35b-a3b-ud-iq4_xs-3080ti-5900x
```

固定 2688 槽占约 4.27 GiB，另有其他权重、KV 和临时缓冲。运行时核对日志中的实际槽数和剩余显存。预设保留大页、行预取及 L3 预取，PCIe 比例 0.30，关闭分片与量化重叠实验和扩展提示匹配。手动调参时省略 `--preset`。桌面显存紧张时可使用自动模式或下面的旧配置。

```powershell
python -B tools/pedal_qwen4.py --source configs/local/iq4.json --engine build-q4-win/pedal-qwen4.exe --out build-q4-win/fast.json --slots 2304 --pcie 0.30 --prefetch 2048 --no-lookup --schedule 0
```

## 复核三次冷启动

用同一配置连续启动三次，每次等服务就绪后运行一次 `--run`，分别保存 a.json、b.json、c.json。每次测完退出服务。保留每次启动日志，确保测到的端口和程序与配置一致。最后运行以下命令。

```powershell
python -B tools/bench_qwen4.py a.json --series b.json c.json
```

结果记录配置、题目和引擎启动日志首行的摘要，原始路径不写入结果。比较时忽略端口和日志路径，要求三次不同的引擎启动记录、相同配置和完整的 SQL/JSON 检查。旧版结果可单独汇总，缺少上述标记时无法加入三次验证。工具不能从结果文件证明运行顺序或排除其他进程干扰，需按实际顺序保留记录。

`all_starts_over_150` 要求每次启动的两轮合计都高于 150 TPS。`all_rounds_over_150` 还要求每一轮都高于 150 TPS。计算均使用未舍入的解码量和时间。

## 可选的 AVX2 点积实验

此实验针对本机 Zen 3 的 CPU 专家路径。原有预设默认关闭。为保留旧程序，在另一构建目录配置同一目标，或在配置时指定 `-DPEDAL_BIN_DIR=<新的程序目录>`。使用支持 AVX2、FMA 和 F16C 的 x64 主机。下列示例沿用上文的构建目录，要求其中的程序已包含这次改动。

```powershell
ctest --test-dir build-q4-win -R '^parity-' --output-on-failure
python -B tools/pedal_qwen4.py --source configs/local/iq4.json --engine build-q4-win/pedal-qwen4.exe --out build-q4-win/avx2.json --preset qwen4-35b-a3b-ud-iq4_xs-3080ti-5900x --xs-avx2
```

以 avx2.json 启动独立服务。在生成首个回答后，核对日志中的 `pedal-qwen4: IQ4_XS/Q4_K AVX2 active`。旧版程序不识别这个开关。重新用原配置启动即可回退。

新代码只处理 2048 列的 IQ4_XS 和 512 列的 Q4_K 单行点积。IQ4_XS 在两个 128 位分区内分别解码低、高半字节，Q4_K 在寄存器内展开各组缩放值。保留原乘加、符号处理和浮点归约次序。独立的 parity-xs 测试将两种实现分别与原始 AVX2 点积逐位比较，包括非对齐输入和激活为 −128 的情形。

服务就绪后，用同样的命令测试各版本，每次指定新结果文件。下面的命令会在计时完成后追加六道独立推理题。保存评分和摘要，不保存生成文本。

```powershell
python -B tools/bench_qwen4.py build-q4-win/avx2.json --run build-q4-win/avx2.results.json --quality
```

检查 avx2.results.quality.json 的每个布尔值。题目包括中文信息抽取、Python 引用、取整、逻辑排序、版本合并和循环追踪。按 JSON 的类型、值、数组顺序及正常结束严格判分，额外代码围栏或不同的对象结构会导致失败。逐位相同只针对被测点积，CPU/GPU 自适应分工下的完整回答仍可能变化。使用 `--quality` 还会在同目录的 `*.hashes.json` 保存回答和思考文本各自的 SHA256、生成长度和结束原因，按预热、八条计时请求、六条补充题的顺序排列。

## 3200 槽内存实验

仅适用于同一 Qwen4 权重和 3080 Ti + 5900X。保留旧版 2688 槽配置，使用单独的配置和全新日志。此实验会压缩显存余量。Windows 可能把 GPU 页移到系统内存，长上下文和其他显存负载下的性能未经确认。切回原服务只需停止实验进程并用原配置启动。

```powershell
python -B tools/pedal_qwen4.py --source configs/local/iq4.json --engine build-q4-win/pedal-qwen4.exe --out build-q4-win/mem1.json --preset qwen4-35b-a3b-ud-iq4_xs-3080ti-5900x-memory-test
```

沿用上文的 Control 服务启动步骤，使用 mem1.json。确认专家权重获得 2 MiB 大页，PLE 表已锁在内存，实际缓存为 3200 槽。主线程在最后一颗物理核，`STRATA_FUSE_WAIT=2` 只合并计划等待。GPU 在等 CPU 专家时尝试向 L2 预取下一层前 4 MiB 权重。CPU 每层最多预取两个非驻留专家。这只限制预取，模型选中的专家全部参与计算。预留值为 1536 MiB，加载后的实际空闲量见日志。实验保留 0.30 分流和原来的推理设置，未启用 AVX2 实验。

```powershell
python -B tools/bench_qwen4.py build-q4-win/mem1.json --run build-q4-win/mem1.results.json --quality
python -B tools/bench_qwen4.py build-q4-win/mem1.results.json --engine-log build-q4-win/mem1.engine.log
```

诊断时只在这个进程运行这一套题。脚本核对启动标识和生成量，排除预热与补充题。等待和 CPU 耗时按验证窗口加权。日志的命中率分母排除了 PCIe 读取，`resident_pct_all_routes` 使用全部路由作分母。显存命中、PCIe 和 CPU 占比描述分工，不能推算出实际内存带宽。

另用 mem2、mem3 文件各重启一次，按上文的 `--series` 命令复核三次。检查 `all_starts_over_160` 与 `all_rounds_over_160`，同时逐项比较评分和摘要。速度标记不代表质量通过。

同一组参数也可用于固定调度对照。创建配置时把预设改为 `qwen4-35b-a3b-ud-iq4_xs-3080ti-5900x-memory-fixed-test` 并更换输出文件名。该版本额外设置 `STRATA_REPEATABLE=1`、`STRATA_ADAPT_LAG=0`、`STRATA_ADAPT_ASYNC=0`，固定草稿窗口，关闭预填充 CPU 分担及自适应重叠，保留显式的 0.30 PCIe 分流。与同样固定调度的 3200 槽配置比较，可检查绑核、合并等待和预取对回答的影响。调整专家缓存大小会改变 CPU 和 GPU 的分工，两者浮点舍入不同，不能保证与 2688 槽版本逐字相同。

## 可选的 Qwen4 复用与分段搬运

使用本次构建的程序和干净源配置。旧版二进制不支持 `--version --transfer-api` 的能力标记，配置工具会拒绝启用这两项实验。只在前述两个内存实验预设下开放，均默认关闭。保持单卡、单并发、串行窗口和映射内存取数，不能与 IQ3 专用配置混用。

```powershell
python -B tools/pedal_qwen4.py --source configs/local/iq4.json --engine build-q4-win/pedal-qwen4.exe --out build-q4-win/both.json --preset qwen4-35b-a3b-ud-iq4_xs-3080ti-5900x-memory-fixed-test --reuse-slots 1 --split-blocks 20
```

- `--reuse-slots` 取 0 至 6，每层独立存储相同数量的专家，40 层每增加一槽多用 65 MiB 显存。优先保护当前计划引用的槽，未命中时只用原本会写入暂存区的专家填充。复用命中也保留主缓存写入。标签不跨请求。首次填充的请求提交后读回有效槽，逐字节比对原始权重。检查启动日志中的 `reuse active`、预热后的 `reuse checked` 及逐请求 `reuse demand`。
- 复现最终版验证时在上述命令末尾追加 `--audit-reuse`。每次有填充的请求结束时，读回仍有效的所有复用槽。若内容与主存原始权重不同则停止服务。该检查会引入额外回读开销，无法覆盖已经被替换的中间版本。
- `--split-blocks` 取 8、20、32，指定每段复制的 CUDA 线程块数，0 表示关闭。用单独的 CUDA 流先传 gate/up，在它们参与计算时传 down，读取 down 前必须等后段完成。核对 `pedal-qwen4: split`，分界为 1114112 字节，整块为 1703936 字节。没有对应日志时不能据此认定实验生效。
- 使用相同配置分别省略其中一个或两个开关做对照。关闭复用时也去掉 `--audit-reuse`。运行 `--quality` 和 `--engine-log` 后检查摘要、验证字节数和 `reused_pct`。该比例按计划搬运字节计算。逐请求校验时应有 `reuse_readbacks` 等于 `reuse_filled_requests`，两者都含预热和补充题。
- `engine.rounds` 分轮列出每个验证窗口的生成量、解码耗时、等待 GPU 的耗时和 CPU 专家耗时，只统计计时题。三次验证还要看 `all_rounds_over_180` 和 `all_starts_over_180`。

可在配置好 CUDA 工具链的 Windows 开发者终端直接测试分段内核。覆盖映射主存、设备内存、独立目标和未触及区域。

```powershell
nvcc -arch=sm_86 -std=c++17 -Iqwen4 tests/qwen4_range.cu -o build-q4-win/qwen4_range.exe
& .\build-q4-win\qwen4_range.exe
```

## Qwen4 CPU 专家实验

只适用于本机 5900X、3080 Ti、40 层 IQ4_XS/Q4_K、固定调度内存实验预设。请使用新编译的程序与干净的 Qwen4 源配置，另存配置和日志。保留 3200 主缓存槽，显存余量较小。独立 XS 开关不适用于这个预设。与复用槽及 PCIe 分段同时测试时，使用下文的组合方式。

```powershell
python -B tools/pedal_qwen4.py --source configs/local/iq4.json --engine build-q4-win/pedal-qwen4.exe --out build-q4-win/cpu.json --preset qwen4-35b-a3b-ud-iq4_xs-3080ti-5900x-memory-fixed-test --cpu-path 3 --cpu-prefetch 1
```

| 参数 | 行为 |
|---|---|
| 省略两个参数 | 同一程序的原始两阶段对照 |
| `--cpu-path 1` | 一次发布静态任务，主线程也分片，专家各自完成量化并通知 Down |
| `--cpu-path 2` | 在 1 的基础上，单 token 的 Gate 和 Up 交错读取，共用输入激活和比例 |
| `--cpu-path 3` | 在 2 的基础上，为单 token 使用固定长度的 Q4_K Down 行内核 |
| `--cpu-prefetch 1` | 预测预取范围与 12 份计算分片对齐。最后 5 个工作线程分担主线程的预取范围 |
| `--cpu-prefetch 2` | 同样对齐，仅提前读 Gate/Up。Down 保持完整计算 |

预取选项依赖 CPU 实验路径，省略时沿用原先的预测预取。检查日志中实际出现 `pedal-qwen4: CPU pipeline=3 lanes=12 pf=1`、11 个工作线程和主线程位于逻辑处理器 22、静态分片及 L3 预取已启用。CPU 分片假定本机的物理核心顺序，未对其他拓扑调优。任一布局或算术条件不符会保留原生路径。

每次启动只测一组两轮，按上文的 `--quality`、`--engine-log`、`--series` 复核。对比各轮的 CPU 毫秒、GPU 等待和每窗口生成数。`approx_cpu_us_per_expert` 用日志中四舍五入后的平均工作量估计，包含访存和同步开销。`--series` 分别汇总三次启动的第一轮和第二轮，`second_round_change_pct` 为第二轮相对变化，负数表示掉速。三次冷启动的六轮都超过 180 TPS 才算速度达标。沿用原来的日常启动器即可回退。

## 专家大页优先和组合测试

仅在 Windows 单卡 Qwen4 UD-IQ4_XS 固定调度内存实验中启用。程序需支持 `--version --arena-api`，并使用自动 PLE 驻留策略和私有专家内存。原来的 CPU 和搬运单项测试仍可独立运行。

```powershell
python -B tools/pedal_qwen4.py --source configs/local/iq4.json --engine build-q4-win/pedal-qwen4.exe --out build-q4-win/combined.json --preset qwen4-35b-a3b-ud-iq4_xs-3080ti-5900x-memory-fixed-test --arena-first --cpu-path 3 --cpu-prefetch 1 --reuse-slots 1 --split-blocks 32 --audit-reuse
```

只改加载顺序时保留 `--arena-first`，省略之后的选项。生成同程序对照时再去掉 `--arena-first`。每项使用单独的新输出文件，不修改原始配置。日常启动器不加载实验程序。

先检查日志顺序。应依次出现 `PLE lock deferred`、专家内存的 `large pages (2097152 B,` 和 `PLE table locked in RAM after arena`。两次 PLE 记录的行数、字节数和格式必须相同。内存策略未准入、专家映射失败、可用 RAM 余量不足或锁表检查失败时实验会退出。系统若降级为普通页，测速工具拒绝认定大页实验成功。大页优先只调整分配顺序，无法保证系统可分配大页。

组合实验同时检查 `CPU pipeline=3 lanes=12 pf=1`、`reuse active slots=1`、`split` 的 `blocks=32`。复核实际 3200 槽、2 MiB 大页、PLE 未被解锁、每次填充后回读通过和各验证宽度的分段日志。比较同程序的三次冷启动，以及同请求的回答与思考文本摘要、长度、停止原因、专家和草稿计数。初始化和逐请求回读与引擎报告的解码速度分开解读。

## Qwen4 草稿同步和融合验证实验

仅用于 3080 Ti 与 5900X 的 UD-IQ4_XS 固定调度实验。程序需支持 `--version --verify-api`。沿用 3200 槽、CPU 路径 3、预取 1、MTP spec 3 和原接受阈值。不要叠加大页优先、额外复用槽或分段搬运实验。

```powershell
python -B tools/pedal_qwen4.py --source configs/local/iq4.json --engine build-q4-win/pedal-qwen4.exe --out build-q4-win/verify.json --preset qwen4-35b-a3b-ud-iq4_xs-3080ti-5900x-memory-fixed-test --cpu-path 3 --cpu-prefetch 1 --verify-path both
```

| 选项 | 运行路径 | 日志检查 |
|---|---|---|
| 省略 `--verify-path` | 同程序 CPU 对照 | 下列两个标记均无 |
| `tail` | 贪心 MTP 已发布有效草稿后，复用原有延迟同步机制，在下一次使用草稿缓冲区前等待流完成 | `greedy MTP tail enabled` |
| `merge` | [CUDA 融合内核](../qwen4/pedal_verify.cuh) 先读取 GPU 命中行，CPU 发布后再读映射缺失行，按原顺序进行加权和共享专家加法 | `mapped verify T=`，本组题目覆盖 2 至 5 |
| `both` | 同时启用 | 两类标记均有 |

融合路径只覆盖单组、8 个专家、2048 维且满足格式与对齐条件的部分驻留窗口。侧流仍先汇合，单 token 走原路径。前文的 CUDA 独立测试也会检查延迟发布、混合命中、全命中和全未命中，逐位比较输出及边界。

每次使用新日志。用 `--engine-log` 核对 `mtp_tail` 和 `merge_windows`。这两个字段记录进程内观察到的路径，不能当作每个窗口的调用次数。`verify_ms_per_window` 和 `draft_ms_per_window` 按计时题的验证窗口数加权，分母不含预热或补充题。`drafts_accepted` 和 `drafts_proposed` 来自请求总计，包含后缀草稿。仅比较同配置、同题、同质量的三次启动。

### 5900X 工作线程对照

将上面的 `--verify-path both` 换成 `--cpu-workers 4` 或 `--cpu-workers 8`，并使用不同的输出文件。两个独立实验分别绑定 2、4、6、8 或 2 至 16 的偶数逻辑处理器。主线程另绑 22 并参与计算，PCIe 分工保持 0.30。此处 `pf=1` 表示请求的策略。只有 11 个工作线程和主线程共同计算时才走专用的 12 切片预取，较小线程池会走普通 L3 分片。不指定线程时沿用引擎的硬件拓扑选择。

### 四线程共享 L3 和任务队列

下列实验仅供本机 5900X 的 Qwen4-35B-A3B UD-IQ4_XS 固定调度使用。主线程参与计算，PCIe 分工 0.30，不叠加验证融合或额外复用槽。程序需支持 `--version --four-api`。每组用新配置和日志。

```powershell
python -B tools/pedal_qwen4.py --source configs/local/iq4.json --engine build-q4-win/pedal-qwen4.exe --out build-q4-win/four.json --preset qwen4-35b-a3b-ud-iq4_xs-3080ti-5900x-memory-fixed-test --cpu-path 3 --cpu-prefetch 1 --cpu-workers 4 --four-path l3-tiles16
```

| `--four-path` | 逻辑处理器 | L3 预取 | 每个专家各阶段的任务分配 |
|---|---|---|---|
| 省略 | 2、4、6、8 | 原四片 | 静态五片 |
| `local` | 14、16、18、20 | 原四片 | 静态五片 |
| `l3` | 同上 | 五片 | 静态五片 |
| `tiles8` / `tiles16` | 同上 | 原四片 | 动态 8 / 16 片 |
| `l3-tiles8` / `l3-tiles16` | 同上 | 五片 | 动态 8 / 16 片 |

本机 12 到 23 号逻辑处理器共享 32 MiB L3，主线程在 22。五片预取让四名工作线程先读取各自的静态分片，再各读主线程分片的四分之一。动态分片时预读到的权重在共享缓存内供任意参与者使用。预测只影响提前读取，不参与实际路由。

动态队列按完整行领取 Gate/Up 和 Down 工作，所有 Gate/Up 工作都分发后才能领取 Down 工作。每个专家由最后完成 Gate/Up 的线程量化并发布，其他线程读取前检查发布状态。每批任务结束仍要等全部线程归位。

用 `--engine-log` 检查 `pool_cores`、`host_core`、`five_slice_l3`、`tiles_per_expert` 和 `fixed_pcie_frac`。按轮查看 `cpu_pct_all_routes`、`approx_cpu_us_per_expert` 和 `tokens_per_window`，区分 CPU 任务增加与相同任务变慢。日志里的 `cache_hit_pct` 表示专家权重的显存缓存命中率，不能用来估计处理器的 L3 命中率。原四线程入口仍可独立使用。

### 四线程 AVX2 与 GPU 行等待

从 `--four-path l3-tiles8` 出发，使用支持 `--version --vector-api` 的独立程序。仅开启需要测量的选项。保留相同程序，去掉下面三个实验选项即可生成同版对照。

```powershell
python -B tools/pedal_qwen4.py --source configs/local/iq4.json --engine build-q4-win/pedal-qwen4.exe --out build-q4-win/vector.json --preset qwen4-35b-a3b-ud-iq4_xs-3080ti-5900x-memory-fixed-test --cpu-path 3 --cpu-prefetch 1 --cpu-workers 4 --four-path l3-tiles8 --vector-path both --stage-rows --pcie-side
```

| 选项 | 实验内容 | 核对方法 |
|---|---|---|
| `--vector-path packed` | 将同一激活的相邻组按低半和高半预排，跨 Gate 和 Up 的多行复用 | `packed_iq4_xs` |
| `--vector-path paired` | 两个 Q4_K 输出行交错使用同一激活，各自保留原先累加顺序 | `paired_q4_k` |
| `--vector-path both` | 两项 AVX2 改动同时启用 | 上述两个标记均为真 |
| `--stage-rows` | GPU 命中行先写入临时缓冲，CPU 缺失行等发布后再读取，最后使用原生加权归约 | `staged_windows`，本组题目覆盖 2 至 5 |
| `--pcie-side` | 允许原生 PCIe 分支使用独立 CUDA 流 | 配置的 `STRATA_PCIE_SIDE=1`，实际重叠时长需要 GPU 跟踪确认 |

两项 AVX2 改动只用于单激活专家。一个专家同时处理多个 token 时保留原生算术。分块行搬运仅用于匹配布局、单组部分驻留验证，等相关侧流汇合后运行。即使所有行都来自 GPU，也保留一次 CPU 发布等待。用上文 CUDA 独立测试检查延迟发布和输出边界。不要与 `--verify-path` 或复用缓存实验混用。等待 GPU 的计时包含计算、拷贝和同步，无法据此单独估算总线带宽。

## Qwen4 四线程跨启动实验

此实验仅支持以上 5900X 固定配置，需启用双 AVX2 内核、行搬运和 PCIe 侧流。用同一份可执行文件创建对照与候选，各次启动使用独立配置和日志。配置工具先检查 `--bandwidth-api`，不会给 3.8 Flash Next 或日常 Qwen4 入口设置这些选项。

```powershell
python -B tools/pedal_qwen4.py --source configs/local/iq4.json --engine build-q4-win/pedal-qwen4.exe --out build-q4-win/band-1.json --preset qwen4-35b-a3b-ud-iq4_xs-3080ti-5900x-memory-fixed-test --cpu-path 3 --cpu-prefetch 1 --cpu-workers 4 --four-path l3-tiles8 --vector-path both --stage-rows --pcie-side --bandwidth-path both
```

| `--bandwidth-path` | 作用 | 日志解析字段 |
|---|---|---|
| 省略 | 同程序 US11 对照 | 两项均关闭 |
| `cpu` | 预测路由每 8 行检查是否有正式任务，预热专家权重时每 2 KiB 检查一次，使用 T1 缓存提示 | `bandwidth_prefetch` |
| `gpu` | PCIe 汇合后即可提交行搬运，允许与下一层 L2 预取重叠，最终归约前仍等待共享流 | `early_rows_windows` |
| `both` | 同时启用上述两项 | 同时核对两个字段 |
| `no-l2` | 仅关闭下一层 GPU 预取，保留硬件缓存与 CPU 原有预取 | 配置 `STRATA_L2_PF=0`，没有下一层预取日志 |
| `router` | 每 8 行检查预取中止，保留原权重读取。单独检查 `--router-api` | `cancellable_router` 为真，`bandwidth_prefetch` 为假 |

缓存提示不保证命中。提前搬运仍须遵守 CPU 发布标志，日志仅说明建图路径。每个进程执行同一份预热、两轮计时和补充题。使用 `tools/bench_qwen4.py first.json --series second.json third.json` 汇总三次启动。启动极差为三次各自 TPS 的最大值减最小值，`round_range_tps` 分别统计第一轮和第二轮的跨启动极差，`min_round_tps` 是六轮中的最低值。比较摘要、停止原因和计数后再判定速度，使用未舍入值。

## 四线程 CPU 专家分片和诊断

沿用四线程双内核对照，省略 `--bandwidth-path`。原八片分工不变。可额外传入 `--expert-tiles 5` 或 `--expert-tiles 10` 单独测试。CPU 调度模式仍为 3，查看日志的 `tiles` 获取实际片数。该选项不改变四个工作线程与主线程的绑核位置，不能与其他预取、重叠实验混用。

```powershell
python -B tools/pedal_qwen4.py --source configs/local/iq4.json --engine build-q4-win/pedal-qwen4.exe --out build-q4-win/lanes-8.json --preset qwen4-35b-a3b-ud-iq4_xs-3080ti-5900x-memory-fixed-test --cpu-path 3 --cpu-prefetch 1 --cpu-workers 4 --four-path l3-tiles8 --vector-path both --stage-rows --pcie-side --expert-tiles 8
```

- 诊断时另建配置并添加 `--lane-trace`。该选项会在运行中抽样读取权重，正式测速请省略。每个参与线程每 4096 批输出一次累计数据。0 至 3 为工作线程，4 为主线程。使用 `tools/bench_qwen4.py results.json --engine-log run.engine.log` 查看 `lane_trace`。只使用预热后、补充题前五路齐全的快照间隔。
- 工作量按 Gate/Up 行数乘 2176 加上 Down 行数乘 288 字节计算。该值反映逻辑权重分工，不能当作 DDR 读取量。等待占比只统计 Down 等待本专家量化结果的时间，占线程参与专家阶段的比例，不含等待 GPU 或未进入任务的空闲时间。
- `first_read_ticks_histogram` 为每 16 个 Gate 任务一次的随机缓存行首读抽样，单位为 TSC 刻度，分箱宽 32，末箱大于等于 256。包含测时开销、缓存、地址转换与争用。它不能直接换算为 L3 命中率。
- [频率采样](../bench/qwen4_frequency.py) 的 `frequency_samples(path)` 上下文管理器在测量期间每半秒采集 Windows PDH 报告的频率、处理器性能百分比与忙碌比例，记录使用 Python `perf_counter` 时间轴。只在独立诊断进程使用。
- 停止模型后，在 x64 MSVC 开发环境从仓库根目录编译 [内存读取测试](../bench/qwen4_memory.cpp)。固定到本机 5900X 配置的逻辑处理器，2 次预热后记录 9 次有效读取 GB/s，另报独立的随机首读延迟。其他处理器先检查绑核位置。大工作集超过共享缓存，吞吐仍不同于推理同时的硬件内存控制器流量。

```powershell
cl.exe /nologo /O2 /EHsc /std:c++20 /arch:AVX2 /Iqwen4 bench\qwen4_memory.cpp /Fo:build-q4-win\memory.obj /Fe:build-q4-win\memory.exe
.\build-q4-win\memory.exe
```

## Qwen4 四线程 10 分片 AVX2 实验

以四工作线程、主线程参与、动态 10 片、原有双内核、行搬运和 PCIe 侧流为本组基线。省略 `--decode-path` 生成对照。此选项要求新程序通过 `--decode-api` 检查，不能与带宽试验、诊断采样或旧 XS 覆盖混合。其他线程设置和模型的入口保持不变。

```powershell
python -B tools/pedal_qwen4.py --source configs/local/iq4.json --engine build-q4-win/pedal-qwen4.exe --out build-q4-win/decode-control.json --preset qwen4-35b-a3b-ud-iq4_xs-3080ti-5900x-memory-fixed-test --cpu-path 3 --cpu-prefetch 1 --cpu-workers 4 --four-path l3-tiles8 --vector-path both --stage-rows --pcie-side --expert-tiles 10
```

| `--decode-path` | 实际工作 | 对照日志 |
|---|---|---|
| `single` | 仅替换单 token IQ4_XS Gate/Up。奇偶子块在两个 128 位半区提取比例 | `decoded_token_counts` 含 1 |
| `shared` | 2 至 5 个 token 命中同一专家时共享查表、权重符号及比例，按激活分别累加 | `decoded_token_counts` 含观察到的多 token 数 |
| `down` | 单 token Q4_K Down 预先对齐激活、合并相邻校正项，逐行复用 | `aligned_q4_k` 为真 |
| `gate`、`single-down`、`shared-down`、`all` | 依次为两种 Gate/Up、单 token 两项、多 token Gate/Up 与单 token Down、全部三项 | 同时检查对应标记 |

多 token 路径保留普通模式和窗口不变模式各自的浮点归约。更宽分组使用原生实现。标记说明程序执行过该路径，不能据此计算使用频率。不要把单行计算或某一个请求的峰值计为整模稳定速度。

在推理停止时可独立运行 5900X 对照测试。Windows 绑定逻辑处理器 16，比较 1 和 96 份权重，先逐位核对，再对 10 个实际切片分别计时。行耗时含整个 token 组。正式复测每次使用新进程、新日志及同样的预热和请求顺序。

```powershell
cmake --build build-q4-win --target pedal_q4_decode_bench
.\build-q4-win\pedal_q4_decode_bench.exe
```

## dsh 长输出回放

[长请求工具](../tools/bench_qwen4_long.py)只接收本地 dsh v4 中 `pedal-qwen4` 的纯文本首轮。使用安装了 requests 和 zstandard 的 Python。以同一份输入分别启动两个版本，每次独立启动、相同端口、无历史缓存。以下示例使用专门的本机测试端口 18740。先将使用该端口的单独配置交给 Control 启动，确认没有其他 GPU 测试或 dsh 请求。每次启动只执行下面的一条回放命令。

```powershell
python -B tools/bench_qwen4_long.py --session $sessionFile --port 18740 --seed 42 --quality --out build-q4-win/stable-long.json
# 停止上一个测试进程，启动另一版本后再执行下一行
python -B tools/bench_qwen4_long.py --session $sessionFile --port 18740 --seed 42 --quality --out build-q4-win/gate-long.json --compare build-q4-win/stable-long.json
```

只选允许在本机回放的会话。程序把系统消息、用户消息和工具定义发送到显式指定的本机服务，不执行模型返回的调用。只写计数、计时和摘要。运行前核对服务身份和日志设置。不要把 dsh 会话复制到源码目录。历史思考、之前的工具结果、图片和并发请求不在本工具的重放范围内。

默认沿用 Xhigh 的 32768 输出预算。省略种子时只能观察实际速度。固定种子复测时继续使用原有采样分布，对比请求、分词、思考、正文、工具参数、长度与停止原因。任意一项输出不一致时不计算同输出加速比。`--limit 8192` 会改变思考预算，只用于独立筛选。报告速度采用引擎的 `predicted_per_second`，避免把思考结束时强制插入的 token 计入解码吞吐。验收临界值时应从引擎日志汇总原生生成量与解码时间。

### 单轮 JSON 格式

使用 `tools/pedal_qwen4.py` 生成配置时，可为 `--edition experimental` 添加 `--json-format`。输出路径必须是新的。工具在输出旁创建独立的 `.tokenizer` 目录，保留原词表、合并表和 token 类型，只调整这一份聊天模板。切回原配置即可撤回。

对于无工具、只有一条用户文本的请求，模板在文本同时提及 JSON 与返回或输出动词时，添加一条通用系统提示。明确要求仅返回 JSON 时强调不要添加多余字段和包装，普通 JSON 请求则先强调核对中间结果，再按要求给出值。匹配是简单的文字判断，可能误触发或漏判。已有系统指令、开发者指令、多轮、工具和非纯文本请求沿用原模板。该选项改变匹配请求的模型输入，不做输出改写，也不保证符合任意 JSON Schema。

复测应标注启动和会话状态，按顺序分别记录冷启动六题、连续请求、长回放后的六题。不同模板的短题只比较严格得分和用时。工具回放需要额外比对分词和全部输出摘要。参见[格式检查结果](QWEN4-2026-12-26.md#长输出与格式检查)。

### 窗口与质量验收

两个版本都保留 `--spec 3`，其中包含 1 行输入，MTP 最多提出 2 个草稿。后缀预测可以另外扩展窗口。配置生成时会检查元数据和原始参数是否冲突。不要单独加 `--mtp-max-t 3`，它也会改变后缀窗口和预热过程。

`--quality` 在长请求计时结束后，用同一进程跑六道固定题。只记录判分、停止原因和内容摘要。两组都要加该选项。答案错误、检查缺失、思考或答案摘要不匹配时，工具以非零状态退出并保留结果，不报告可比加速比。两组新实现之间互相匹配后，仍需与原版对照。参见[窗口对照结果](QWEN4-2026-12-26.md#长输出与格式检查)。

## 源码与许可

[搬运补丁](../qwen4/transfer.patch) 将 [C++ 复用规划](../qwen4/pedal_transfer.inl) 和 [CUDA 分段拷贝](../qwen4/pedal_range.cuh) 接入验证路径。两项开关默认关闭。

[CPU 分片实现](../qwen4/pedal_cpu.inl) 和 [AVX2 行内核](../qwen4/pedal_xs.inl) 通过原有引擎补丁接入。编译后可用 `ctest --test-dir build-q4-win -R "^parity-" --output-on-failure` 检查。

本目标基于 [Strata 0.1.94 的 MIT 源码](https://github.com/Niko1221/Strata/tree/20026432573c5bef61c1a5fcfaca02d79dc98886/engine)，归档 SHA256 见 [CMakeLists.txt](../qwen4/CMakeLists.txt)。构建时只在构建目录内应用 [Pedal 补丁](../qwen4/engine.patch) 并编译 [调度实现](../qwen4/pedal_qwen4.hpp)。推理使用上游的 Qwen4 计算图、CUDA 算子及 GGUF 读取器。Control、CUDA 库和权重需要另外准备。分发时保留 NOTICE、依赖许可证及第三方声明。结果和局限见[优化复盘](QWEN4-2026-12-26.md)。
