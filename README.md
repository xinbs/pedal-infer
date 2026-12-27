# Pedal

**Windows 上的 CPU 与 GPU 混合推理引擎** · v0.1.0 · [构建](#编译) · [本地 API](#启动本地服务) · [测试记录](specs/001-pedal-infer/verification.md) · [代码来源](docs/PEDAL_SOURCES.md)

Pedal 让 CPU 和 NVIDIA 显卡分担混合专家模型的计算。常用专家留在显存，其他专家由 CPU 在主存中计算，或分批搬到 GPU。首版为 **Qwen3.8 Flash Next IQ3_S** 提供单卡配置、C++/CUDA 引擎和兼容 OpenAI Chat Completions 的本地文字 API。

> 本仓库提供源码。运行前需自行准备已转换的模型包、GGUF 分片、分词器、MTP 草稿层和专家热度表。各项输入见[启动说明](#启动本地服务)。

**Qwen4-35B-A3B UD-IQ4_XS** 在 3080 Ti + 5900X 上使用[四工作线程、10 分片稳定版](docs/QWEN4.md)。新增的 AVX2 Gate/Up 解码仅在实验版开启。参见[同机对照与优化复盘](docs/QWEN4-2026-12-26.md)。下文的默认配置和数据仍对应 Qwen3.8。

**DeepSeek V4.1 Flash 1214 GSQ-RCO-IQ1_S** 的[第一测试版](docs/DEEPSEEK1214.md#构建第一测试版)保留六个路由专家，复用预填充显存进行 CPU/GPU 混合解码。在 RTX 3080 Ti 12 GiB、5900X 和 128 GiB 内存上，[六轮加权 17.84 TPS，最低 17.25 TPS](docs/DEEPSEEK1214.md#10-槽六轮复测)。

提交前请阅读[仓库提交规则](AGENTS.md)。个人资料、运行配置、会话、模型和原始测试记录仅限本地。

## 实测表现

Windows 11 · RTX 3080 Ti 12 GiB · Ryzen 9 5900X · 128 GiB DDR4-3200 · IQ3_S · MTP 开启

| 桌面状态 | 第一轮 | 第二轮 | 第三轮 | 合计解码速度 |
| --- | ---: | ---: | ---: | ---: |
| 正常亮屏 | 45.45 | 46.38 | 46.49 | **46.10 token/s** |
| 锁屏，系统仍报告显示开启 | 48.55 | 48.74 | 48.59 | **48.63 token/s** |

每轮冷启动，先预热三次，再串行运行七道固定题。每组用 9,219 个正式输出 token 除以总解码秒数，包含思考，排除加载、预热和读题。亮屏三轮与本机参考构建逐项核对，含预热共 11,523 个生成位置及 30 次请求的结束原因全部相同。锁屏期间后台占用也降低了，不能把全部差异归因于锁屏。详见[测量方式与适用范围](specs/001-pedal-infer/verification.md)。

## 做了哪些优化

- 四个 CPU 工作线程分配专家计算任务，在 AVX2 内核中预取后续权重。
- Windows 优先分配专家权重的大页内存，再锁定 PLE 表。实际是否使用大页以启动日志为准。
- 通过独立的 CUDA 流分批搬运权重。每层最多额外缓存六份专家数据，重复使用时保留原始字节。六槽配置在测试模型上额外使用约 562 MiB 显存。
- 配置启用 MTP，验证窗口最多四个 token。关闭路由偏置和尾部专家跳过。首个有数据的请求结束时检查复用槽中的字节。单项检查通过仍需做端到端验证。

## 目录导航

| 入口 | 用途 |
| --- | --- |
| [启动配置](tools/pedal_profile.py) | 生成独立配置，保留原有文件 |
| [Python 服务](serve/server.py) | 接收请求、合并采样选项、调用引擎 |
| [生成循环](src/program/generate.cpp) | 验证 MTP 草稿、处理停止条件、提交缓存 |
| [CPU 工作线程](src/kernels/cpu/pool.cpp) | 为每个专家划分任务并分配计算 |
| [权重复用计划](include/strata/core/iq3_reuse.hpp)与[显存实现](src/core/iq3_reuse.inl) | 分配槽位、保留正在读取的权重、校验数据 |

## 编译

在仓库根目录打开 Visual Studio 2022 的 x64 开发者 PowerShell，准备 Git、Python 3.10 及以上版本和 CUDA Toolkit。测试使用 MSVC 14.44、CUDA 13.0 和 Ninja。以下命令面向计算能力 8.6 的显卡，首次配置会下载[固定版本的 ggml](docs/PEDAL_SOURCES.md)。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-build.txt
cmake -G Ninja -S . -B build-pedal -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=ON -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=86-real
cmake --build build-pedal --parallel 6 --target strata iq3_reuse_test adapt_async_default_test pool_tasks_test iq_avx2_parity qsa_nr_parity native_grouped_parity serve_stop_bound_test
ctest --test-dir build-pedal --output-on-failure -R '^(iq3_reuse_test|adapt_async_default_test|pool_tasks_test|iq_avx2_parity|qsa_nr_parity|native_grouped_parity|serve_stop_bound_test)$'
python -B -m unittest discover -s tests -p 'test_pedal_*.py'
```

为兼容上游工具，生成的程序仍叫 `strata.exe`，环境变量仍使用 `STRATA_` 前缀。显卡测试需要空闲显存。尚未验证其他平台、显卡或模型。

## 启动本地服务

准备好同一版本的输入文件，按实际目录替换以下示例路径。

| 参数 | 输入 |
| --- | --- |
| `--pack` | 已转换的 IQ3_S 包，含 `tokenizer/`、`index.txt`、`dense.bin` 和 `native_experts.txt` |
| `--native` 和 `--ple-gguf` | 测试所用 GSQ-RCO-IQ3_S 双分片的第一、第二个 GGUF |
| `--mtp` | 匹配的 Q2_0 S2 草稿层目录，含 `experts.bin`、`dense.bin`、`dense.txt` 和 `draft_vocab.bin` |
| `--profile` | 匹配的专家热度表，测试用表与[上游文件](https://github.com/DevDock-AI/Speedy/blob/8f0d2e38da87896a0c0d69abda34005339b80f20/data/expert-profile.bin)相同 |

```powershell
python tools/pedal_profile.py --pack .\models\pack --native .\models\part1.gguf --ple-gguf .\models\part2.gguf --mtp .\models\rt-tuned --profile .\models\expert-profile.bin
python -B -m serve.server --engine strata --config build-pedal/local.json --host 127.0.0.1 --port 18080 --offline
```

服务就绪后，在另一个 PowerShell 窗口运行 `Invoke-RestMethod http://127.0.0.1:18080/health`。本地 API 地址为 `http://127.0.0.1:18080/v1`，模型标识为 `qwen3.8-flash-next-iq3_s`。在服务窗口按 Ctrl+C 停止。

- 生成器默认使用四个逻辑处理器 `2 4 6 8`。可通过 `--cores` 指定四个不同编号。
- 六槽配置在初始化复用缓存的时刻需要约 2,098 MiB 可用显存（含 1,536 MiB 预留）。遇到 `iq3-reuse: unsupported configuration or insufficient free VRAM` 时，先核对模型与启动设置，并释放显存后重试。服务不会自动降低精度或缩减缓存。
- `--slots 0` 只关闭额外复用缓存。其余优化保持启用。引擎在未设置相应开关时保留上游路径。
- 已有配置和同名日志会被保留。若要生成对照配置，请使用 `--out build-pedal/other.json` 并在启动时指定该文件。
- 示例仅监听本机，提供文字推理。测试机另有外部视觉进程。源码包不含视觉程序、安装器和自动更新服务。

### 验证一次对话

在另一个 PowerShell 窗口发送一个本地请求。端口与上面的启动示例一致。

```powershell
$body = @{
    model = "qwen3.8-flash-next-iq3_s"
    messages = @(@{ role = "user"; content = "Reply with exactly PEDAL_OK." })
    temperature = 0
    max_tokens = 32
    reasoning_effort = "none"
    chat_template_kwargs = @{ enable_thinking = $false }
} | ConvertTo-Json -Depth 6
$r = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:18080/v1/chat/completions -ContentType "application/json" -Body $body
$r.choices[0].message.content
```

## 采样和停止条件

- 请求显式指定 `temperature=0` 时，服务仅使用请求里指定的历史惩罚参数。未指定温度或使用正温度时，仍按模型和用户设置合并默认值。
- MTP 一次可以验证多行。每次在首个停止 token 或剩余输出额度处截断，再提交会话缓存并更新接受计数。合并的提示行按原逻辑处理。上游兼容开关 `STRATA_SERVE_STOP_BOUND=0` 会关闭该保护，日常使用请保留默认值。

## 比较两次运行的输出

仅在本机用公开的合成测试题进行诊断。在新的 PowerShell 窗口设置 `$env:IQ3_TEST_IDS = "1"`，分别启动两次服务，按完全一致的顺序、参数和种子串行发送请求。将每次服务的标准错误分别保存到 `build-pedal/a.txt` 和 `build-pedal/b.txt`。PowerShell 7.4 及以上可用 `2> build-pedal/a.txt`。停服后关闭该窗口。

```powershell
python tools/compare_pedal.py build-pedal/a.txt build-pedal/b.txt
```

工具校验每个请求的生成数量、token ID 和引擎结束原因。退出码 0 表示记录相同，1 表示有差异，2 表示记录不完整或不可读。请求内容、实际采样设置、API 返回值和任务答案需另行核对。诊断日志可还原输出，请勿上传。正常服务默认关闭此功能。

## 来源与分发

本项目从 [Speedy v0.4.0](https://github.com/DevDock-AI/Speedy/tree/8f0d2e38da87896a0c0d69abda34005339b80f20) 的 MIT 版本起步，移植了来源清单中列出的五项 Strata 变更，并加入本项目的优化。参见[来源清单](docs/PEDAL_SOURCES.md)、[许可](LICENSE)和[署名](NOTICE)。模型和独立依赖各自适用原有许可。

在包含已提交改动的 Git 工作区执行 `python tools/export_pedal.py`，生成 `build-release/Pedal-v0.1.0-source.zip`。脚本只从当前提交挑选编译、服务和验证需要的文件，跳过工作区里的私有文件。分发前请复查压缩包内容和第三方声明。
