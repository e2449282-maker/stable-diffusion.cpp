# Qwen-Image 单机推理基准

这套脚本以 stable-diffusion.cpp `0d71f963af9c94941f4a67e8ea145935651dd756` 为后端。用于对原版 Qwen-Image 做量化位宽、Euler 步数与 Vulkan 显存预算的配对实验。

## 准备与构建

1. 安装 Python 3.10 或更高版本，运行 `python -m pip install Pillow` 安装图像校验依赖。确保 `nvidia-smi` 在 PATH 中。
2. 下载 [Windows Vulkan Release](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1117-0d71f96) 和 [资产清单](assets.json) 中指定的四个模型组件。模型文件平铺到同一目录。各文件以清单中的 SHA-256 为准，可通过 `Get-FileHash -Algorithm SHA256 -LiteralPath <文件>` 检查。
3. 使用发行包时，将 DLL 与 `sd-cli.exe` 放在同一目录。源码构建请使用 x64 Developer PowerShell，准备 MSVC、CMake、Ninja 与 Vulkan SDK（含 glslc 和 SPIRV-Headers），在核心仓库根目录执行 `git submodule update --init ggml`，再运行 `./benchmarks/qwen_image/build.ps1 -Jobs 3 -CheckDevice`。脚本仅构建 PNG 实验需要的 Release 目标 sd-cli，输出在 build-qwen-vulkan/bin。使用 `sd-cli.exe --list-devices` 检查 `Vulkan0` 和监控的 NVIDIA GPU 对应。

正式测量前可一次校验全部权重及原始发行 ZIP，输出机器可读的校验记录。文件以 8 MiB 块读取，不必一次装入主存；任一文件缺失、长度或指纹异常时，命令返回非零退出码。

```powershell
python ./benchmarks/qwen_image/verify_assets.py --models ../models `
  --release ../runtime.zip --output ../asset-verification.json
```

校验可能改变系统文件缓存。请在计时批次前独立运行，记录预热和缓存状态；不同方案的运行均应遵循同一测量协议。

## 运行实验

从能够访问模型的工作目录执行。Windows 上可优先用同一工作目录下的相对模型路径。

```powershell
python ./benchmarks/qwen_image/benchmark.py `
  --cli ../runtime/sd-cli.exe --models ../models --output ../smoke `
  --case still-life --config combined
python ./benchmarks/qwen_image/benchmark.py `
  --cli ../runtime/sd-cli.exe --models ../models --output ../experiment --repeats 1
python -m unittest discover -s benchmarks/qwen_image -v
```

输出目录必须是新目录。为避免两组实验争用同一块 GPU，应串行运行。`--case` 和 `--config` 都可以重复传入。每次运行生成 `run.json`、`engine.log` 和 `gpu.csv`。每次启动独立的 CLI 进程，系统文件缓存仍可能跨运行保留。

有效测量要求进程成功退出、PNG 结束块完整、校验及解码通过、尺寸符合负载，并且推理期间至少有一个整卡采样点。图像检查在计时结束后执行。监控缺失时保留成图和指纹，标记测量失败并排除出汇总。检查 `run.json` 内的 `error`、`exit_code` 和 `gpu_samples_during_run` 可定位失败环节。超时不触发容量回退。

| 配置 | 扩散 GGUF | Euler 采样 | Vulkan 预算 |
|---|---|---:|---:|
| baseline | Q3_K_S | 20 | 5 GiB |
| steps | Q3_K_S | 8 | 5 GiB |
| quant | Q2_K | 20 | 5 GiB |
| combined | Q2_K | 8 | 5 GiB |
| memory | Q2_K | 8 | 3.5 GiB |

提示词、种子和人工核对项见 [workloads.json](workloads.json)。按相同 case 和种子配对比较。先分别计算各 case 的加速比，再汇总。所有显存值都是 `nvidia-smi` 的整卡占用，包含桌面与驱动。200 ms 采样可能错过瞬时峰值，`--max-vram` 约束后端管理预算。日志中的计算缓冲区大小与整卡占用是不同口径。

## 低内存运行

本机在 16 GB RAM 与 8 GB 显存的环境下出现过在映射权重时触发宿主 RAM 保护的情况。基准的保守配置显式使用 `--params-backend disk` 和 `--disable-prefetch`。它增加逐段同步加载开销。查看 `engine.log` 中第一条错误及 `run.json` 的退出码，保留失败数据以区分容量失败与有效的性能结果。

面向交互任务的部署入口支持自定义提示词。`latency` 先使用组合配置，只有引擎报告 RAM/VRAM 容量错误时才以低预算配置补跑一次；`memory` 直接使用低预算配置。每次尝试均保留日志、指标与图片，部署记录汇总尝试耗时。可能仍受主机内存约束。正式性能对比继续使用 `benchmark.py` 的固定配置。

```powershell
python ./benchmarks/qwen_image/deploy.py --cli ../runtime/sd-cli.exe `
  --models ../models --output ../deployment --seed 4217 `
  --prompt "A red mug beside a blue bottle on a wooden desk" --policy latency
```

## 按组件选择权重放置

`deploy.py` 的 `--placement` 与 `--policy` 独立。前者选择权重来源，后者选择初次尝试的步数与预算。三种方式均使用 Vulkan 计算。固定消融和早期部署的默认行为保持不变。

| 参数 | 扩散权重 | 文本编码器与 VAE | 适用条件 |
|---|---|---|---|
| `disk`（默认） | 磁盘 | 磁盘 | 主机内存紧张，允许重复读入 |
| `cpu` | 优先 RAM | 优先 RAM | 主机有充足余量，可复用权重 |
| `mixed` | 优先 RAM | 磁盘 | 希望减少重复加载扩散权重，其他组件按需读取 |

容量错误只允许一次低预算全磁盘重试，若初次已用该组合则直接结束。超时、无效输入和损坏成图均不触发重试。检查 deployment.json、每次的 run.json 和原始日志。不同引擎的容量提示可能有差异。

### 重跑本机 Windows 配对实验

从两个仓库的父目录执行。下载 [Vulkan 4aaf34b](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1260-4aaf34b) 并解压到 .work/sd-1260。权重仍用 assets.json 中的 Q2_K、Qwen2.5-VL 和 VAE。以下各命令使用独立新目录。运行前确认 Vulkan0 与 nvidia-smi 的 GPU 0 对应。

```powershell
python -m pip install Pillow psutil
$root = "qwen-image-core/benchmarks/qwen_image"
$common = @("--cli", ".work/sd-1260/sd-cli.exe", "--models", ".work/models")
python "$root/deploy.py" @common --placement mixed --policy latency --seed 4217 --prompt "A red cup on a desk" --output replay-demo
python "$root/placement.py" @common --compare cpu --reference disk --output replay-cpu
python "$root/placement.py" @common --compare mixed --reference disk --output replay-mixed
python "$root/placement.py" @common --compare mixed --reference cpu --output replay-direct
```

脚本对静物输入依次运行 A、B、B、A，每个进程单独计时，不使用部署回退。A 为 compare，B 为 reference。每约 200 ms 采集 sd-cli 的工作集、私有提交量和系统可用物理内存，另用 nvidia-smi 采集整卡显存。采样峰值仅代表观测值。系统缓存和其他程序仍可能影响排序。详细结果见[对照实验](https://github.com/e2449282-maker/qwen-image-materials/blob/main/PLACEMENT.md)。

## 预览与反向重复计时

在两个仓库的共同父目录运行。把 0d71f96 的 Windows Vulkan 发行包解压到 `.work/sd-vulkan`，把四份权重放入 `.work/models`。要求 Vulkan0 和 nvidia-smi 的 GPU 0 指向相同显卡。为防止覆盖数据，以下输出目录须尚未存在。

```powershell
$q = "qwen-image-core/benchmarks/qwen_image"
$opts = @("--cli", ".work/sd-vulkan/sd-cli.exe", "--models", ".work/models")
$prompt = (Get-Content "$q/workloads.json" -Raw | ConvertFrom-Json).cases[1].prompt
python "$q/deploy.py" @opts --policy preview --placement disk --prompt $prompt --seed 1372 --output preview
python "$q/latency.py" @opts --output latency-run
```

`preview` 使用 Q2_K、Euler 6 步、5 GiB，适合先检查构图与大字。默认 `latency` 保留 8 步。两者的容量回退均为全磁盘、8 步、3.5 GiB，所以回退后的图像和首次配置应分别记录。计时脚本不自动回退。

`latency.py` 先用静物 8 步预热一次，再单独启动 18 次 CLI。三场景首轮分别从 20、8、6 步开始，次轮反转每个场景的顺序。用同场景同轮次的两个时延计算一个比值，汇总六个比值的中位数。配对数据见[资料仓库](https://github.com/e2449282-maker/qwen-image-materials/tree/main/raw/latency-0d71f96)。原始五组清单的字节保持不变，以便校验早期归档。

### 用 4aaf34b 检查放置与预取

```powershell
python -m pip install psutil
python "$q/repeat.py" --cli .work/sd-1260/sd-cli.exe --models .work/models --output repeat-run
```

默认对照为全磁盘、关闭预取。候选为混合放置、允许预取。每个场景两对，先后次序互换。若只想研究预取，在新输出目录使用 `--reference mixed`，使两边都选混合放置。比较结果包括逐次命令、进程工作集、整卡监控和 RGB 指纹。开启预取并不保证加速，故部署默认关闭。
### 对容量错误保留单独补跑

只有初始批次已完整结束、失败项明确为容量错误时才执行。保持原来的命令路径、模型文件和运行目录。使用已有 `batch.json` 还原任务计划，核对 CLI、输入清单指纹和参数，检查错误类型，再把需要补跑的任务写入空目录。该工具不会降低原计划的显存预算，也不会修改首次失败的日志。

```powershell
python "$q/retry_latency.py" @opts --batch latency-run --output latency-retry
```

部署策略与补测分别处理。前者允许改变预算以获得可用结果，后者只接受原参数。核验脚本会同时报告排除补跑场景轮次后的加速比。
