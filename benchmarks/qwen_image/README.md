# Qwen-Image 单机推理基准

这套脚本以 stable-diffusion.cpp `0d71f963af9c94941f4a67e8ea145935651dd756` 为后端。用于对原版 Qwen-Image 做量化位宽、Euler 步数与 Vulkan 显存预算的配对实验。

## 准备与构建

1. 安装 Python 3.10 或更高版本，运行 `python -m pip install Pillow` 安装图像校验依赖。确保 `nvidia-smi` 在 PATH 中。
2. 下载 [Windows Vulkan Release](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1117-0d71f96) 和 [资产清单](assets.json) 中指定的四个模型组件。模型文件平铺到同一目录。各文件以清单中的 SHA-256 为准，可通过 `Get-FileHash -Algorithm SHA256 -LiteralPath <文件>` 检查。
3. 使用发行包时，将 DLL 与 `sd-cli.exe` 放在同一目录。源码构建需 CMake、Visual Studio C++ 与 Vulkan SDK，先执行 `git submodule update --init --recursive`，再运行 `./benchmarks/qwen_image/build.ps1`。使用 `sd-cli.exe --list-devices` 检查 `Vulkan0` 和监控的 NVIDIA GPU 对应。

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
