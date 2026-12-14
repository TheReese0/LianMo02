# Windows + NVIDIA 安装与排错

[回到首页](../README.md) · [开始第一轮训练](WORKSHOP.md)

## 最短检查路径

在解压后的根目录打开 PowerShell。系统若找不到 `py`，可以用已在 PATH 中的 `python` 或直接双击 `LianMo.bat`。

```powershell
nvidia-smi
py -3.11 -c "import platform,sys; print(platform.machine(), sys.version, sys.maxsize > 2**32)"
.\LianMo.bat train --dry-run
```

目标是看到 NVIDIA 显卡、Python 3.11 或 3.12、64 位检查为 True、训练数据检查通过。首轮请留出空间给 PyTorch 环境、Hugging Face 缓存及训练结果。建议先预留约 15–20 GB 可用磁盘，实际需求随缓存和模型变化。显存取决于架构、精度、批大小和最长样本，能通过环境自检也可能在长样本上超出显存。

### 菜单 1 怎样选 CUDA

`environment.py` 解析 `nvidia-smi` 中的 CUDA Version，按项目固定的 PyTorch 2.7.1 通道选择。它代表驱动报告的兼容上限。运行时以 `torch.version.cuda`、实际显卡运算和后续训练结果为准。这个项目使用已构建的 PyTorch 包，不需要自己编译。

| 驱动报告 | 本项目自动选择 |
| --- | --- |
| 12.8 或更高 | cu128 |
| 12.6 至 12.7 | cu126 |
| 11.8 至 12.5 | cu118 |
| 低于 11.8 或未识别 | 暂停自动安装，提示检查驱动 |

这是项目的选择策略，无法覆盖所有显卡与架构组合。换通道前请查 [PyTorch 官方安装版本表](https://pytorch.org/get-started/previous-versions/) 和 [NVIDIA 驱动](https://www.nvidia.com/Download/index.aspx)。先确认驱动和显卡支持目标通道。

```powershell
.\LianMo.bat setup --backend cu128
.\LianMo.bat check --device cuda
.\LianMo.bat smoke --device cuda
```

菜单 1 会调用 `pip check` 和 `check_environment.py`。菜单 2 可重复运行，检查包版本、可用显存、设备矩阵运算、随机初始化小网络的损失、梯度、LoRA 禁用还原以及写盘后重载的一致性。自检的随机权重放在临时目录中。最近一次成功的环境报告保存在 `runs/environment.json`，失败不会覆盖它。

如果想先看看环境缺了什么，未安装依赖也能运行 `.\LianMo.bat check --device cuda`。缺依赖时会返回失败和缺失清单，这是预期行为。

### 提前准备模型

网络受限的训练电脑可以先在能访问 Hugging Face 且已安装本项目依赖的电脑上执行下面的命令。示例下载完整 0.5B 模型仓库到 `models\qwen05`。也可以从[模型文件页](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/main)准备完整配置、分词器、聊天模板与全部 safetensors 权重和分片索引。

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_dir='models/qwen05')"
```

复制整个模型目录到目标电脑，在目标电脑项目根目录的 **同一 PowerShell 窗口** 中运行下面的命令。先完成一次依赖安装，设置本地模型仅解决底座读取问题。

```powershell
$env:LIANMO_MODEL_05 = (Resolve-Path .\models\qwen05).Path
$env:HF_HUB_OFFLINE = "1"
.\LianMo.bat smoke --device cuda
.\LianMo.bat serve
```

1.5B 用 `LIANMO_MODEL_15`，填入对应的 [1.5B 模型](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)目录，命令加 `--model 1.5B`。本地路径直接包含 `config.json` 和权重。`adapter/` 里只有 LoRA 增量，无法代替底座。

- PowerShell 环境变量只影响当前窗口及其子进程。下次应重新设置后从同一窗口启动。单独从资源管理器双击不会继承。
- 本地底座在训练与重载时会校验权重、配置及分词器相关文件的 SHA-256 摘要。修改目录中的相关文件会改变摘要。
- Hub 训练尽量记录下载的版本号，重载时使用同一版本。若从 Hub 训练，请保留对应缓存，避免重载该版本时另设本地路径。可在首次下载前用 `$env:HF_HOME = "D:\hf-cache"` 指定缓存盘。
- 想切回自动下载时，在当前窗口执行 `Remove-Item Env:HF_HUB_OFFLINE, Env:LIANMO_MODEL_05, Env:LIANMO_MODEL_15 -ErrorAction SilentlyContinue`，再重启工作台。

## 如何看最小训练报告

出现 `PASS` 后，用下面的命令在默认输出位置打开最近一份成功报告。失败时请以本次终端输出为准，避免误读旧文件。

```powershell
$report = Get-ChildItem .\runs\*\smoke.json | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content -Raw -Encoding UTF8 $report.FullName | ConvertFrom-Json | Format-List
```

核对版本号、`hardware.device=cuda`、显卡名称、`steps=2`、`max_grad_norm>0`、`adapter_max_delta>0`、`reloaded=true`。默认最小训练用 2 条示范和 1 条验证样本，另用固定的新问题生成两次。输出完全相同也可能通过。文本质量请用完整项目另做盲测。

## 常见问题

| 现象 | 先做什么 |
| --- | --- |
| 找不到 Python 或打开应用商店 | 安装 64 位 Python 3.11，重开终端。用 `py -3.11 --version` 检查启动器 |
| 找不到 `nvidia-smi` | 确认 Windows 设备管理器有 NVIDIA 显卡，安装或更新对应驱动，重启后复查 |
| pip 下载失败 | 查看最先报错的包和域名，确认可访问 PyPI 和 download.pytorch.org。检查磁盘、网络和代理后重新运行菜单 1 |
| CUDA unavailable 或安装了 CPU 版 | 执行下方诊断，检查解释器和运行时，再用菜单 1 依驱动重装 |
| `no kernel image` 或架构不支持 | 该 PyTorch 构建可能不支持显卡架构。查官方兼容性，更新驱动或使用受支持的构建。版本变更后重做菜单 2 和 3 |
| CUDA out of memory | 退出其他模型进程，关闭已加载模型的旧工作台，选 0.5B、批大小 1、缩短上下文。先做菜单 3 |
| 下载 Qwen 失败 | 确认 Hugging Face 可访问或用上面的本地目录。检查拿到的是权重本体，保留所有分片 |
| 单条样本超过 768 个词元 | 缩短资料、系统提示、历史或回复。训练器拒绝超长样本，避免悄悄删去监督部分 |
| 页面显示离线版 | 通过菜单 4 启动。浏览器访问终端打印的 `http://127.0.0.1` 地址，训练中保持终端运行 |
| 端口占用、看不到旧的网页数据 | 服务会另选空闲端口，浏览器数据按端口区分。重用原端口或导入项目备份 |
| 换机后虚拟环境打不开 | 在新的干净解压目录运行菜单 1，原有数据和版本单独备份迁移 |

```powershell
.\.venv\Scripts\python.exe -c "import sys,torch; print(sys.executable,torch.__version__,torch.version.cuda,torch.cuda.is_available())"
.\.venv\Scripts\python.exe -m pip check
.\LianMo.bat serve --port 18463 --no-browser
```

本机服务只监听回环地址。`Ctrl+C` 可关闭服务。训练中途停止时，本次未完成的权重不会成为正式版本，也没有断点续训。

## 其他设备

- Windows 特意检查 CPU 时可运行 `.\LianMo.bat setup --backend cpu`，后续显式使用 `.\LianMo.bat check --device cpu` 和 `.\LianMo.bat smoke --device cpu`。菜单 2、3、5、6 在 Windows 仍默认要求 CUDA。
- Linux + NVIDIA 和 Apple Silicon Mac 可执行 `bash start.sh setup`、`bash start.sh check`、`bash start.sh serve`。Linux 显式使用 `bash start.sh smoke --device cuda`，Mac 可用 `--device mps`。CPU 路径要用 `setup --backend cpu` 和 `--device cpu`，速度可能很慢。
