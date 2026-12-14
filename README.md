# 练模 · LianMo 2.1

在自己的电脑上训练一个冷静、会追问、能指出推理盲点的中文导师。先做对话标注，再用 Qwen2.5 跑一轮 LoRA 监督微调，最后把原模型和微调版的回答打乱，盲选更好的一条。

**Windows + NVIDIA 优先**　·　中文本地工作台　·　浏览器教学版　·　Python 命令行　·　不需要模型 API 密钥

[Windows 排错和离线底座](docs/WINDOWS.md) · [第一份训练工单](docs/WORKSHOP.md) · [发布到 GitHub](#发布到-github) · [工程测试](#工程测试)

## 在 Windows 上跑起来

1. 准备 **64 位 Python 3.11 或 3.12**，优先 3.11。可以用 [Python 官方安装包](https://www.python.org/downloads/windows/)。在 PowerShell 运行 `nvidia-smi`，确认能看到显卡名、驱动和 CUDA Version。
2. 下载源码并完整解压到可写的本地文件夹，例如 `D:\LianMo`。打开能看到 `README.md` 的那一层，双击 **`LianMo.bat`**。如果系统隐藏扩展名，请找到类型为 Windows 批处理文件的 LianMo。
3. 按 **1 → 3 → 4** 逐项运行，每步结束后按回车返回菜单。首次安装和下载模型需要联网。也可以[预先准备本地模型](docs/WINDOWS.md#提前准备模型)。压缩包中没有 PyTorch 或模型权重。

| 菜单 | 做什么 | 看到什么再继续 |
| --- | --- | --- |
| **1** | 创建 `.venv`，选装 CUDA 版 PyTorch，安装依赖并自动执行第 2 项 | 实际计算设备为 `cuda`，出现显卡名、显存和随机小网络 `PASS`，并写入 `runs/environment.json` |
| 2 | 单独检查环境，使用随机初始化的小网络测试 LoRA 梯度、保存和重载 | 无需下载底座。以后更新驱动时可以单独跑 |
| **3** | 加载真实 Qwen2.5-0.5B-Instruct，用两条训练样本更新两步，保存后重新加载并生成 | 看到终端 `PASS` 及 `runs/版本号/smoke.json`。检查 `hardware.device` 是 `cuda` |
| **4** | 启动本地工作台，打开浏览器，保留终端窗口 | 在「训练台」选「Qwen · LoRA」和「NVIDIA CUDA」，点「开始 Qwen 微调」 |
| 5 | 不打开网页，直接训练内置的明川项目 | 22 条示范、2 轮、批大小 1，共 44 次参数更新 |
| 6 / 7 | 对照最新版本聊天，或列出版本 | 6 输入 `/exit` 退出，7 显示结果目录 |

> **在哪里发生了 SFT？** 菜单 3、5 和工作台的「开始 Qwen 微调」都会通过 PyTorch 反向传播更新 LoRA 权重。菜单 4 只负责启动工作台。最小训练用来验证流程，回答可能完全相同。人格和事实准确性要用新题评估。

仅想先体验标注和盲测，可以直接双击 `index.html`。离线网页会在浏览器训练小型字符语言模型。Qwen 训练需要电脑上的 Python 服务，GitHub Pages 只能承载离线教学部分。

## 第一轮怎么学

| 工作步骤 | 在产品里做什么 | 交付物 |
| --- | --- | --- |
| 看问题 | 在「工单练习」里选情绪陪伴、知识问答或多轮对话，归纳失败原因 | 一个明确的改进目标 |
| 写示范 | 进入「数据标注」，打开明川，给该追问和该直接回答的场景各写一条 | 角色卡、训练和验证样本 |
| 跑实验 | 用 0.5B、秩 8、学习率 0.0002、批大小 1、训练 2 轮起步 | 适配器、损失曲线和可重载版本 |
| 测结果 | 在「批量盲测」对 6 道留出题逐一投票，记录两边都差的案例 | 盲测报告和下次要改的样本 |
| 核对资料 | 在「知识库」中把演示排期从周四改到周六，重新提问 | 检索片段、引用与回答是否一起更新 |

「明川」内置 22 条训练、4 条验证、6 道盲测题和 3 篇虚构笔记。这套小样本适合学流程，不能证明实际业务效果。详见[工单与评分标准](docs/WORKSHOP.md)。

## 命令行

在项目根目录打开 PowerShell。已安装环境时启动器会使用项目内的解释器。以下命令可以分别运行，菜单用户不用重复安装。

```powershell
.\LianMo.bat setup
.\LianMo.bat check --device cuda
.\LianMo.bat smoke --device cuda
.\LianMo.bat serve
```

也可以直接使用 Python。先试数据检查，再启动真实训练。使用 `--model 1.5B` 可切换更大的底座，建议先确认 0.5B 能完成整轮训练。

```powershell
py -3.11 lianmo.py train --dry-run
py -3.11 lianmo.py train --data examples/mentor.json --model 0.5B --device cuda --rank 8 --lr 0.0002 --epochs 2 --batch 1
py -3.11 lianmo.py list
py -3.11 lianmo.py chat --device cuda --question "七个人都说好用，能不能直接上线？"
```

`chat` 默认选择最新 Qwen 版本，包括最小训练。可用 `--run 版本号` 指定版本。每轮独立提问。多轮聊天、项目资料编辑和盲测用菜单 4。安装 Python 3.12 时将示例中的 `-3.11` 改成 `-3.12`。

### 知识库和自有数据

先用 `lookup` 看检索片段，不需要模型。给 `chat` 加 `--kb`，两个模型会看到同一份证据。可以用导出的项目 JSON、单个 UTF-8 文本文件，或装有 `.md` 和 `.txt` 的文件夹。命令行每次提问都会重新读取。

```powershell
.\LianMo.bat lookup --kb examples/mentor.json --question "回声小组下一次复盘是什么时候？"
.\LianMo.bat chat --kb examples/mentor.json --question "回声小组下一次复盘是什么时候？"
```

页面在「版本」中导出项目 JSON。把私人文件放在 `private/`。网页改动保存在当前浏览器，菜单 5 始终读取仓库的示例。需要命令行复现网页数据时，使用 `--data private/my-project.json`。

```powershell
.\LianMo.bat train --data private/my-project.json --dry-run
.\LianMo.bat train --data private/my-project.json --device cuda
```

## 怎样确认跑过训练

每次训练都从底座开始，完成后保存到新的 `runs/q日期-时间-随机码/` 目录，可用环境变量 `LIANMO_RUNS` 更换位置。

| 文件 | 可核查的证据 |
| --- | --- |
| `adapter/adapter_model.safetensors`、`adapter/adapter_config.json` | 已学习的 LoRA 权重和适配器配置，推理仍需要匹配的 Qwen 底座 |
| `version.json` | 设备、底座参数量、依赖、种子、配置、数据快照、训练步数、最大梯度范数与权重变化量 |
| `loss.csv` | 第 0 轮基线和每轮训练、验证损失。保存验证损失最低的已训练轮，可能仍弱于基线 |
| `train.jsonl` | 当次实际使用的对话消息，可能包含私人材料 |
| `smoke.json` | 仅最小训练全部通过后生成，含重载状态、设备和两段对照文本 |

**跨电脑迁移**时，代码用 GitHub 同步。个人项目用「版本 → 导出项目」单独转移，已训练权重私下复制整个版本目录到另一台机器的 `runs/`。保留对应底座及同版本依赖。浏览器里的知识库、投票、聊天状态不会随源码自动同步，另行导出需要的报告。不要复制虚拟环境。

## 发布到 GitHub

用 GitHub 在自己的账户创建一个空仓库，例如 `LianMo`。本地打开解压后的项目根目录，先检查有没有私人内容。GitHub 仓库首页应直接显示本文件和 `LianMo.bat`。建议用 Git 保留忽略规则和工作流。

```shell
git init -b main
git add .
git status --short
git diff --cached --stat
```

确认暂存内容只有要公开的源码、文档和示例。将下面的 `YOUR_USERNAME` 换成自己的账号，仓库名与远端一致。已存在历史提交的仓库请按自己的分支流程合并。

```shell
git commit -m "Add LianMo Qwen SFT workbench"
git remote add origin https://github.com/YOUR_USERNAME/LianMo.git
git push -u origin main
```

在 Windows 上可以用 GitHub 的 **Code → Download ZIP**，解压后双击启动器。也可以克隆源码。

```powershell
git clone https://github.com/YOUR_USERNAME/LianMo.git
cd LianMo
.\LianMo.bat
```

只想通过网页上传时，上传解压后 `LianMo` 文件夹里的内容。检查是否漏掉隐藏的 `.gitignore`、`.gitattributes` 和 `.github`。单独上传压缩包会让仓库无法直接浏览代码。

**隐私提醒**　忽略规则覆盖 `.venv/`、`runs/`、`private/`、`models/`、`kb/`、常见权重与导出文件。示例文件、网页、源码和普通 Markdown 仍可被 Git 跟踪。不要用私人数据覆盖 `examples/`，也不要提交带运行输出的示例笔记本。修改示例后重新构建会把内容写进公开网页。只使用已获授权和脱敏的资料。公开前自行决定代码许可，底座遵循各自模型页面的条款。

## 工程测试

无需下载模型即可运行基础测试。Node.js 仅开发测试使用，运行工作台不需要 Node.js。

```powershell
python tools/build_web.py --check
python -m unittest discover -s tests -v
node tests/ui.cjs
```

安装后改用 `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` 可运行两项额外的随机小模型集成测试。编辑 `web/` 后运行 `python tools/build_web.py` 更新 `index.html`。

仓库包含手动触发的 GitHub Actions 工作流。在仓库的 **Actions → Windows CPU checks → Run workflow** 可检查 Windows 启动器、页面逻辑和随机小模型保存重载。该任务需要安装依赖，只测 CPU。真实显卡和预训练模型由目标电脑的菜单 3 验证。

| 源文件 | 用途 |
| --- | --- |
| `LianMo.bat`、`start.sh`、`lianmo.py` | 启动菜单、命令行、项目载入和最小训练 |
| `environment.py`、`check_environment.py` | 独立环境、CUDA 通道和离线自检 |
| `studio.py`、`knowledge.py` | SFT、对照推理、回环 HTTP 服务、检索 |
| `web/`、`index.html` | 网页源码和构建后的单文件应用 |
| `examples/` | 公开教学项目、JSONL、独立可读的 Jupyter 教程 |
| `tests/`、`tools/` | 自动化检查和页面打包 |

相关上游资料见 [PyTorch 安装版本表](https://pytorch.org/get-started/previous-versions/)、[Qwen 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)、[Qwen 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) 和 [PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora)。
