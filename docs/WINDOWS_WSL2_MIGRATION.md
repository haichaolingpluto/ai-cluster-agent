# Windows 主机 + WSL2 迁移指南

适用对象：当前 `/home/a/projects/ai-cluster-agent`、NS-3 3.37 和改造后的 Accel-Sim 项目。本文是迁移操作指南；尚未在用户 Windows 主机上执行，命令执行结果必须以迁移后的实际输出为准。

## 结论

不要使用 `docker-desktop` 发行版承载项目。它是 Docker 的内部发行版。安装独立的 Ubuntu-22.04 WSL2，在其中沿用 Linux 构建链。NS-3 官方文档支持 WSL2，但不把 MSVC 作为完整兼容路径；Accel-Sim 和本项目的 Bash/Makefile/POSIX socket/`.so` 依赖也更适合 WSL2。

WSL2 GPU 要求 Windows 主机安装 NVIDIA Windows 驱动；WSL 内只安装 Linux CUDA Toolkit，不安装 Linux NVIDIA 驱动。若 WSL 中没有至少两个可见 CUDA 设备，不能完成当前2-rank GPU训练捕获。V100/A100等数据中心GPU还应优先使用原生Linux GPU服务器，WSL的具体支持范围需按NVIDIA当前指南和实际设备核对。

## 1. Windows PowerShell：安装 Ubuntu WSL2

以管理员身份打开 PowerShell：

```powershell
wsl --update
wsl --set-default-version 2
wsl --list --online
wsl --install -d Ubuntu-22.04
```

如果提示重启，重启后从开始菜单启动 **Ubuntu 22.04**，创建一个普通 Linux 用户。确认发行版不是 Docker：

```powershell
wsl -l -v
```

期望看到类似：

```text
  NAME              STATE           VERSION
* Ubuntu-22.04      Running         2
  docker-desktop    Stopped         2
```

如果 WSL2 安装失败，先在 BIOS 开启 CPU 虚拟化，并在管理员 PowerShell 执行：

```powershell
dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart
dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart
```

## 2. Windows 主机：安装并验证 NVIDIA 驱动

在 Windows 主机安装与你的 GPU 匹配的 NVIDIA Windows 驱动。不要在 WSL Ubuntu 中安装 `nvidia-driver`、`cuda-drivers` 或 Linux 显卡驱动。

PowerShell 先验证：

```powershell
nvidia-smi
```

必须能看到 GPU。只有 Windows 主机本身有可用 NVIDIA GPU 时，WSL 才可能访问它；把项目从没有 GPU 的 Linux 虚拟机复制到 Windows，并不会自动增加 GPU 访问能力。

## 3. WSL Ubuntu：验证 GPU 映射

进入 Ubuntu：

```powershell
wsl -d Ubuntu-22.04
```

在 Ubuntu 内执行：

```bash
uname -r
ls -l /dev/dxg
/usr/lib/wsl/lib/nvidia-smi
```

如果 `nvidia-smi` 不在 PATH，可以直接使用 `/usr/lib/wsl/lib/nvidia-smi`。然后检查 PyTorch：

```bash
python3 - <<'PY'
import torch
print({
    'torch': torch.__version__,
    'cuda_build': torch.version.cuda,
    'cuda_available': torch.cuda.is_available(),
    'cuda_device_count': torch.cuda.device_count(),
})
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(i, torch.cuda.get_device_name(i))
PY
```

当前第14步要求至少两个可见设备。`cuda_available=True`但 `cuda_device_count=1` 只能验证单GPU CUDA，不能宣称2-rank GPU捕获完成。

## 4. WSL Ubuntu：安装构建环境

项目应放在 WSL 的 Linux 文件系统，例如 `~/projects`，不要把源码直接放在 `/mnt/c` 下运行；Windows 挂载目录会带来文件权限、大小写、符号链接和大量小文件性能问题。

```bash
sudo apt update
sudo apt install -y build-essential g++ make cmake ninja-build git \
  python3 python3-venv python3-pip pkg-config libjsoncpp-dev \
  zlib1g-dev

mkdir -p ~/projects ~/third_party
```

创建项目 Python 环境：

```bash
cd ~/projects/ai-cluster-agent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools
python -m pip install -e .
```

如果需要复现第14步的 CPU/GPU捕获，按目标 CUDA 和驱动选择 PyTorch。当前旧环境记录为 `torch 2.7.0+cu126`；不要只因为安装了 CUDA Toolkit 就把 CUDA 捕获视为成功。

## 5. 从旧 Linux 虚拟机迁移源码

当前项目还包含未提交的用户修改，因此不能只从上游 GitHub 重新 clone。至少需要迁移：

- `/home/a/projects/ai-cluster-agent`；
- `/home/a/accel-sim-framework/gpu-simulator` 中的改造源码和配置；
- `/home/a/ns3/repos/ns-3-allinone/ns-3.37` 的源码/构建配置；
- 需要复现实验的 `hw_run` trace。

在旧 Linux 虚拟机中打包源码，构建产物、运行结果和原始数据可以单独迁移：

```bash
cd /home/a/projects
tar --exclude='ai-cluster-agent/data' \
    --exclude='ai-cluster-agent/runs' \
    --exclude='ai-cluster-agent/baselines' \
    --exclude='ai-cluster-agent/.venv' \
    -czf /tmp/ai-cluster-agent-src.tgz ai-cluster-agent

cd /home/a/accel-sim-framework
tar --exclude='gpu-simulator/bin' \
    --exclude='gpu-simulator/gpgpu-sim/lib' \
    -czf /tmp/accel-sim-modified-src.tgz gpu-simulator

tar -czf /tmp/ns3-3.37-src.tgz \
    -C /home/a/ns3/repos/ns-3-allinone ns-3.37
```

通过虚拟机共享目录、SCP或其他已授权方式把三个压缩包放到 Windows，例如：
`C:\Users\12171\Desktop\`。然后在 WSL 中导入：

```bash
mkdir -p ~/projects ~/third_party/accel-sim-framework ~/third_party/ns3
cp /mnt/c/Users/12171/Desktop/ai-cluster-agent-src.tgz ~/projects/
cp /mnt/c/Users/12171/Desktop/accel-sim-modified-src.tgz ~/third_party/
cp /mnt/c/Users/12171/Desktop/ns3-3.37-src.tgz ~/third_party/

tar -xzf ~/projects/ai-cluster-agent-src.tgz -C ~/projects
tar -xzf ~/third_party/accel-sim-modified-src.tgz -C ~/third_party/accel-sim-framework
tar -xzf ~/third_party/ns3-3.37-src.tgz -C ~/third_party/ns3
```

不要直接复制旧虚拟机生成的二进制；WSL 中应重新构建。`hw_run` trace 若较大，先只迁移本次实验需要的 commandlist 和其引用的 `*.traceg` 文件，保持原路径和SHA记录。

## 6. 重写本地路径配置

当前 `configs/local.json` 和部分构建脚本包含 `/home/a/...`。迁移后先定义路径：

```bash
export PROJECT_ROOT="$HOME/projects/ai-cluster-agent"
export NS3_ROOT="$HOME/third_party/ns3/ns-3.37"
export ACCEL_PROJECT_ROOT="$HOME/third_party/accel-sim-framework/gpu-simulator"
export CUDA_INSTALL_PATH="/usr/local/cuda-12.6"
cd "$PROJECT_ROOT"
```

先用环境变量构建：

```bash
NS3_ROOT="$NS3_ROOT" ./scripts/build-ns3-reference.sh
NS3_ROOT="$NS3_ROOT" ./scripts/build-runtime.sh
ACCEL_PROJECT_ROOT="$ACCEL_PROJECT_ROOT" CUDA_INSTALL_PATH="$CUDA_INSTALL_PATH" \
  ./scripts/build-accelsim.sh
```

随后复制 `configs/local.json` 为本地配置副本，把以下字段改为 WSL 路径：

- `paths.ns3_root`；
- `paths.ns3_baseline`；
- `paths.accelsim_root`；
- `paths.gpu_binary`；
- `paths.gpu_library_dir`；
- 每个 GPU profile 的 `gpu_config` 和 `trace_config`；
- `workload.legacy_csv`（仅旧回归使用）。

也可以使用项目提供的路径迁移工具生成新配置副本。它不会覆盖源文件：

```bash
python3 scripts/relocate-config.py \
  --source configs/local.json \
  --output configs/local-wsl.json \
  --project-root "$PROJECT_ROOT" \
  --ns3-root "$NS3_ROOT" \
  --accel-root "$ACCEL_PROJECT_ROOT" \
  --cuda-root "$CUDA_INSTALL_PATH"
```

使用新配置时，把场景或运行命令指向 `configs/local-wsl.json`；如果某个场景内仍有绝对路径，也要按同样规则检查。工具只替换已知旧根路径，不会修改资源数量、GPU profile、调度器或研究数据。

改造后的 Accel-Sim `libcudart.so` 必须继续优先于系统 CUDA 库。构建后用 `ldd` 检查加载路径，不要因为 WSL 能运行 PyTorch 就认为 Accel-Sim 已加载正确库。

## 7. 迁移后的验证顺序

```bash
cd ~/projects/ai-cluster-agent
source .venv/bin/activate

./scripts/project doctor
./scripts/project validate
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_*.py' -v

python3 scripts/capture-training.py probe \
  --output runs/wsl-training-probe.json
python3 scripts/audit-training-assets.py \
  --root "$ACCEL_PROJECT_ROOT/.." \
  --root data --root workloads \
  --output runs/wsl-training-assets.json
python3 -m unittest tests.test_relocate_config -v
```

只有以下条件同时满足，才继续真实2-rank CUDA训练捕获：

```text
Windows nvidia-smi 正常
WSL /usr/lib/wsl/lib/nvidia-smi 正常
torch.cuda.is_available() == True
torch.cuda.device_count() >= 2
目标GPU架构与待绑定模板一致
```

成功捕获后仍需运行独立 `verify`，并检查rank数、模型形状、SASS架构、通信操作、通信字节、依赖顺序和来源散列。捕获成功不等于已完成 NS-3/Accel-Sim 集合通信仿真。

## 常见冲突

| 问题 | 处理 |
|---|---|
| 只有 `docker-desktop` | 安装 Ubuntu-22.04，不要在 Docker 内部发行版开发 |
| WSL无GPU | 先检查Windows `nvidia-smi`、Windows驱动和 `/dev/dxg`；不要在WSL安装Linux驱动 |
| 只有1张GPU | 只能做单GPU检查，不能完成当前2-rank捕获 |
| 项目在 `/mnt/c` | 移到 `~/projects` 的 WSL ext4 文件系统 |
| `/home/a`路径失效 | 改 `configs/local.json`，并设置 `NS3_ROOT`/`ACCEL_PROJECT_ROOT` |
| 旧Accel-Sim二进制无法运行 | 删除旧构建产物后在WSL重新构建，不要复用旧Linux虚拟机二进制 |
| WSL能跑PyTorch但模板不可用 | 检查GPU架构、SASS来源、rank通信证据；CUDA可用不等于模板契约满足 |

参考：

- [Microsoft：Enable NVIDIA CUDA on WSL 2](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl)
- [NVIDIA：CUDA on WSL User Guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
- [ns-3 Installation Guide：Windows/WSL](https://www.nsnam.org/docs/installation/ns-3-installation.pdf)
