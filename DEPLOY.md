# AnimeJaNai-Inference 从零部署指南

> 自动部署支持 Ubuntu 22.04 与 24.04 x86_64，预编译 Runtime 面向 Ubuntu 24.04。
> 适用 GPU：NVIDIA Turing 及以上（RTX 20/30/40/50 系列，计算能力 ≥ 7.5）  
> [本 fork 的源码和发布包](https://github.com/ahdiua/animejanai-inference)

---

## 目录

1. [整体架构概览](#1-整体架构概览)
2. [前提条件](#2-前提条件)
3. [Step 1：安装 NVIDIA 驱动（如未预装）](#3-step-1安装-nvidia-驱动如未预装)
4. [Step 2：安装 CUDA Toolkit](#4-step-2安装-cuda-toolkit)
5. [Step 3：安装 TensorRT](#5-step-3安装-tensorrt)
6. [Step 4：安装编译工具与 ffmpeg 开发库](#6-step-4安装编译工具与-ffmpeg-开发库)
7. [Step 5：克隆并编译项目](#7-step-5克隆并编译项目)
8. [Step 6：获取模型（ONNX）](#8-step-6获取模型onnx)
9. [Step 7：Engine 与缓存（无需手动构建）](#9-step-7engine-与缓存无需手动构建)
10. [Step 8：运行超分（aji_encode）](#10-step-8运行超分aji_encode)
11. [aji_encode 完整参数参考](#11-aji_encode-完整参数参考)
12. [常见问题排错](#12-常见问题排错)
13. [附录：GPU 架构对照表](#13-附录gpu-架构对照表)

---

## 1. 整体架构概览

```
输入视频 (.mkv/.mp4)
  │
  ▼
ffmpeg/NVDEC 硬件解码
  │
  ▼
libaji (CUDA 色彩空间转换: NV12/P010 → FP16 RGB)
  │
  ▼
native CUDA kernel 推理（不支持的模型回退 TensorRT Engine）
  │
  ▼
libaji (CUDA 色彩空间转换: FP16 RGB → NV12/P010)
  │
  ▼
ffmpeg/NVENC 硬件编码
  │
  ▼
输出 4K 视频 (.mkv/.mp4)
```

全链路在 GPU 显存内完成（零拷贝），不产生未压缩的中间文件。

---

## 2. 前提条件

| 组件 | 最低版本 | 推荐版本 | 说明 |
|------|---------|---------|------|
| NVIDIA Driver | 580+ | 支持当前 GPU 的版本 | 自动安装检查 CUDA 13.x 驱动版本 |
| Python | 3.10 | Ubuntu 自带版本 | 向导使用标准库，模型工具装入项目 `.venv` |
| CUDA Toolkit | 13.x | 13.x (严格要求) | 项目编译 sm_100 / sm_120 .cu 内核 |
| TensorRT | 11.x | 11.x (严格要求) | 超分模型推理引擎 (强类型) |
| CMake | 3.24+ | 3.28+ | 构建系统 |
| GCC/G++ | 11+ | 13+ | C11 / C++17 编译器 |
| ffmpeg (libav*) | 6.x | 7.x+ / 8.x (BtbN) | aji_encode 需要开发库 |
| GPU 显存 | 4 GB | 8 GB+ | 4K 超分推理约需 3-4 GB |

> [!IMPORTANT]
> AutoDL 等平台的 GPU 容器通常已预装 NVIDIA 驱动和 CUDA Toolkit，可跳过 Step 1-2，直接从 Step 3 开始。
> 启动容器时请选择 **CUDA 13.x 版本的镜像**。

---

## 3. Step 1：安装 NVIDIA 驱动（如未预装）

> AutoDL / 云容器一般已内置驱动，可先运行 `nvidia-smi` 验证。如已有输出则跳过本步。

```bash
# 验证驱动
nvidia-smi

# 如未安装，Ubuntu 24.04 可用：
sudo apt update
sudo ubuntu-drivers install
sudo reboot
```

---

## 4. Step 2：安装 CUDA Toolkit 13.x

> [!NOTE]
> AutoDL 镜像通常已有 CUDA。检查方法：`nvcc --version`。如已安装 13.x 可跳过。

### 方式 A　通过 NVIDIA 安装器

在 [CUDA 下载页面](https://developer.nvidia.com/cuda-downloads) 选择系统与 GPU 对应的
CUDA 13.x 版本，按官方说明安装 Toolkit。已有驱动的环境可只安装工具链。

```bash
export PATH="/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nvcc --version
```

### 方式 B：通过 deploy.sh 自动化脚本安装（推荐）

```bash
./deploy.sh --cuda
```

---

## 5. Step 3：安装 TensorRT 11.x

### 方式 A：通过 NVIDIA apt 仓库安装到系统路径（推荐，最简单）

```bash
# 1. 添加 NVIDIA apt 仓库（如还没有）
#    参考：https://docs.nvidia.com/tensorrt/install-guide/index.html
#    以 CUDA 13.x 为例：

# 安装 NVIDIA keyring
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update

# 2. 安装 TensorRT 11（开发库 + 运行时 + trtexec 工具）
sudo apt install -y tensorrt tensorrt-dev

# 3. 验证
trtexec --help | head -1
# 应输出类似：&&&& RUNNING TensorRT.trtexec [TensorRT v110100]
dpkg -l | grep nvinfer
```

> [!TIP]
> 通过 apt 安装的 TensorRT，头文件在 `/usr/include/`，库文件在 `/usr/lib/x86_64-linux-gnu/`。
> 编译时需要传递参数：`-DAJI_TRT_ROOT=/usr`

### 方式 B：手动下载 deb/tar 包解压

```bash
# 从 https://developer.nvidia.com/tensorrt 下载对应 CUDA 13.x 版本的 tar 包
# 解压到任意位置，例如 ~/sdk/tensorrt
mkdir -p ~/sdk/tensorrt
tar -xzf TensorRT-11.x.x.x.Linux.x86_64-gnu.cuda-13.x.tar.gz -C ~/sdk/tensorrt --strip-components=1

# 此时默认的 CMake 路径 ~/sdk/tensorrt/usr 即可用，无需额外参数
# 或者将 trtexec 加入 PATH：
export PATH=~/sdk/tensorrt/usr/bin:$PATH
```

---

## 6. Step 4：安装编译工具与 BtbN FFmpeg Shared 开发库

推荐使用 `./deploy.sh --ffmpeg --ffmpeg-variant n8.1`。手动安装时，可在本仓库根目录使用下列步骤。

```bash
# 1. 安装基础编译工具
sudo apt update
sudo apt install -y build-essential cmake pkg-config git wget tar xz-utils

# 2. 下载并安装 BtbN FFmpeg Shared 构建
source scripts/runtime-versions.sh
wget -O /tmp/ffmpeg.tar.xz "$FFMPEG_TAR_N81_URL"
printf '%s  %s\n' "$FFMPEG_N81_SHA256" /tmp/ffmpeg.tar.xz | sha256sum -c - || exit 1
sudo mkdir -p /opt/ffmpeg
sudo tar -xJf /tmp/ffmpeg.tar.xz -C /opt/ffmpeg --strip-components=1

# 3. 修正 pkg-config 中的 prefix 路径
for pc in /opt/ffmpeg/lib/pkgconfig/*.pc; do
    sudo sed -i 's|^prefix=.*|prefix=/opt/ffmpeg|' "$pc"
done

# 4. 配置系统动态链接器与环境变量
echo "/opt/ffmpeg/lib" | sudo tee /etc/ld.so.conf.d/ffmpeg.conf
sudo ldconfig
sudo ln -sf /opt/ffmpeg/bin/ffmpeg /usr/local/bin/ffmpeg
sudo ln -sf /opt/ffmpeg/bin/ffprobe /usr/local/bin/ffprobe

export PKG_CONFIG_PATH="/opt/ffmpeg/lib/pkgconfig:$PKG_CONFIG_PATH"
export LD_LIBRARY_PATH="/opt/ffmpeg/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="/opt/ffmpeg/bin:$PATH"
```

> [!NOTE]
> `libav*-dev` 是 `aji_encode` 编码工具的编译依赖。配置好 `PKG_CONFIG_PATH=/opt/ffmpeg/lib/pkgconfig` 后，CMake 会自动识别 BtbN 的完整 FFmpeg 共享库。

---

## 7. Step 5：克隆并编译项目

```bash
# 克隆代码
git clone https://github.com/ahdiua/animejanai-inference.git
cd animejanai-inference

# 配置（根据 TensorRT 安装方式选择参数）

# ---- 如果 TensorRT 通过 apt 安装在系统路径 (/usr) ----
CUDACXX=/usr/local/cuda/bin/nvcc cmake -B build -S . -DAJI_TRT_ROOT=/usr

# ---- 如果 TensorRT 手动解压在 ~/sdk/tensorrt/usr（默认值，无需额外参数）----
CUDACXX=/usr/local/cuda/bin/nvcc cmake -B build -S .

# ---- 本机开发时，普通 CUDA 目标可用 native，原生内核保留默认多架构 ----
CUDACXX=/usr/local/cuda/bin/nvcc cmake -B build -S . -DAJI_TRT_ROOT=/usr -DCMAKE_CUDA_ARCHITECTURES=native

# 编译
cmake --build build -j$(nproc)
```

### 验证编译成功

```bash
ls -lh build/libaji.so build/libaji_trt.so build/libaji_cuda.so build/aji_harness build/aji_encode build/aji_profile
```

下面列出 6 个主要构建产物。

| 文件 | 说明 |
|------|------|
| `libaji.so` | C ABI 调度器（mpv 加载用） |
| `libaji_trt.so` | TensorRT + CUDA 推理后端 |
| `libaji_cuda.so` | 不依赖 TensorRT 的 native CUDA 后端；仅在 `libaji_trt.so` 无法加载时由调度器回退使用（运行时包不包含它） |
| `aji_harness` | 底层 Raw 帧推理测试工具 |
| `aji_encode` | 端到端视频超分编码工具 |
| `aji_profile` | Linux 向导使用的 CPU 工具，与编码器共用选流、帧率探测和配置解析 |

---

## 8. Step 6：获取模型（ONNX）

推荐直接使用 `./deploy.sh --models`（需要先 `./deploy.sh --venv`）。它按
[`scripts/runtime-models.tsv`](scripts/runtime-models.tsv) 下载并校验 SHA256，与 Runtime
打包使用同一份清单，文件名与 conf Slot 引用的名称一致：

```
~/models/<conf 中的模型名>.onnx
~/models/rife/rife_v<版本>.onnx
```

| 文件 | Slot | 说明 |
|------|------|------|
| `2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx` | 1003, 3025, 3026 | 2× 超分（极速偏画质，推荐） |
| `2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx` | 1001, 1002 | 2× 超分（画质与速度均衡） |
| `2x_AnimeJaNai_HD_V3.1Sharp1_{Performance_SPANF3_b5f48,Balanced_SPANF3_b8f64}_unshuffle_fp16.onnx` | 2002 / 2001 | 2× 锐化版 |
| `2x_AnimeJaNai_SD_V1beta34_Compact_1x3xHxW_dyn-HW_strong_fp16_op21_dynamo.onnx` | 1001–1003 的 SD 链, 2003 | 2× 标清修复 |
| `realesr-animevideov3-v0.2.5.0-fp16-dynamic.onnx` | 2004 | AnimeVideo-v3 原生 4× |
| `2x_APISR_RRDB_GAN_fp16.onnx` | 2005 | APISR 2× RRDB GAN（`tools/prepare_apisr.py` 生成） |
| `RealESRGAN_x4plus_anime_6B.onnx` | 2006 | Real-ESRGAN x4plus Anime 6B 原生 4×（fp32，动态 H/W） |
| `rife/rife_v4.25.onnx`、`rife/rife_v4.26.onnx` | 2025, 2026, 3025, 3026, 自定义插帧 | fp16 RIFE，发布包和校验值见[模型清单](scripts/runtime-models.tsv) |

原生 4× 表示 1080p → 8K；如需最终 4K，可在 `generate_cmd.sh` 的输出缩放中指定高度 2160。
自定义 ONNX 可在 `--models` 菜单中通过 URL 或本地路径导入，保留原文件名，之后在生成器中
选择“自定义模型”。

手动下载时请使用上表的完整文件名（URL 与 SHA256 见清单），例如：

```bash
mkdir -p ~/models/rife
wget -O ~/models/2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx \
  "https://r2.ahdiua.com/2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx"
wget -O ~/models/RealESRGAN_x4plus_anime_6B.onnx \
  "https://huggingface.co/deepghs/imgutils-models/resolve/main/real_esrgan/RealESRGAN_x4plus_anime_6B.onnx"
```

---

## 9. Step 7：Engine 与缓存（无需手动构建）

- **native kernel（默认开启）**：上游的手写 CUDA kernel 直接解析 ONNX，覆盖 SPAN/SPANF3、
  Compact、ESRGAN(RRDB)、FDAT、HAT、DAT、RIFE 等结构，不需要 Engine。日志中出现
  `Native kernels: <模型> (...)`。本 Fork 打包的全部模型都由 native 运行。
- **回退 TensorRT**：native 识别不了的模型（日志 `Native kernels not used for <模型>: <原因>`），
  由 backend 在首次处理某个分辨率时调用 `trtexec` 构建 Engine 并缓存到模型目录，日志打印
  `[engine-build] Starting trtexec for ...` 与 `[engine-build] Completed: ...`；之后直接复用。
  ONNX 内容变化时（`.onnxinfo` 记录）会自动重建。
- **缓存清理**：每次首次 `aji_configure` 时，libaji 会删除模型目录和 RIFE 目录中所有不带当前
  `.trt-<TensorRT 版本>.gpu-<GPU>` 后缀的 `*.engine`（连同 `.onnxinfo`），**手工命名的 Engine 也会被删**。
  不要把自己的 Engine 放在模型目录里。
- **对比 TensorRT 结果**：在 conf 的 `[global]` 写 `native=off`（生成器的可选项会自动写入任务配置）。

### 从旧版部署迁移

旧版 `deploy.sh` 用 `performance.onnx` 等短名称保存模型，并手工构建
`performance_1080p.engine`（附带 `.label`、`.build.log`、`*.timing.cache`）。运行：

```bash
./deploy.sh --migrate
```

迁移按 SHA-256 识别旧文件。目标不存在时可改名。目标存在时，只有两份文件摘要均正确才列为重复。
删除前会再次检查，文件变化、目标损坏或指向旧名的软链接都会保留。重复文件、未知模型和
手工 Engine 分别确认。`--yes` 采用默认值，允许改名，保留待删除项。

---

## 10. Step 8：运行超分（aji_encode）

### 基本用法

运行 `./generate_cmd.sh`，或直接传入一个或多个输入路径。向导调用 `build/aji_profile`
逐个检查选中的处理链，列出无法处理的输入。遇到旧版缺少该工具，请重新构建 `aji_encode`。
例如 60 fps 视频不会匹配内置 Slot 1003，可选择 Slot 1001 或自定义方案。
纯 RIFE 的有效倍率应大于 1。1× 表示关闭插帧，若同时没有超分或缩放，向导会提示任务没有效果。

每次写入独立的 `run_encode.<随机串>.conf`。复制命令或另存脚本时请一起保留对应配置。
片段模式按选择保留全部音轨、字幕和字体附件，使用流拷贝截取，起点可能受关键帧位置影响。
默认输出为 MKV，源字幕编码需要兼容目标容器。

手写命令时也可以直接使用 conf Slot。

```bash
cd animejanai-inference

# 1080p → 4K 超分（NVENC 硬件编码，10-bit HEVC）
./build/aji_encode \
  --input /path/to/input_video.mkv \
  --output /path/to/output_4k.mkv \
  --conf packaging/ubuntu24/runtime/animejanai.conf --slot 1003 \
  --model-dir ~/models --rife-model-dir ~/models/rife \
  --trtexec "$(command -v trtexec)" \
  --vcodec hevc_nvenc \
  --overwrite
```

### 截取片段测试（推荐先用短片段验证）

```bash
ffmpeg -y -ss 00:01:00 -i input_video.mkv -t 60 -c copy test_clip.mkv

./build/aji_encode \
  --input test_clip.mkv \
  --output test_clip_4k.mkv \
  --conf packaging/ubuntu24/runtime/animejanai.conf --slot 1003 \
  --model-dir ~/models --rife-model-dir ~/models/rife \
  --trtexec "$(command -v trtexec)" \
  --vcodec hevc_nvenc \
  --overwrite

ffprobe -hide_banner test_clip_4k.mkv
# 应显示：Video: hevc, 3840x2160 [SAR 1:1 DAR 16:9]
```

### 使用 AV1 NVENC（Ada / RTX 40 系及更新 GPU）

使用 `generate_cmd.sh` 时会自动按 GPU 架构选择 split-frame 数量：Blackwell
请求 3 路，其他架构保留 2 路请求。若具体 GPU 的 NVENC 数量少于请求值，
驱动会自动收缩到实际可用数量。手写命令时也可以按需指定：

```bash
./build/aji_encode \
  --input test_clip.mkv \
  --output test_clip_4k_av1.mkv \
  --conf packaging/ubuntu24/runtime/animejanai.conf --slot 1003 \
  --model-dir ~/models --trtexec "$(command -v trtexec)" \
  --vcodec av1_nvenc \
  --vquality "-cq 20 -preset p6 -tune hq -split_encode_mode 2" \
  --pix-fmt yuv420p10 \
  --overwrite
```

### 使用软件编码器（无 NVENC 的 GPU，如 Tesla T4 / A10）

```bash
./build/aji_encode \
  --input test_clip.mkv \
  --output test_clip_4k.mkv \
  --conf packaging/ubuntu24/runtime/animejanai.conf --slot 1003 \
  --model-dir ~/models --trtexec "$(command -v trtexec)" \
  --vcodec libx265 \
  --overwrite
```

---

## 11. aji_encode 完整参数参考

完整列表以 `./build/aji_encode --help` 为准，常用参数：

```
aji_encode --input <f> --output <f> --conf <c> --slot <N> --model-dir <d>
           [--rife-model-dir <d>] [--trtexec <p>] [选项...]

  --conf <file>           animejanai.conf 配置文件（Runtime：包内 animejanai.conf；
                          源码：packaging/ubuntu24/runtime/animejanai.conf）
  --slot <N>              Slot 编号（内置 1001-1003，打包 conf 2001-2006、2025/2026、3025/3026）
  --model-dir <dir>       ONNX 模型目录（也是回退 TensorRT 时的 Engine 缓存目录）
  --rife-model-dir <dir>  RIFE 模型目录（<model-dir>/rife）
  --trtexec <path>        trtexec，回退 TensorRT 的模型首次使用时构建 Engine
  --vcodec <codec>        hevc_nvenc（默认）, av1_nvenc, h264_nvenc, libx265, libx264, ffv1 等
  --vquality "<args>"     编码器参数，如 "-cq 18 -preset p7 -tune hq -split_encode_mode 2"
  --pix-fmt <fmt>         yuv420p10（默认）, yuv420p, yuv444p, yuv444p10
  --final-resize-height H / --final-resize-factor %   AI 处理后缩放（Spline36）
  --decoder <mode>        auto（默认）, nvdec, cpu
  --pipeline-depth <N>    流水线深度；4x 模型建议 2 以降低显存
  --no-reuse-held-frames  关闭静止帧复用（默认开启；RIFE 方案不复用）
  --overwrite / --no-audio / --no-subs / --no-chapters
  --progress <mode>       line（默认，含 fps 与 eta）, json（含 eta_seconds）, none
  --log <file>            日志输出到文件
  --build-only            只构建需要的 Engine，不编码
```

插帧只通过 conf 配置：使用 RIFE Slot（2025/2026/3025/3026），或在自定义 conf 中给 Slot 加
`chain_1_rife=yes`、`chain_1_rife_model=426`、`chain_1_rife_factor_numerator=2`、
`chain_1_rife_factor_denominator=1`、`chain_1_rife_before_upscale=yes|no`、
`chain_1_rife_scene_detect_threshold=0.150`。倍率可以是分数（如 5/2）。`generate_cmd.sh`
的自定义插帧会自动写出这样的任务配置。上游 `aji_encode` 仍保留 `--engine` 直连测试入口，
本 Fork 的脚本不再使用。

---

## 12. 常见问题排错

### Q1: CMake 报 `Could NOT find CUDAToolkit`
```
确保 nvcc 在 PATH 中，或通过 CUDACXX 环境变量显式指定：
  CUDACXX=/usr/local/cuda/bin/nvcc cmake -B build -S .
```

### Q2: CMake 报 `Package 'libavformat' not found`
```
安装 ffmpeg 开发库：
  sudo apt install libavformat-dev libavcodec-dev libavutil-dev libavfilter-dev libswscale-dev
CMake 会跳过 aji_encode 的编译，但 libaji.so 和 aji_harness 仍能正常编译。
```

### Q3: 编译报 TensorRT 头文件找不到（`NvInfer.h: No such file`）
```
检查 TensorRT 安装路径并在 cmake 中指定：
  # apt 安装到系统路径
  cmake -B build -S . -DAJI_TRT_ROOT=/usr
  # 手动解压到 ~/sdk/tensorrt
  cmake -B build -S . -DAJI_TRT_ROOT=$HOME/sdk/tensorrt/usr
```

### Q4: 4x 模型（Slot 2004 / 2006）显存不足或速度很慢
```
1080p 输入的 4x 输出为 8K。加 --pipeline-depth 2（生成器会自动添加），
关闭其他占用显存的进程；必要时先缩小输入，或用 --final-resize-height 2160 输出 4K。
```

### Q5: 手工放在 ~/models 中的 .engine 消失了
```
libaji 会删除模型目录中所有不带当前 .trt-<版本>.gpu-<GPU> 后缀的 *.engine。
Engine 现在首次使用时自动构建，不需要手工准备；旧安装请先运行 ./deploy.sh --migrate。
```

### Q6: aji_encode 运行时报 `libaji_trt.so: cannot open shared object file`
```
确保运行 aji_encode 时在 animejanai-inference 项目目录下执行，
或将 build/ 目录加入 LD_LIBRARY_PATH：
  export LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

源码构建中，如果 libaji_trt.so 本身能找到、但它依赖的 TensorRT（libnvinfer）
加载失败，调度器会改用 build/libaji_cuda.so 并打印
"TensorRT isn't available; using the CUDA native kernels alone (aji_cuda)"。
此时打包的模型仍能运行，但自定义的非 native 模型会在 configure 时失败，
native=off 被忽略。看到这行日志时，请按上面的方法修复 TensorRT 的库路径。
```

### Q7: NVENC 编码报错（Tesla / 数据中心 GPU）
```
Tesla T4、A10 等数据中心 GPU 支持 NVENC，但某些无显示输出的型号可能不支持。
改用软件编码器：
  --vcodec libx265   或   --vcodec libx264
```

---

## 13. 附录：GPU 架构对照表

| 架构名称 | SM 版本 | 代表 GPU | 说明 |
|----------|--------|----------|------|
| Turing | sm_75 | RTX 2060/2070/2080, T4 | 最低支持 |
| Ampere | sm_80 | A100 | 数据中心 |
| Ampere | sm_86 | RTX 3060/3070/3080/3090 | 消费级 |
| Ada Lovelace | sm_89 | RTX 4060/4070/4080/4090 | 消费级 |
| Hopper | sm_90 | H100 | 数据中心 |
| Blackwell | sm_100 | B100/B200 | 数据中心 |
| Blackwell | sm_120 | RTX 5070/5080/5090 | 消费级 |

本项目默认编译所有架构的 CUDA 内核（sm75 ~ sm120），可在任意支持的 GPU 上运行。
如只在当前机器运行，可添加 `-DCMAKE_CUDA_ARCHITECTURES=native` 加速编译。

---

## 快速一键脚本（AutoDL Ubuntu 24.04 + CUDA 已预装）

```bash
#!/bin/bash
set -e

# 1. 安装依赖
sudo apt update && sudo apt install -y \
    build-essential cmake pkg-config git \
    libavformat-dev libavcodec-dev libavutil-dev libavfilter-dev libswscale-dev \
    ffmpeg

# 2. 安装 TensorRT（如未预装）
# sudo apt install -y tensorrt tensorrt-dev

# 3. 克隆并编译
git clone https://github.com/ahdiua/animejanai-inference.git
cd animejanai-inference
CUDACXX=/usr/local/cuda/bin/nvcc cmake -B build -S . \
    -DAJI_TRT_ROOT=/usr \
    -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build -j$(nproc)

# 4. 下载模型（含 RIFE；Engine 首次使用时自动构建）
./deploy.sh --venv
./deploy.sh --models

# 5. 超分测试
# ./build/aji_encode \
#     --input input.mkv --output output_4k.mkv \
#     --conf packaging/ubuntu24/runtime/animejanai.conf --slot 1003 \
#     --model-dir ~/models --rife-model-dir ~/models/rife \
#     --trtexec "$(command -v trtexec)" --vcodec hevc_nvenc --overwrite

echo "✅ 部署完成！"
```
## 模型下载

模型下载优先使用 `aria2c`（最多 4 连接，失败重试），未安装或下载失败时回退到 Python。
`--ffmpeg` / `--venv` 安装步骤会安装 `aria2`，已有环境也可运行 `sudo apt-get install -y aria2`。
下载显式设置兼容 CDN 的 User-Agent，避免默认 `Python-urllib` 请求被返回 HTTP 403；
模型地址要求 HTTPS，保留证书验证、ONNX 校验、下载收据、SHA256 与镜像回退，失败时打印对应 URL。
RIFE 模型包（约 320 MB，含全部版本）只下载一次，解出所需版本后按固定 SHA256 校验。

## deploy.sh 的检测、版本选择与下载校验

`--check` 仅诊断，不自动克隆源码或切换 `/usr/local/cuda`，依赖检查失败返回非零。
脚本默认操作自身所在的 fork 目录；从其他目录调用时，可用 `--project-root` 明确指定项目。
自动安装支持 Ubuntu 22.04/24.04 x86_64，并根据发行版选择对应 NVIDIA 源。
更新源前先验证 keyring，受影响的已有配置备份到 `/var/backups/aji-cuda-repo.*`。
旧的用户源或 Pin 保留，如发生冲突，可对照 APT 报错和备份手工确认。
Ubuntu 22.04 默认 Python 3.10 使用 NumPy 2.2.6，Python 3.12–3.14 使用打包版本。
系统 CMake 低于 3.24 时，`--ffmpeg` 会把 CMake 3.31.6 装进项目的 `.venv`，
`--build` 会自动选用它。资源紧张时可设置 `CMAKE_BUILD_PARALLEL_LEVEL=4`。

```sh
./deploy.sh --check
./deploy.sh --build --cuda-root /usr/local/cuda-13.2 --trt-root /usr
./deploy.sh --all --yes --cuda-version 13.2 --ffmpeg-variant n8.1
```

`--yes` 明确接受交互问题已有的默认值；没有默认值的问题仍然需要输入。
未指定 `--yes` 时，EOF 会取消操作；`--all` 在非交互环境中要求 `--yes`。
CUDA 安装版本必须为 13.x，TensorRT 的安装包限定 11.x。编译时 CUDA 以
`--cuda-root`、`CUDACXX`、PATH 的顺序选择；TensorRT 以 `--trt-root` 为准，
未指定时依次检查 `/usr` 和 `~/sdk/tensorrt/usr`。可用 `--trtexec` 指定工具路径，
其报告版本必须与所选开发头文件一致。CMake 与测试片段使用同一组解析结果。

FFmpeg 固定到 BtbN `autobuild-2026-08-31-13-27` 的月底构建，支持 n8.1 与 master
两个变体；NVENC 补丁固定到 `1475091ae9e8fb23cc22d565adf932a488d00bcd`。
这两类下载和 NVIDIA keyring 均核对脚本中记录的 SHA256；更新时须同时更新 URL 与摘要。
BtbN 的月底构建按其发布策略保留两年，固定资产失效时应更新版本，不会静默回退到 latest。
FFmpeg 会在新目录完成解压并检查必要文件，切换后验证通过再删除旧安装。
NVENC 补丁仅在检测到设备枚举故障且补丁测试通过时用于单次编码进程。

模型下载需要先执行 `--venv`。`scripts/download_model.py` 检查 HTTPS、下载长度及
ONNX 结构后才替换目标文件，并记录 `.download.json` 中的来源与 SHA256。
该记录用于检查本地文件完整性和 URL 是否一致，不是发布者签名；辅助工具支持
`--sha256` 传入可信摘要。无记录的旧下载会重新获取，自定义 URL 使用不同文件名。
从 URL 和本地路径导入时均要求单文件 ONNX。若模型依赖 `weights.bin` 等外置权重，
请先将其打包进 ONNX 文件。校验失败会保留原始文件。
清单中的模型还会核对固定的 SHA256。

安装会更新对应的 CUDA/FFmpeg profile，并迁移旧脚本写入 `.bashrc` 的已知环境变量行，
保留其他用户配置。库搜索路径不包含空目录项。一分钟测试的输入和输出放在独立的
`build/deploy-test.*` 目录，避免覆盖已有测试结果；失败返回非零。

部署逻辑的隔离回归测试可运行 `python3 sanity/test_deploy.py`，不需要 root、GPU 或网络。
安装 `onnx` 后会额外运行真实 ONNX 校验测试。完整测试和模块说明见 [scripts/README.md](scripts/README.md)。
