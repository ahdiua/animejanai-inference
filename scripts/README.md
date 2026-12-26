# 部署与编码向导维护说明

`./deploy.sh` 和 `./generate_cmd.sh` 是兼容入口。Python 3.10+ 标准库负责交互和流程，
Linux 的 `aji_profile` 读取视频与配置。只有模型格式校验、转换和可选的 7z 解压需要项目虚拟环境。

## 修改入口

| 需求 | 修改位置 |
|---|---|
| 增加部署选项和菜单项 | [deploy.py](deploy.py) 的 `ACTIONS`，命令别名、菜单和帮助共用一张表 |
| 调整只读诊断、CUDA、TensorRT 或 CMake 查找 | [environment.py](aji_tools/environment.py) |
| 更新 Ubuntu 源、APT 包、环境变量 | [ubuntu.py](aji_tools/ubuntu.py)。提权操作通过 `root_run`，测试中替换它 |
| 调整 FFmpeg、补丁、Python 工具安装 | [install.py](aji_tools/install.py) 和 [downloads.py](aji_tools/downloads.py) |
| 修改构建或 1 分钟测试 | [build.py](aji_tools/build.py) |
| 更新模型及摘要 | [runtime-models.tsv](runtime-models.tsv) 和 [assets.py](aji_tools/assets.py)，源码与打包共用 |
| 安装、导入或迁移模型 | [models.py](aji_tools/models.py)、[download_model.py](download_model.py) 和 [migrate.py](aji_tools/migrate.py) |
| 修改向导问答、参数和脚本输出 | [wizard.py](aji_tools/wizard.py)、[commands.py](aji_tools/commands.py) |
| 调整选链、预设、RIFE 映射 | [aji_conf.cpp](../src/aji_conf.cpp) 与 [aji_profile.cpp](../src/aji_profile.cpp)。[profiles.py](aji_tools/profiles.py) 只读规范化结果，按用户选择覆盖字段 |
| 更新 Runtime 依赖 | [runtime-versions.sh](runtime-versions.sh) 用纯 `KEY=value` 行，供 Python 和 Bash 共同读取。APT 包名与架构开关在 [runtime-inputs.sh](runtime-inputs.sh) |

## 排查选链

下面的命令只读配置、容器信息和模型文件，无需 GPU。编译 `aji_encode` 时会同时构建辅助程序。

```bash
conf=packaging/ubuntu24/runtime/animejanai.conf
./build/aji_profile snapshot "$conf" 1003
./build/aji_profile rife-models "$HOME/models/rife"
./build/aji_profile probe "input.mkv"
./build/aji_profile check "$conf" 1003 "$HOME/models" "$HOME/models/rife" "0 1920 1080 24000/1001 1000"
```

`check` 的最后一个参数使用 `probe` 的前五个字段，依次为视频流序号、宽、高、帧率、时基分母。
成功输出链序号、是否有超分或缩放、插帧模型名（关闭时为 `-`）、倍率分子和分母。
探测器和编码器使用同一套主视频流选择、补齐尺寸和帧率规则。

每批次创建独立配置，再原子替换 `run_encode.sh`。路径和编码选项通过 `shlex` 转义，
生成时不启动用户的编码任务。新增向导模块时同步更新 [打包文件清单](runtime-inputs.sh)。

## 验证

在项目根目录运行。向导测试用 C++17 编译器、pkg-config 和 FFmpeg 的
`libavformat-dev`、`libavcodec-dev`、`libavutil-dev` 编译真实的 CPU 探测器。
安装 ffmpeg 和 ffprobe 后可检查多轨片段。使用含 ONNX 的解释器可执行外置权重测试。

```bash
.venv/bin/python3 -B -m unittest sanity.test_generate_cmd sanity.test_deploy \
    sanity.test_package_download sanity.test_prune_prereleases
ctest --test-dir build -L cpu --output-on-failure
AJI_ENCODE_BIN="$PWD/build/aji_encode" python3 -B -m unittest sanity.test_encode_decode sanity.test_encode_mux
```

前四组脚本测试在临时目录执行，模拟 APT、下载和 GitHub API。最后一条需要 CUDA、NVDEC 和 FFV1。
