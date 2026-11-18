# 调试记录（真实发生，按时间顺序）

本文件只记录实际遇到并处理的问题；命令、现象、原因、修复和验证结果均来自
本次会话，不做事后编造。

## D1. nes-py 在 Windows 上没有可用的旧版 wheel

- **现象**：计划沿用常见教程的 `gym-super-mario-bros==7.4.0 + nes-py==8.2.1`。
  查询 PyPI 文件列表发现 `nes-py 8.2.1` 只有 `cp39-macosx` wheel，Windows
  需要本地编译；`nes-py 9.0.x` 才提供 `cp313/cp314-win_amd64` wheel。
- **原因**：nes-py 的 Windows 预编译轮子从 9.0.0 才开始发布，且只支持
  Python 3.13/3.14；旧教程的 Python 3.8 组合在本机不可行。
- **修复**：使用 Python 3.13.3 + `nes-py==9.0.1` +
  `gym-super-mario-bros==9.1.0`。后者已迁移到 Gymnasium（依赖
  `gymnasium>=1.0.0`），环境 ID 仍为 `SuperMarioBros-1-1-v0`。
- **验证**：`scripts/check_env.py` 中 reset、随机 step、RGB 渲染、确定性
  检查均通过；ROM 随包自带（`gym_super_mario_bros/_roms/super-mario-bros.nes`），
  未下载外部 ROM。

## D2. PyTorch CUDA wheel 官方源单线程下载过慢

- **现象**：`pip install torch==2.9.1+cu128 --index-url
  https://download.pytorch.org/whl/cu128` 运行约 14 分钟后 wheel 仅下载
  约 200 MB / 2.86 GB，估算需数小时。
- **实测**：单线程约 0.4 MB/s；16 路 HTTP Range 并发约 8–10 MB/s。
- **第一次并发尝试失败**：把 `cat chunks | while read ... & done` 放进管道，
  后台 curl 属于子 shell，管道结束后父 shell 的 `wait` 等不到它们，16 个
  分块只写了约 10 KB，且遗留 curl 进程占住文件（`rm: Device or resource busy`）。
- **修复**：
  1. `taskkill /IM curl.exe /F` 清理遗留进程；
  2. 用 `mapfile -t CHUNKS < chunks.txt` 在主 shell 中循环启动后台 curl，
     再 `wait`；
  3. 合并分块后校验总字节数为 2,862,036,321。
- **验证**：见 `artifacts/` 下安装记录；`torch.cuda.is_available()==True`，
  `torch.__version__ == 2.9.1+cu128`。

## D3. 待补充

后续环境验收、短程试跑中的真实报错会继续记录在本文件。
