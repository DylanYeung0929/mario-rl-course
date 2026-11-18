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

## D3. 检查点合并后 ZIP 校验发现块内损坏

- **现象**：首次 16 路分块合并后文件为 2,876,433,761 B，比 Content-Length
  2,862,036,321 B 多 14,397,440 B；`python -m zipfile -t` 报告
  `functorch/_C.cp313-win_amd64.pyd` 损坏。
- **原因**：`part_04`/`part_14` 在“记录进度”之后仍被旧 curl 继续写入，
  随后又按旧进度追加了子块，导致这两块重复拼接。
- **修复**：删除这两块，按其完整 Range 重新分成 8 个子块下载（共 16 个
  子块），按全局顺序合并；校验总字节数等于 2,862,036,321，ZIP 测试无报错。
- **验证**：`torch==2.9.1+cu128` 导入成功，`torch.cuda.is_available()==True`。

## D4. check_env.py 写 JSON 时 `np.int64` 不可序列化

- **现象**：环境验收全部执行完毕后，`json.dump(report)` 抛
  `TypeError: Object of type int64 is not JSON serializable`。
- **原因**：nes-py 的 `info` 字段和部分计数值是 NumPy 标量。
- **修复**：在 `utils.py` 增加 `json_default`，统一转换 `np.integer` /
  `np.floating` / `np.ndarray` / `np.bool_`；`JsonlWriter` 与 `write_json`
  全部使用它。
- **验证**：`scripts/check_env.py` 输出完整 `env_check.json`。

## D5. 检查点无法用 `weights_only=True` 加载

- **现象**：`torch.load(..., weights_only=True)` 报
  `Unsupported global: torch.torch_version.TorchVersion`。
- **原因**：检查点里直接保存了 `torch.__version__`，在 PyTorch 2.9 中它是
  `TorchVersion` 对象而非纯 `str`。
- **修复**：保存时改为 `str(torch.__version__)`；RNG 状态也改成纯
  primitives/tensor（NumPy 状态数组转成 CPU tensor），避免 pickle 任意对象。
- **验证**：`scripts/check_pipeline.py` 的 `checkpoint_roundtrip_weights` 与
  `checkpoint_roundtrip_state` 通过；加载 final.pt 复现评测值
  `max_x=436, return=196`，与 `final_eval.json` 完全一致。

## D6. 评测达到决策上限时未标记为截断

- **现象**：短程试跑的最终评测在 1000 决策处结束，但 `failure_reason`
  记为 `incomplete`，`timeout_rate=0`。
- **原因**：`run_episode` 的 for 循环自然结束后，没有把“达到
  `max_episode_decisions`”显式标记成 `truncated`；训练循环里有这个处理，
  评测路径漏了。
- **修复**：循环结束后若未终止且决策数达到上限，置 `truncated=True`。
- **验证**：重跑 `smoke_double_seed0_v2`，最终评测按真实结果分类为
  `death`；达到上限的场景会记为 `timeout`。

## D7. 奖励尺度下梯度裁剪过强（待确认的参数调整）

- **现象**：55k 决策试点中，90.8% 的优化器更新 `grad_norm > 10`，
  中位数 28.75，p90 89.71，说明 `grad_clip=10` 对绝大多数更新都做了缩放。
- **原因**：环境原始奖励范围 `[-15,15]`、4 帧累加后单步回报可达 ±60，
  其梯度量级明显大于 Atari 常用的裁剪后奖励（±1）设定；若直接沿用
  `clip=10`，有效学习率会被压得过低。
- **候选修复**：正式训练将 `grad_clip` 调到 40（约保留 p75 以内的原始
  梯度，仍能抑制极端值），其余超参数不变；先用短程开发评测验证不出现
  NaN/发散，再冻结进入正式比较。
- **状态**：正式训练的 `configs/formal.yaml` 使用 `grad_clip=40`；`base.yaml`
  保留 10 作为早期配置。正式日志保留裁剪前梯度范数、阈值与是否裁剪。

## D8. 外部 GPU 争用导致 run3 触发 120 分钟保护（预算统一调整）

- **现象**：2026-11-18 17:57 左右，`nvidia-smi` 显示 GPU 利用率 98%、
  温度 81\,$^\circ$C，但训练进程自身只占 ~50 MiB；另有一个长期运行的
  `Miniconda python scripts/app.py --ckpt X:/llm-course/...` 进程占用 GPU。
  训练速率从 ~150 决策/秒降到 116–127 决策/秒。
- **后果**：`formal_double_dqn_seed1`（run3）在 120 分钟保护触发时约到
  0.92M 决策，未完成原定 1M；900k 检查点已正常保存。
- **处理**：不单独缩减某一种算法。将 `configs/formal.yaml` 的
  `total_agent_steps` 统一改为 **900,000**，应用于 run4–run6；run1–run2
  已完成的 1M 保留为补充结果。主比较统一使用所有运行共同完成的最小检查点
  **900k**（run3 的 900k 评测也已写入）。
- **验证**：run3 的 `stop_reason`、实际步数、900k 检查点与评测均保留；
  分析脚本 `scripts/analyze_results.py` 读取所有运行的共同检查点，而不是
  把不同预算的最终点混在一起。
- **未做**：未结束或修改其他用户的 GPU 进程；未使用 force push；未删除
  旧运行。
