# 具身智能基础作业四：Super Mario Bros 1-1 视觉强化学习（CNN + Double DQN）

本项目在固定关卡 **Super Mario Bros 1-1** 上，从像素观测出发训练一个
**CNN + Double DQN** 智能体控制马里奥。同一代码路径可通过配置切换标准
DQN 与 Double DQN，用于受控比较。

- 代码仓库（private）：https://github.com/DylanYeung0929/mario-rl-course
- 阶段一验收报告：`PHASE1_VALIDATION.md`
- 调试记录：`DEBUG_NOTES.md`

## 1. 环境与版本（实测）

| 项目 | 值 |
|---|---|
| 环境 ID | `SuperMarioBros-1-1-v0`（gym-super-mario-bros 9.1.0，Gymnasium API） |
| Python | 3.13.3（虚拟环境 `X:\mario-rl-course\.venv`） |
| PyTorch | 2.9.1+cu128 |
| NumPy | 2.2.6 |
| Gymnasium | 1.4.0 |
| nes-py | 9.0.1（自带 ROM，无需额外下载） |
| 显卡 | RTX 4070 Laptop 8GB，驱动 CUDA 13.0 |
| 操作系统 | Windows 11 |

**兼容性说明**：PyPI 上 nes-py 仅有 cp313/cp314 的 Windows wheel
（9.0.x），8.2.1 及更早版本无 Windows 轮子、需要本地编译。因此本项目选择
Python 3.13 + nes-py 9.0.1 + gym-super-mario-bros 9.1.0（该版本已迁移到
Gymnasium），不沿用旧教程中的 Python 3.8 + gym 0.21 组合。

## 2. 安装

```bash
cd X:/mario-rl-course
python -m venv .venv
.venv/Scripts/python.exe -m pip install "numpy==2.2.6" "gymnasium==1.4.0" \
  "gym-super-mario-bros==9.1.0" "nes-py==9.0.1" opencv-python-headless \
  matplotlib pandas psutil pyyaml imageio imageio-ffmpeg tqdm
.venv/Scripts/python.exe -m pip install "torch==2.9.1+cu128" \
  --index-url https://download.pytorch.org/whl/cu128
```

完整版本锁定见 `requirements.txt` 与 `environment.lock.txt`。

## 3. 观测、动作、奖励与终止

- **观测**：原始 RGB 240×256×3 uint8 → 灰度 → 84×84 uint8 → 最近 4 帧堆叠
  `(4, 84, 84)`；网络内除以 255 归一化。
- **动作**：`SIMPLE_MOVEMENT` 共 7 个离散动作：
  `NOOP / right / right+A / right+B / right+A+B / A / left`
  （A 跳跃，B 加速/发射）。
- **动作重复**：每个决策重复 4 个底层模拟帧；若中途 `terminated/truncated`
  立即停止，不继续 step。
- **奖励**：直接使用环境返回值（`reward_range=(-15,15)`，每个底层帧裁剪）。
  环境内部奖励分量（progress/time/score/coins/powerup/completion/death）逐
  episode 记录在 `episodes.jsonl` 的 `reward_components` 中，未额外增加塑形。
- **终止/截断**：`terminated` 为死亡或通关，TD 目标不 bootstrap；超过
  `max_episode_decisions` 的截断 `truncated=True`，TD 目标使用最终观测
  bootstrap。

## 4. 目录结构

```
configs/base.yaml        # 默认超参数
src/mario_rl/            # 算法源码
  envs.py                # 环境与动作集
  preprocess.py          # 灰度/缩放/帧堆叠
  replay.py              # uint8 经验回放
  model.py               # CNN Q 网络
  agent.py               # ε-greedy、DQN/Double DQN 目标、更新、目标网络
  evaluate.py            # 评测、指标、录像
  train.py               # 训练主循环、日志、检查点
  utils.py               # 资源采样、检查点、哈希
scripts/check_env.py     # 环境验收
scripts/check_pipeline.py# 算法单元级验收
scripts/baselines.py     # 随机/NOOP/固定策略基线
runs/<run_id>/           # 每次实验的完整日志与权重
artifacts/               # 验收产物、基线、图表
report/                  # 最终 LaTeX 报告
```

## 5. 运行

```bash
# 环境验收
PYTHONPATH=src .venv/Scripts/python.exe scripts/check_env.py
# 算法验收
PYTHONPATH=src .venv/Scripts/python.exe scripts/check_pipeline.py
# 基线
PYTHONPATH=src .venv/Scripts/python.exe scripts/baselines.py --episodes 3
# 训练（Double DQN）
PYTHONPATH=src .venv/Scripts/python.exe -m mario_rl.train \
  --config configs/base.yaml --run-id double_dqn_seed0
# 训练（标准 DQN，相同配置）
PYTHONPATH=src .venv/Scripts/python.exe -m mario_rl.train \
  --config configs/base.yaml --run-id dqn_seed0 --no-double-dqn

# 正式受控比较（1M 决策/seed，grad_clip=40，每 100k 评测与保存）
PYTHONPATH=src .venv/Scripts/python.exe -m mario_rl.train \
  --config configs/formal.yaml --run-id double_dqn_seed0 --seed 0
```

`configs/smoke.yaml` 与 `configs/resume_test.yaml` 仅用于系统验收，不代表
学习实验。

## 6. 计数口径

- `agent_step`：一次动作选择（决策步），默认对应 4 个底层帧。
- `env_frames`：底层 NES 模拟帧数。
- `updates`：优化器更新次数（每 `train_every` 个决策一次）。
- 三者分别记录在 `episodes.jsonl` / `updates.jsonl` / `run_summary.json`，
  不混用“训练步数”。

## 7. 检查点与恢复限制

检查点保存在线网络、目标网络、优化器、计数器、ε 进度和 Python/NumPy/
PyTorch RNG 状态。**不保存回放池和模拟器状态**，因此恢复后需要重新 warmup，
不是逐步精确续训；报告中明确说明这一点。

## 8. 评测

- 训练与评测使用独立环境，评测不更新参数，默认 ε=0（贪心）。
- gym-super-mario-bros 在 reset 时恢复 NES backup 状态，`seed` 不改变初始
  游戏状态；因此同一贪心策略的多次评测轨迹会完全相同。报告中将按“重复
  轨迹相关”披露，不把它们当作独立试验。

## 9. 参考资料

- PyTorch 官方 Mario RL 教程：https://pytorch.ac.cn/tutorials/intermediate/mario_rl_tutorial.html
- Mnih et al., *Human-level control through deep reinforcement learning*, Nature 2015.
- van Hasselt et al., *Deep Reinforcement Learning with Double Q-learning*, AAAI 2016.
- gym-super-mario-bros: https://github.com/Kautenja/gym-super-mario-bros
- nes-py: https://github.com/Kautenja/nes-py

## 许可证 / License

本仓库中由 DylanYeung0929 有权重新授权的原创内容采用 [MITNC-1.1](LICENSE)。第三方的代码、依赖、数据集、赛题、游戏内容、图片、字体及其他素材，以及合作成果，仍适用各自的原有许可与权利声明。MITNC-1.1 是源代码可用许可证，不是 OSI 认可的开源许可证。

Original material in this repository that DylanYeung0929 has the right to relicense is available under [MITNC-1.1](LICENSE). Third-party code, dependencies, datasets, problem statements, game content, images, fonts and other materials, as well as jointly authored works, remain subject to their own licenses and rights. MITNC-1.1 is source-available, not an OSI-approved open-source license.
