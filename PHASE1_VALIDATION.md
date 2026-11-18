# 阶段一：环境兼容性验证与短程试跑报告

日期：2026-11-18　项目根目录：`X:\mario-rl-course`

## 1. 结论

环境、预处理、回放、CNN、DQN/Double DQN、训练/评测/检查点全链路已验证通过。
按实测吞吐，**2 种算法 × 3 个训练 seed × 1,000,000 决策**预计需要
**9–10 小时墙钟**，低于 12 小时上限；新增磁盘 < 2 GiB，低于 30 GiB 上限。
**可以进入正式训练**，但建议采用 `configs/formal.yaml` 中的两项修正：
`grad_clip=40`、评测采用 1 个贪心 episode（环境与策略确定，重复 seed 轨迹相同）。

## 2. 任务配置

| 项目 | 值 |
|---|---|
| 环境 ID | `SuperMarioBros-1-1-v0`（gym-super-mario-bros 9.1.0 / Gymnasium 1.4.0） |
| 动作集 | `SIMPLE_MOVEMENT`，7 个动作（NOOP / right / right+A / right+B / right+A+B / A / left） |
| 观测 | RGB 240×256×3 → 灰度 84×84 uint8 → 4 帧堆叠 `(4,84,84)`，网络内 /255 |
| 帧跳过 | 4 帧/决策，遇 terminated/truncated 提前停止 |
| 奖励 | 环境原始返回值（每帧裁剪到 [-15,15]），分量逐 episode 记录 |
| 终止 | 死亡/通关不 bootstrap；决策上限截断 bootstrap |
| 网络 | 3 层 CNN（32/64/64）+ 512 全连接，1,687,719 参数 |
| 算法 | Double DQN（可切换标准 DQN），γ=0.99，Adam lr=1e-4，batch=32 |
| 回放 | 50,000 条 uint8 堆叠观测，2,692 MiB RAM |
| 探索 | ε 线性 1.0→0.05，100k 决策 |

## 3. 环境与兼容性

| 组件 | 版本 |
|---|---|
| Python | 3.13.3 |
| PyTorch | 2.9.1+cu128 |
| NumPy | 2.2.6 |
| Gymnasium | 1.4.0 |
| gym-super-mario-bros | 9.1.0 |
| nes-py | 9.0.1 |
| OpenCV | 5.1.0.95 |

关键结论：PyPI 上 nes-py 只有 cp313/cp314 的 Windows wheel，旧教程的
`gym-super-mario-bros==7.4.0 + nes-py==8.2.1 + Python 3.8` 组合在 Windows
需要本地编译，不可行。9.x 已迁移到 Gymnasium，ROM 随包自带。

## 4. 验收结果

| 检查 | 结果 |
|---|---|
| reset / 随机 step / 关卡信息 | 通过（x_pos=40, time=400, life=2） |
| RGB 渲染 | 通过，240×256×3 uint8 |
| 短视频导出 | 通过，300 帧 / 60 fps，H.264 可读 |
| 同 seed + 同动作确定性 | 通过，133 帧逐像素一致 |
| reset(seed) 是否改变初始状态 | **否**（NES backup 状态逐位恢复） |
| 终止传播 | 通过，随机策略 8019 帧后死亡 |
| 帧堆叠边界 | 通过，reset 清空历史，push 顺序正确 |
| TD 目标（DQN/Double） | 通过，已知数值 `[0.5,4.5]` / `[4.5,5.0]` |
| terminated mask | 通过，`[0,4.5]` |
| 目标网络冻结/同步 | 通过 |
| 梯度只更新在线网络 | 通过 |
| 回放 dtype/shape/终止标记 | 通过（uint8, int64, terminated/truncated 分开） |
| 检查点保存/加载 | 通过（`weights_only=True`）；加载 final.pt 复现评测 `max_x=436, return=196` |
| 断点恢复 | 通过，300→400 步计数连续；回放池不恢复，已记录限制 |
| 无 NaN / 梯度正常 | 通过（30k 短跑，loss/Q 全部有限） |

验收日志：`artifacts/env_check/env_check.json`、
`artifacts/pipeline_check/pipeline_check.json`。

## 5. 实测吞吐与资源

| 指标 | 实测 |
|---|---|
| 环境 + 预处理 | 760 原始帧/秒；190 决策/秒（55k 试点） |
| 30k 无评测短跑 | 227 决策/秒 |
| 优化器更新 | 4.2–7.4 ms/次（batch 32） |
| 训练进程 CPU | 约 97%（单核瓶颈，CPU 仿真） |
| GPU 利用率 | 约 33%（峰值 47%），功耗约 10 W，温度 51–52 °C |
| PyTorch 显存 | allocated ≈ 58 MiB，reserved ≈ 86 MiB |
| 进程 RSS | 峰值 3.8 GiB（含 50k uint8 回放） |
| 系统 RAM | 峰值约 30.6 / 63.8 GiB |
| 检查点大小 | 25.8 MiB/个 |

资源日志：`runs/pilot_55k_double_seed0/resources.jsonl`（每 10 s）。

## 6. 参考基线（3 episodes，上限 3000 决策）

| 策略 | 平均最远 x | 平均原始回报 | 失败类型 |
|---|---|---|---|
| 随机 | 930 | 813.7 | 全部死亡 |
| NOOP | 40 | -415.0 | 全部死亡 |
| 固定 right+A | 296 | 231.0 | 全部死亡 |

## 7. 55k 决策试点（非正式结果）

- 211 个 episode，全部死亡，0 次通关。
- 最远位置最好 2007；最近 10 个 episode 平均 752.6（前 10 个平均 725.6）。
- ε=0.479，loss 中位数 1.36，TD 中位数 1.68，Q 均值约 15。
- 说明系统在学习（最好位置超过随机基线均值），但 55k 远不足以通关，符合预期。

## 8. 发现的问题与处理

见 `DEBUG_NOTES.md`（D1–D7）。其中 D7 是参数问题：

- 90.8% 的更新 `grad_norm > 10`，中位数 28.75，p90 89.71；原始奖励尺度
  使 `grad_clip=10` 过度缩放。
- 改为 40 后跑 30k 决策：2,501 次更新，loss/Q 全部有限，末次 grad_norm
  15.5，未出现发散。

## 9. 正式训练预算（建议）

| 项目 | 预算 |
|---|---|
| 算法 | DQN、Double DQN |
| seed | 0, 1, 2（每种算法 3 个） |
| 每次运行 | 1,000,000 决策（约 4M 环境帧） |
| 单次预计墙钟 | 88 min（按 190 决策/s；30k 短跑实测 227/s，偏保守） |
| 6 次合计 | 约 9–10 h（含每 100k 评测与检查点） |
| 磁盘 | 检查点约 1.7 GiB + 日志/视频 < 0.3 GiB |
| 回放内存 | 2.63 GiB/进程（同时只跑一个训练进程） |
| 失败保留 | 所有 seed 均保留，不只挑最好 |

正式配置：`configs/formal.yaml`（`grad_clip=40`，每 100k 评测 1 个贪心
episode，每 100k 保存检查点，单次 120 min 墙钟上限）。

## 10. 代码与复现

- GitHub（private）：https://github.com/DylanYeung0929/mario-rl-course
- 本地：`X:\mario-rl-course`
- 依赖锁定：`environment.lock.txt`、`requirements.txt`
- 复现命令见 `README.md`
