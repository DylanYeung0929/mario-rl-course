"""DQN agent: epsilon-greedy acting, TD target, gradient update, target sync.

The only difference between standard DQN and Double DQN lives in
``compute_targets`` (section "Double DQN action selection" below).  Everything
else is shared, so the controlled comparison uses the identical code path.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AgentConfig
from .model import QNetwork


def compute_td_targets(
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    next_q_online: torch.Tensor,
    next_q_target: torch.Tensor,
    gamma: float,
    double_dqn: bool,
) -> torch.Tensor:
    """Vectorised TD target, shared by DQN and Double DQN.

    DQN:        y = r + gamma * (1 - terminated) * max_a Q_target(s', a)
    Double DQN: a* = argmax_a Q_online(s', a)
                y = r + gamma * (1 - terminated) * Q_target(s', a*)
    """
    if double_dqn:
        actions = next_q_online.argmax(dim=1, keepdim=True)
        bootstrap = next_q_target.gather(1, actions).squeeze(1)
    else:
        bootstrap = next_q_target.max(dim=1).values
    return rewards + gamma * (1.0 - terminated) * bootstrap


class DQNAgent:
    def __init__(self, n_actions: int, obs_shape: tuple[int, int, int], cfg: AgentConfig):
        self.cfg = cfg
        self.n_actions = int(n_actions)
        self.obs_shape = tuple(obs_shape)
        self.device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")

        self.online = QNetwork(n_actions, in_channels=obs_shape[0]).to(self.device)
        self.target = QNetwork(n_actions, in_channels=obs_shape[0]).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        for p in self.target.parameters():
            p.requires_grad_(False)

        if cfg.optimizer.lower() != "adam":
            raise ValueError(f"unsupported optimizer {cfg.optimizer!r}")
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)

    # ------------------------------------------------------------------ acting
    @torch.inference_mode()
    def q_values(self, obs_stack: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(np.ascontiguousarray(obs_stack), device=self.device)
        x = x.float().div_(255.0).unsqueeze(0)
        return self.online(x).squeeze(0)

    def select_action(self, obs_stack: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
        if rng.random() < epsilon:
            return int(rng.integers(self.n_actions))
        q = self.q_values(obs_stack)
        return int(torch.argmax(q).item())

    # --------------------------------------------------------------- learning
    def compute_targets(
        self,
        next_obs: torch.Tensor,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
    ) -> torch.Tensor:
        """Return r + gamma * (1 - terminated) * bootstrap_value.

        ``terminated`` is a float mask (1 = true game over / level clear);
        time-limit truncations are 0 so the value bootstraps from the final
        observation.  For Double DQN the action is chosen by the online network
        and evaluated by the target network.
        """
        with torch.no_grad():
            return compute_td_targets(
                rewards,
                terminated,
                self.online(next_obs),
                self.target(next_obs),
                self.cfg.gamma,
                self.cfg.double_dqn,
            )

    def update(self, batch: dict[str, np.ndarray], collect_stats: bool = False) -> dict[str, float]:
        obs = torch.as_tensor(batch["obs"], device=self.device).float().div_(255.0)
        next_obs = torch.as_tensor(batch["next_obs"], device=self.device).float().div_(255.0)
        actions = torch.as_tensor(batch["action"], device=self.device, dtype=torch.long)
        rewards = torch.as_tensor(batch["reward"], device=self.device, dtype=torch.float32)
        terminated = torch.as_tensor(batch["terminated"], device=self.device, dtype=torch.float32)

        q_values = self.online(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            targets = self.compute_targets(next_obs, rewards, terminated)

        loss = F.smooth_l1_loss(q_values, targets, beta=self.cfg.huber_delta)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.grad_clip)
        self.optimizer.step()

        if not collect_stats:
            # Diagnostics force a device synchronisation; only pay for them on
            # logging steps (every log_update_every optimizer updates).
            return {}
        td = (targets - q_values).detach()
        grad_norm_value = float(grad_norm.item())
        return {
            "loss": float(loss.item()),
            "q_mean": float(q_values.mean().item()),
            "q_abs_max": float(q_values.abs().max().item()),
            "target_mean": float(targets.mean().item()),
            "td_abs_mean": float(td.abs().mean().item()),
            "td_abs_max": float(td.abs().max().item()),
            # NOTE: clip_grad_norm_ returns the total norm BEFORE clipping.
            # The value below is therefore the pre-clip norm.
            "grad_norm_preclip": grad_norm_value,
            "grad_clip": float(self.cfg.grad_clip),
            "grad_clipped": bool(grad_norm_value > self.cfg.grad_clip),
        }

    @torch.no_grad()
    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    # ------------------------------------------------------------- checkpoint
    def state_dict(self) -> dict:
        return {
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
