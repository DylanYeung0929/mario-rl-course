"""Render real source-code screenshots (HTML + headless Edge), never generated images.

Each PNG contains: snippet id/title, repository path, exact line range, and the
code commit.  Text comes from the final source files; Pygments only performs
syntax highlighting and Edge only rasterises the page.

Usage:
    .venv/Scripts/python.exe scripts/make_code_screenshots.py
"""
from __future__ import annotations

import hashlib
import html
import json
import subprocess
import time
from pathlib import Path

from PIL import Image, ImageChops
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer, YamlLexer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "code_shots"
HTML_DIR = OUT / "html"
EDGE = Path(r"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")

SNIPPETS = [
    ("S1", "环境与7动作集构建", "src/mario_rl/envs.py", "def make_env(", "    return env"),
    ("S2", "灰度与缩放预处理", "src/mario_rl/preprocess.py", "def preprocess_frame(", "    return np.ascontiguousarray"),
    ("S3", "4帧堆叠与episode边界", "src/mario_rl/preprocess.py", "class FrameStack:", "        return self._buf"),
    ("S4", "uint8经验回放：写入", "src/mario_rl/replay.py", "    def push(", "        self.size = min"),
    ("S5", "uint8经验回放：采样", "src/mario_rl/replay.py", "    def sample(", "        }"),
    ("S6", "CNN Q网络", "src/mario_rl/model.py", "class QNetwork", "        return sum("),
    ("S7", "DQN / Double DQN 目标", "src/mario_rl/agent.py", "def compute_td_targets(", "    return rewards +"),
    ("S8", "ε-greedy动作选择", "src/mario_rl/agent.py", "    def select_action(", "        return int(torch.argmax"),
    ("S9", "损失、反传与梯度裁剪", "src/mario_rl/agent.py", "    def update(", "        return {"),
    ("S10", "目标网络同步", "src/mario_rl/agent.py", "    def sync_target(", "self.target.load_state_dict"),
    ("S11", "动作重复与终止提前停止", "src/mario_rl/train.py", "            terminated = truncated = False", "            t_env +="),
    ("S12", "回放写入与截断bootstrap", "src/mario_rl/train.py", "            obs_stack = stack.get().copy()", "            replay.push("),
    ("S13", "优化更新与目标网络周期", "src/mario_rl/train.py", "            if (", "                    agent.sync_target()"),
    ("S14", "ε线性衰减", "src/mario_rl/train.py", "def epsilon_by_step(", "    return float"),
    ("S15", "评测回合与录像", "src/mario_rl/evaluate.py", "def run_episode(", "    finally:"),
    ("S16", "检查点保存", "src/mario_rl/utils.py", "def save_checkpoint(", "    return sha256_file"),
    ("S17", "检查点加载", "src/mario_rl/utils.py", "def load_checkpoint(", "    return payload"),
    ("S18", "正式实验配置", "configs/formal.yaml", "env:", "  out_root: runs"),
]
MAX_LINES = 46


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def locate(lines: list[str], marker: str, start_at: int = 0) -> int:
    for i in range(start_at, len(lines)):
        if marker in lines[i]:
            return i
    raise ValueError(f"marker not found: {marker!r}")


def render_one(sid: str, title: str, rel: str, start_marker: str, end_marker: str, commit: str) -> dict:
    path = ROOT / rel
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    start = locate(lines, start_marker)
    end = locate(lines, end_marker, start)
    end = min(end, start + MAX_LINES - 1, len(lines) - 1)
    code = "\n".join(lines[start : end + 1])
    lexer = YamlLexer() if rel.endswith((".yaml", ".yml")) else PythonLexer()
    formatter = HtmlFormatter(
        linenos="table",
        linenostart=start + 1,
        style="friendly",
        cssclass="highlight",
    )
    body = highlight(code, lexer, formatter)
    css = formatter.get_style_defs(".highlight")
    n_lines = end - start + 1
    height = 64 + n_lines * 21 + 26
    header = (
        f'<div class="hdr"><span class="tag">{sid}</span> {html.escape(title)}'
        f'<span class="meta">{html.escape(rel)} : L{start + 1}–L{end + 1}'
        f' &nbsp;|&nbsp; commit {commit} &nbsp;|&nbsp; {time.strftime("%Y-%m-%d")}</span></div>'
    )
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<style>
html,body{{margin:0;padding:0;background:#ffffff;}}
body{{width:1500px;}}
.hdr{{font-family:Consolas,'Microsoft YaHei',monospace;font-size:16px;font-weight:bold;
     padding:12px 18px;border-bottom:2px solid #1f4e79;color:#1f2937;background:#eef3f9;}}
.hdr .tag{{display:inline-block;background:#1f4e79;color:#fff;padding:2px 8px;margin-right:8px;border-radius:3px;}}
.hdr .meta{{float:right;font-weight:normal;font-size:13px;color:#4b5563;padding-top:3px;}}
.code{{padding:12px 18px 18px 18px;}}
{css}
.highlight{{background:#fff;}}
.highlight pre{{font-family:Consolas,'Microsoft YaHei',monospace;font-size:15px;line-height:21px;margin:0;}}
.highlight table{{border-spacing:0;}}
.highlight td{{padding:0;vertical-align:top;}}
.highlight .lineno{{color:#9aa4b2;padding-right:14px;text-align:right;user-select:none;}}
</style></head><body>{header}<div class="code">{body}</div></body></html>"""
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    html_path = HTML_DIR / f"{sid}.html"
    html_path.write_text(page, encoding="utf-8")
    png_path = OUT / f"{sid}.png"
    cmd = [
        str(EDGE),
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        f"--window-size=1500,{height}",
        "--virtual-time-budget=1500",
        f"--screenshot={png_path}",
        html_path.as_uri(),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if not png_path.exists():
        raise RuntimeError(f"Edge screenshot failed for {sid}: {proc.stderr[-500:]}")
    im = Image.open(png_path).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    bbox = ImageChops.difference(im, bg).getbbox()
    if bbox:
        im = im.crop((0, 0, im.width, min(im.height, bbox[3] + 16)))
    im.save(png_path)
    return {
        "id": sid,
        "title": title,
        "file": rel,
        "line_start": start + 1,
        "line_end": end + 1,
        "n_lines": n_lines,
        "commit": commit,
        "source_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "png": str(png_path.relative_to(ROOT)).replace("\\", "/"),
        "png_sha256": hashlib.sha256(png_path.read_bytes()).hexdigest(),
        "truncated_to_max_lines": (end - start + 1) >= MAX_LINES,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    commit = git_commit()
    records = []
    for spec in SNIPPETS:
        rec = render_one(*spec, commit)
        records.append(rec)
        print(rec["id"], rec["png"], rec["line_start"], rec["line_end"])
    # also render the acceptance report snippet? no
    with open(OUT / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump({"commit": commit, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "snippets": records}, fh, ensure_ascii=False, indent=2)
    print("manifest written")


if __name__ == "__main__":
    main()
