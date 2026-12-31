"""Resolve the default data workspace for checkout and installed commands."""

from pathlib import Path

# 直接运行旧脚本时沿用仓库路径。安装包不能把用户数据写进 site-packages。
_checkout = Path(__file__).resolve().parents[2]
ROOT = _checkout if (_checkout / "run_medium.py").is_file() else Path.cwd()
