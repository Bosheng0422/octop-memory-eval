"""Private dashboard keys, kept outside job snapshots and the public API."""

import json
import os
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile


def validated_key(value):
    if not isinstance(value, str):
        raise ValueError("密钥格式错误")
    value = value.strip()
    if value and (
        not value.isascii()
        or not value.isprintable()
        or any(c.isspace() for c in value)
    ):
        raise ValueError("密钥包含无效字符")
    return value


def _check(path: Path, *, folder=False):
    info = path.lstat()
    expected = stat.S_ISDIR if folder else stat.S_ISREG
    if not expected(info.st_mode) or (not folder and info.st_nlink != 1):
        raise ValueError("密钥文件和目录必须使用本机普通路径，不能使用链接")
    if os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise ValueError("密钥目录仅限当前用户访问，请将目录权限设为 700、文件设为 600")


def read_keys(path, models):
    """Restore only the matching role and API endpoint. Never trust an edited URL."""
    try:
        _check(path.parent, folder=True)
        _check(path)
    except FileNotFoundError:
        return {}
    try:
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError
        records = data["roles"]
        if not isinstance(records, dict):
            raise ValueError
        keys = {}
        for role, cfg in models.items():
            if role not in records or cfg["provider"] == "ollama":
                continue
            saved = records[role]
            if saved["provider"] == cfg["provider"] and saved["base_url"] == cfg.get(
                "base_url"
            ):
                key = validated_key(saved["key"])
                if not key:
                    raise ValueError
                keys[role] = key
        return keys
    except (KeyError, ValueError, TypeError):
        raise ValueError("无法读取面板密钥文件，请检查文件格式") from None


def save_keys(path, models, keys):
    """Store form entries only. Never copy process credentials on normal saves."""
    if not keys and not path.parent.exists():
        return
    path.parent.mkdir(mode=0o700, exist_ok=True)
    _check(path.parent, folder=True)
    try:
        _check(path)
    except FileNotFoundError:
        pass
    if not keys:
        path.unlink(missing_ok=True)
        return
    records = {
        role: {
            "provider": models[role]["provider"],
            "base_url": models[role].get("base_url"),
            "key": validated_key(key),
        }
        for role, key in keys.items()
    }
    # The temporary file is private from creation, even with a permissive umask.
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp:
            json.dump({"version": 1, "roles": records}, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
