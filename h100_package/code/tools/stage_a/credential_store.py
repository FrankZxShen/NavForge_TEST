#!/usr/bin/env python3
"""API 凭据库 —— 读 / 写 / 换 key，按 provider 增删替换。

文件位置：`<项目根>/credentials.json`（在 code/ 之外，避开日志 `grep 'sk-'`）。
红线 1 已由 PI 解除（卡 30）；明文存放，责任在持有方：
  - chmod 600
  - 不进日志、不进提交

格式：
    { "providers": {
        "deepseek":  {"api_key": "...", "env_var": "DEEPSEEK_API_KEY"},
        "anthropic": {"api_key": "...", "env_var": "ANTHROPIC_API_KEY"},
        ...
      } }

用法（szxnzero，code/ 目录）：
    python -m tools.stage_a.credential_store --set deepseek        # 交互式输入（getpass，不回显）
    python -m tools.stage_a.credential_store --set deepseek --key <值>   # 显式给值
    python -m tools.stage_a.credential_store --get deepseek         # 打印 key（仅当不为占位符）
    python -m tools.stage_a.credential_store --list                 # 列出已配置的 provider
"""

from __future__ import annotations

import argparse
import json
import getpass
import os
import sys

PLACEHOLDER = "__PASTE_KEY_HERE__"

CRED_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "credentials.json")
CRED_PATH = os.path.normpath(CRED_PATH)


def _load() -> dict:
    if os.path.exists(CRED_PATH):
        with open(CRED_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {"providers": {}}


def _save(d: dict) -> None:
    with open(CRED_PATH, "w", encoding="utf-8") as fh:
        json.dump(d, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.chmod(CRED_PATH, 0o600)


def get_key(provider: str) -> str | None:
    d = _load()
    p = (d.get("providers") or {}).get(provider)
    if not p:
        return None
    v = (p.get("api_key") or "").strip()
    if not v or v == PLACEHOLDER:
        return None
    return v


def set_key(provider: str, value: str, env_var: str | None = None) -> None:
    value = (value or "").strip()
    if not value:
        raise ValueError("空 key")
    d = _load()
    prov = (d.get("providers") or {}).setdefault(provider, {})
    prov["api_key"] = value
    prov["env_var"] = env_var or prov.get("env_var") or provider.upper() + "_API_KEY"
    d.setdefault("providers", {})[provider] = prov
    _save(d)


def list_providers() -> list[str]:
    d = _load()
    return sorted((d.get("providers") or {}).keys())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", dest="set_provider", default="")
    ap.add_argument("--key", default="", help="显式给 key；不给则 getpass 交互输入")
    ap.add_argument("--env-var", default="", help="该 provider 对应的环境变量名")
    ap.add_argument("--get", dest="get_provider", default="")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list:
        for p in list_providers():
            print("%-12s %s" % (p, "已配置" if get_key(p) else "未配置/占位"))
        return 0
    if a.get_provider:
        v = get_key(a.get_provider)
        print(v if v else "")
        return 0
    if a.set_provider:
        if a.key:
            value = a.key
        else:
            value = getpass.getpass("%s API key: " % a.set_provider)
        set_key(a.set_provider, value, a.env_var or None)
        print("saved: %s -> %s" % (a.set_provider, CRED_PATH))
        return 0
    ap.error("需要 --set/--get/--list 之一")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
