# Step 01 · 0.1 已有环境盘点回执

- 时间：2026-08-10
- 状态：**PASS**
- 动作：只盘点，遵守“已有环境别重建”要求。

## 主机

- 架构：`arm64`
- 系统：macOS 15.2（24C101）

## Conda 环境

| 环境 | Python | 结果 |
|---|---:|---|
| `base` | 3.12.13 | 存在 |
| `sagenav-mac` | 3.9.23 | 存在 |
| `navforge-infinigen-mac` | 3.11.15 | 存在 |
| `navforge-spear-mac` | 3.11.15 | 存在 |
| `spear-env` | 已安装 | 存在 |

`SAGE/` 本体存在于仓库内；后续自测使用绝对路径
`/Users/zxshen/Documents/Unreal_controller/navforge/SAGE` 作为 `SAGE_ROOT`。

## 注意事项

沙箱内 `conda info` 读取部分 `sysctl` 项时出现权限警告，但环境列表与解释器均可读取，
不构成本步骤阻塞。

