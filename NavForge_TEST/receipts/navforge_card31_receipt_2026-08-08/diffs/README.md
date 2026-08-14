# 卡 31 bug 修复说明

## Bug #1: _norm_room_type 被删除（knob_dsl_semantic.py）

问题：卡片代码的 rooms_of 直接返回 Holodeck 原始房间类型（"bedroom 1"），
导致 verify_on_product 的 counts.get("bedroom", 0) 总是 0 → 所有真房子验收失败。

修复：在 rooms_of 上方加入 _ROOM_NUM 正则和 _norm_room_type 函数。
这是卡 30 bug #1 的回归修复。

## Bug #2: export_house 缺少 room_of 字段（holodeck_export.py）

问题：卡片代码的 export_house return dict 不含 "room_of" 键，
导致 classify_xz 和 _room_center 全部失效（branch_room_types 返回空，
geodesic_by_room 全部 inf）。

修复：在 return dict 中加入 "room_of": room_of（+1 行）。
