"""校验 knowledge/label_map.json 的结构完整性。

用法（在项目根目录执行）：
    python knowledge/validate_label_map.py
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
p = ROOT / "knowledge" / "label_map.json"
d = json.load(open(p, encoding="utf-8"))
cls = d["classes"]
n = len(cls)

# 1) 类别数与声明一致，id 从 0 连续
assert d["num_classes"] == n, f"num_classes={d['num_classes']} 与实际 {n} 类不符"
assert [c["id"] for c in cls] == list(range(n)), "id 必须连续从 0 开始且不重排"

# 2) key / cn_name 无重复，key 全小写 ASCII 无空格（会成为目录名）
assert len({c["key"] for c in cls}) == n, "key 有重复"
assert len({c["cn_name"] for c in cls}) == n, "中文名有重复"
for c in cls:
    k = c["key"]
    assert k.isascii() and k.islower() and " " not in k, f"key 不合规: {k}"

# 3) 必填字段齐全且非空
required = ["id", "key", "cn_name", "family", "scientific_name", "model_role"]
for c in cls:
    for f in required:
        assert c.get(f) not in (None, ""), f"{c.get('key')} 缺字段 {f}"

# 4) 易混分组的 key 必须都在类别表里
keys = {c["key"] for c in cls}
for g in d.get("confusable_groups", []):
    for k in g["keys"]:
        assert k in keys, f"confusable_groups 引用了不存在的 key: {k}"

print("OK  classes=%d  img_size=%s" % (n, d["img_size"]))
for c in cls:
    print("  %2d  %-10s %-4s %s" % (c["id"], c["key"], c["cn_name"], c["family"]))
