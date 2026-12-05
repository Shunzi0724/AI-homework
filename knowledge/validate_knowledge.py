"""校验 knowledge/label_map.json 与 knowledge/crop_knowledge.json 的一致性。

用法（项目根目录）：
    python knowledge/validate_knowledge.py
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LM = ROOT / "knowledge" / "label_map.json"
CK = ROOT / "knowledge" / "crop_knowledge.json"

FIELDS = ["cn_name", "scientific_name", "sowing_season", "soil_requirement",
          "sowing_method", "care_tips", "common_pests", "fun_fact"]

errs = []

if not LM.exists():
    sys.exit("缺少 %s" % LM)
if not CK.exists():
    sys.exit("缺少 %s" % CK)

lm = json.load(open(LM, encoding="utf-8"))
ck = json.load(open(CK, encoding="utf-8"))

lm_keys = [c["key"] for c in lm["classes"]]
ck_keys = [k for k in ck.keys() if not k.startswith("_")]

missing = set(lm_keys) - set(ck_keys)
extra = set(ck_keys) - set(lm_keys)
if missing:
    errs.append("科普库缺少类别: %s" % ", ".join(sorted(missing)))
if extra:
    errs.append("科普库多出未知类别: %s" % ", ".join(sorted(extra)))
if len(ck_keys) != len(lm_keys):
    errs.append("数量不一致: label_map=%d, crop_knowledge=%d"
                % (len(lm_keys), len(ck_keys)))

for k in ck_keys:
    v = ck[k]
    if not isinstance(v, dict):
        errs.append("%s 不是对象" % k)
        continue
    got = set(v.keys())
    lack = set(FIELDS) - got
    more = got - set(FIELDS)
    if lack:
        errs.append("%s 缺字段: %s" % (k, ", ".join(sorted(lack))))
    if more:
        errs.append("%s 多出字段: %s" % (k, ", ".join(sorted(more))))
    for f in FIELDS:
        if f in v and (not isinstance(v[f], str) or not v[f].strip()):
            errs.append("%s 的 %s 为空" % (k, f))

# 与 label_map 的中文名一致性
lm_cn = {c["key"]: c["cn_name"] for c in lm["classes"]}
for k in set(ck_keys) & set(lm_keys):
    if ck[k].get("cn_name") != lm_cn[k]:
        errs.append("%s 中文名不一致: 科普库=%s, label_map=%s"
                    % (k, ck[k].get("cn_name"), lm_cn[k]))

if errs:
    print("校验失败，共 %d 个问题：" % len(errs))
    for e in errs:
        print("  - " + e)
    sys.exit(1)

print("校验通过：%d 类，%d 个字段，名称与 label_map 完全一致"
      % (len(ck_keys), len(FIELDS)))
print("类别：" + ", ".join(ck_keys))
