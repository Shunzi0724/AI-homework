# -*- coding: utf-8 -*-
"""
正式数据集下载脚本 —— 成员A（ROUTE B：iNaturalist 官方 API）

数据来源：iNaturalist 研究级观察照片（与 iNatAg 同源，iNatAg 就是从 iNaturalist 筛出来的）
许可：照片为各观察者上传，多数为 CC BY-NC；仅用于课程作业（非商业），
      PPT 第 2 部分需注明来源与许可。

两种模式
--------
1) 先核对数量（不下载，只要 10 秒）：
       python scripts/fetch_dataset.py --check

2) 正式下载（支持断点续传、多线程并发）：
       python scripts/fetch_dataset.py
       python scripts/fetch_dataset.py --workers 8 --size medium

常用参数
--------
    --per-class 200        每类目标张数
    --only rice,pea        只处理指定类别
    --check                只核对数量，不下载
    --workers 6            并发下载线程数（默认 6，网络差可降到 3）
    --size large           图片尺寸：large(~1024px) / medium(~500px)
    --dry-run              走完流程但不真正保存图片

依赖：requests（已装）
"""

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    import requests
except ImportError:
    print("[FATAL] requests not found. Run: python -m pip install requests")
    sys.exit(1)

API = "https://api.inaturalist.org/v1"
UA = {"User-Agent": "crop-ai-coursework/1.0 (student project, non-commercial)"}
TIMEOUT = 30
PER_PAGE = 200          # iNat API 单页上限
SLEEP_BETWEEN = 0.35    # 每次「列表请求」之间的间隔，避免打爆 API
MIN_BYTES = 8000        # 小于这个字节的图视为无效

# ---------- 路径 ----------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LABEL_MAP = ROOT / "knowledge" / "label_map.json"
RAW_DIR = ROOT / "data" / "raw"
REPORT = ROOT / "reports" / "data_sources.md"


def load_classes():
    if not LABEL_MAP.exists():
        sys.exit("[FATAL] 找不到 %s，请在项目根目录运行本脚本" % LABEL_MAP)
    d = json.load(open(LABEL_MAP, encoding="utf-8"))
    return d["classes"]


def latin_binomial(scientific_name):
    """把 'Sorghum bicolor (L.) Moench' 这类带命名人的学名，只留属名+种加词。"""
    s = re.sub(r"[（(].*?[)）]", " ", scientific_name)
    s = re.sub(r"[^A-Za-z\s]", " ", s)
    parts = [p for p in s.split() if p]
    return " ".join(parts[:2])


def get(url, params=None, tries=3):
    """带重试的 GET。429/5xx 时指数退避。"""
    delay = 2.0
    last = None
    for _ in range(tries):
        try:
            r = requests.get(url, params=params, timeout=TIMEOUT, headers=UA)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                last = "HTTP %d" % r.status_code
                time.sleep(delay)
                delay *= 2
                continue
            return r
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, e)
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(last or "unknown error")


def lookup_taxon(sci_name):
    """学名 -> (taxon_id, 匹配到的标准学名)。失败返回 (None, None)。"""
    binom = latin_binomial(sci_name)
    r = get(API + "/taxa", {"q": binom, "rank": "species"})
    if r.status_code != 200:
        return None, None
    res = (r.json() or {}).get("results") or []
    if not res:
        return None, None
    for t in res:
        if (t.get("name") or "").lower() == binom.lower():
            return t.get("id"), t.get("name")
    exact = [t for t in res if (t.get("name") or "").lower().startswith(binom.lower() + " ")]
    pick = exact[0] if exact else res[0]
    return pick.get("id"), pick.get("name")


def count_observations(taxon_id):
    """该物种「研究级 + 带照片」的观察总数。"""
    r = get(API + "/observations", {
        "taxon_id": taxon_id,
        "quality_grade": "research",
        "photos": "true",
        "per_page": 1,
        "page": 1,
    })
    if r.status_code != 200:
        return None
    return (r.json() or {}).get("total_results")


def photo_url(obs, size="large"):
    """取观察的第一张照片，把 square(75px) 换成指定尺寸。"""
    photos = obs.get("photos") or []
    if not photos:
        return None
    u = photos[0].get("url") or ""
    if not u:
        return None
    return u.replace("/square.", "/%s." % size).replace("/square/", "/%s/" % size)


def download_one(url, dst):
    """下载单张图，成功返回 True。失败重试 1 次。"""
    for _ in range(2):
        try:
            r = requests.get(url, timeout=TIMEOUT, headers=UA)
            if r.status_code == 200 and len(r.content) >= MIN_BYTES:
                dst.write_bytes(r.content)
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


# ------------------------------------------------------------------ 核对模式
def run_check(classes):
    print("=" * 72)
    print("数量核对模式（不下载）")
    print("=" * 72)
    rows = []
    for c in classes:
        key, cn, sci = c["key"], c["cn_name"], c["scientific_name"]
        try:
            tid, matched = lookup_taxon(sci)
            if not tid:
                print("  %-10s %-4s  未找到物种 (%s)" % (key, cn, latin_binomial(sci)))
                rows.append((key, cn, sci, "-", "-", "未找到"))
                continue
            total = count_observations(tid)
            flag = "OK" if (total or 0) >= 200 else ("偏少" if (total or 0) >= 100 else "不足")
            print("  %-10s %-4s  taxon_id=%-10s 可用=%-6s %s"
                  % (key, cn, tid, total, flag))
            rows.append((key, cn, sci, tid, total, flag))
            time.sleep(SLEEP_BETWEEN)
        except Exception as e:
            print("  %-10s %-4s  ERROR %s" % (key, cn, type(e).__name__))
            rows.append((key, cn, sci, "-", "-", "出错"))

    save_report(rows)
    print("\n结论：")
    bad = [r for r in rows if r[5] in ("偏少", "不足", "未找到", "出错")]
    if not bad:
        print("  15 类全部 >= 200 张，可以全量下载，不需要替换预案。")
    else:
        print("  以下类别需要处理（按预案替换或提高配额）：")
        for r in bad:
            print("    - %s(%s)  可用=%s  %s" % (r[0], r[1], r[4], r[5]))


def save_report(rows):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("# 数据来源记录\n\n")
        f.write("- 来源：iNaturalist 官方 API（研究级观察照片）\n")
        f.write("- 说明：iNatAg 数据集本身即由 iNaturalist 筛选而来，二者同源\n")
        f.write("- 许可：照片版权归各观察者，多数为 CC BY-NC，仅用于课程作业（非商业）\n")
        f.write("- 采集时间：%s\n\n" % time.strftime("%Y-%m-%d %H:%M"))
        f.write("| 类别 | 中文 | 学名 | taxon_id | 计划 | 实际 | 状态 |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for key, cn, sci, tid, total, flag in rows:
            f.write("| %s | %s | %s | %s | 200 | %s | %s |\n"
                    % (key, cn, sci, tid, total, flag))
        f.write("\n> 本文件由 scripts/fetch_dataset.py 自动生成，可直接用于 PPT 第 2 部分"
                "「数据来源与版权说明」。\n")
    print("\n[report] %s" % REPORT)


# ------------------------------------------------------------------ 下载模式
def run_download(classes, per_class, only, dry_run, workers, size):
    rows = []
    grand_ok, grand_fail = 0, 0

    for c in classes:
        key, cn, sci = c["key"], c["cn_name"], c["scientific_name"]
        if only and key not in only:
            continue

        dest = RAW_DIR / key
        dest.mkdir(parents=True, exist_ok=True)
        existing = [p for p in dest.glob("*.jpg") if p.stat().st_size >= MIN_BYTES]
        have = len(existing)
        need = per_class - have

        print("=" * 72)
        print("[%s] %s  已有 %d 张，还差 %d 张" % (key, cn, have, need))
        print("=" * 72)

        if need <= 0:
            print("  已达标，跳过")
            rows.append((key, cn, sci, "-", have, "已达标（跳过）"))
            continue

        tid, matched = lookup_taxon(sci)
        if not tid:
            print("  ERROR 未找到物种：%s" % latin_binomial(sci))
            rows.append((key, cn, sci, "-", have, "未找到"))
            grand_fail += 1
            continue
        print("  taxon_id=%s  匹配学名=%s  并发=%d  尺寸=%s"
              % (tid, matched, workers, size))

        ok = 0
        page = 1
        seen = {p.stem for p in existing}

        while have + ok < per_class and page <= 10:
            try:
                r = get(API + "/observations", {
                    "taxon_id": tid,
                    "quality_grade": "research",
                    "photos": "true",
                    "per_page": PER_PAGE,
                    "page": page,
                    "order_by": "votes",
                })
            except Exception as e:
                print("  page %d 请求失败：%s" % (page, type(e).__name__))
                break
            if r.status_code != 200:
                print("  page %d HTTP %d" % (page, r.status_code))
                break
            obs = (r.json() or {}).get("results") or []
            if not obs:
                print("  page %d 没有更多观察了" % page)
                break

            # 先挑出这一页要下的候选，凑够差额即可
            tasks = []
            for o in obs:
                if have + ok + len(tasks) >= per_class:
                    break
                oid = str(o.get("id") or "")
                if not oid or oid in seen:
                    continue
                url = photo_url(o, size)
                if not url:
                    continue
                seen.add(oid)
                tasks.append((oid, url))

            if not tasks:
                page += 1
                time.sleep(SLEEP_BETWEEN)
                continue

            if dry_run:
                ok += len(tasks)
                print("  [dry-run] 本页可选 %d 张" % len(tasks))
                page += 1
                continue

            # 多线程并发下载
            done = 0
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = {
                    ex.submit(download_one, url, dest / ("%s.jpg" % oid)): oid
                    for oid, url in tasks
                }
                for fut in as_completed(futures):
                    if fut.result():
                        ok += 1
                        done += 1
                        if ok % 20 == 0:
                            print("    ... %d / %d" % (have + ok, per_class))
                    else:
                        grand_fail += 1
                        seen.discard(futures[fut])

            page += 1
            time.sleep(SLEEP_BETWEEN)

        total_now = have + ok
        grand_ok += ok
        status = "OK" if total_now >= per_class else ("偏少" if total_now >= 150 else "不足")
        size_mb = round(sum(p.stat().st_size for p in dest.glob("*.jpg")) / 1048576, 1)
        print("  完成：%d 张（本次新增 %d），占用 %.1f MB → %s"
              % (total_now, ok, size_mb, status))
        rows.append((key, cn, sci, tid, total_now, status))

    save_report(rows)
    print("\n" + "=" * 72)
    print("本次新增 %d 张，失败 %d 张" % (grand_ok, grand_fail))
    print("数据目录：%s" % RAW_DIR)
    print("=" * 72)
    print("下一步：python scripts/data_preprocess.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=6, help="并发下载线程数")
    ap.add_argument("--size", choices=["large", "medium"], default="large")
    args = ap.parse_args()

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    classes = load_classes()

    print("项目根目录：%s" % ROOT)
    print("类别数：%d，目标每类 %d 张" % (len(classes), args.per_class))

    if args.check:
        run_check(classes)
    else:
        run_download(classes, args.per_class, only, args.dry_run,
                     max(1, args.workers), args.size)


if __name__ == "__main__":
    main()
