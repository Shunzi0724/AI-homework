"""智农识禾 —— 农作物图像识别与播种栽培科普系统 (Streamlit 主程序, 成员 C)."""
from __future__ import annotations

import datetime
import html
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import streamlit as st
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for p in (str(PROJECT_ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

KNOWLEDGE_PATH = PROJECT_ROOT / "knowledge" / "crop_knowledge.json"
LABEL_MAP_PATH = PROJECT_ROOT / "knowledge" / "label_map.json"
DEFAULT_CKPT_PATH = PROJECT_ROOT / "model" / "best_model.pth"
SAMPLES_DIR = PROJECT_ROOT / "assets" / "samples"

import mock_predict  # noqa: E402

try:
    from model import predict as real_predict_mod  # noqa: E402
except Exception:
    real_predict_mod = None

BUILTIN_SAMPLE_URLS = [
    ("rice", "水稻", "https://inaturalist-open-data.s3.amazonaws.com/photos/771147500/medium.jpg"),
    ("corn", "玉米", "https://static.inaturalist.org/photos/772869652/medium.jpg"),
    ("tomato", "番茄", "https://inaturalist-open-data.s3.amazonaws.com/photos/773574777/medium.jpg"),
    ("sunflower", "向日葵", "https://inaturalist-open-data.s3.amazonaws.com/photos/774196852/medium.jpg"),
    ("peanut", "花生", "https://inaturalist-open-data.s3.amazonaws.com/photos/768253101/medium.jpg"),
]

SEASON_KEYWORDS = {
    "春季": ["春播", "春种", "春麦", "春油菜", "2–3 月", "3–4 月", "4–5 月", "4 月", "1–2 月"],
    "夏季": ["夏播", "6 月", "6–7 月"],
    "秋季": ["秋播", "冬小麦", "冬油菜", "8–9 月", "9–10 月", "9–11 月", "10–11 月"],
    "冬季": ["冬种", "越冬", "10–11 月", "12–1 月"],
}

st.set_page_config(page_title="智农识禾 · 农作物识别与播种科普", page_icon="🌾", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background-color: #F6F9F5; }
    .hero { background: linear-gradient(135deg, #1B4332, #2D6A4F 65%, #40916C); color:#fff; padding:1.25rem 1.5rem; border-radius:16px; margin-bottom:1rem; }
    .hero h1 { margin:0 0 .3rem; font-size:1.6rem; color:#fff; }
    .hero p { margin:0; font-size:.92rem; color:#E6F4EC; }
    .card { background:#fff; border:1px solid #DCE7DD; border-radius:14px; padding:1.1rem 1.25rem; margin-bottom:.9rem; box-shadow:0 2px 8px rgba(27,67,50,.05); }
    .pill { display:inline-block; background:#EDF6F0; color:#1B4332; border:1px solid #C7E3D1; border-radius:999px; padding:.25rem .75rem; font-size:.84rem; font-weight:600; margin-right:.45rem; margin-top:.4rem; }
    .bar-row { margin:.55rem 0; }
    .bar-head { display:flex; justify-content:space-between; font-size:.9rem; font-weight:600; margin-bottom:.2rem; }
    .bar-track { width:100%; height:12px; background:#E8EFEA; border-radius:999px; overflow:hidden; }
    .bar-fill { height:100%; background:linear-gradient(90deg,#2D6A4F,#52B788); border-radius:999px; }
    .bar-fill.sub { background:linear-gradient(90deg,#74C69D,#95D5B2); }
    .warn-box { background:#FFFBEB; border:1.5px solid #F59E0B; border-left:6px solid #D97706; border-radius:12px; padding:.95rem 1.1rem; color:#78350F; margin-bottom:.8rem; }
    .kb-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:.8rem; margin:.6rem 0 .8rem; }
    .kb-card { background:#fff; border:1px solid #DCE7DD; border-top:4px solid #40916C; border-radius:12px; padding:.85rem .95rem; }
    .kb-t { font-size:.86rem; font-weight:700; color:#2D6A4F; margin-bottom:.3rem; }
    .kb-b { font-size:.9rem; color:#24302A; line-height:1.55; }
    .fun-box { background:#EDF7F1; border:1px solid #B7DEC7; border-radius:12px; padding:.85rem 1rem; color:#1B4332; font-size:.92rem; line-height:1.55; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_kb() -> Dict[str, Dict[str, Any]]:
    if not KNOWLEDGE_PATH.exists():
        return {}
    raw = json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if not k.startswith("_") and isinstance(v, dict)}


@st.cache_data(show_spinner=False)
def load_label_meta() -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    if not LABEL_MAP_PATH.exists():
        return {}, []
    raw = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))
    if isinstance(raw.get("classes"), list):
        cls_map = {item["key"]: item for item in raw["classes"]}
        return cls_map, raw.get("confusable_groups", [])
    return {k: {"key": k, "cn_name": v} for k, v in raw.items()}, []


@st.cache_data(show_spinner=False)
def fetch_sample_bytes(url: str) -> Optional[bytes]:
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "CropAI-StreamlitDemo/1.0"})
        if r.status_code == 200:
            return r.content
    except Exception:
        return None
    return None


def get_season(month: int) -> str:
    if month in (3, 4, 5):
        return "春季"
    if month in (6, 7, 8):
        return "夏季"
    if month in (9, 10, 11):
        return "秋季"
    return "冬季"


def run_predict(
    img: Image.Image,
    source_name: str,
    use_mock: bool,
    threshold: float,
    ckpt_path: Optional[Path],
) -> Tuple[Dict[str, Any], str]:
    with tempfile.NamedTemporaryFile(prefix=f"{Path(source_name).stem}_", suffix=".jpg", delete=False) as f:
        tmp_path = Path(f.name)
        img.convert("RGB").save(tmp_path, format="JPEG", quality=92)
    try:
        if not use_mock and real_predict_mod is not None and ckpt_path and ckpt_path.is_file():
            res = real_predict_mod.predict(str(tmp_path), checkpoint_path=str(ckpt_path))
            backend = "MobileNetV2 真实模型 (best_model.pth)"
        else:
            res = mock_predict.predict(str(tmp_path), threshold=threshold)
            backend = "Mock 模拟引擎"
    finally:
        tmp_path.unlink(missing_ok=True)
    res["is_confident"] = float(res.get("confidence", 0.0)) >= threshold
    return res, backend


def render_top3(top3: List[Dict[str, Any]]) -> str:
    medals = ["🥇", "🥈", "🥉"]
    rows = []
    for i, item in enumerate(top3[:3]):
        pct = max(0.0, min(100.0, float(item.get("prob", 0.0)) * 100.0))
        cn = html.escape(str(item.get("cn_name", item.get("key", ""))))
        key = html.escape(str(item.get("key", "")))
        cls = "bar-fill" if i == 0 else "bar-fill sub"
        rows.append(
            f'<div class="bar-row"><div class="bar-head"><span>{medals[i]} {cn} '
            f'<span style="color:#6B7280;font-weight:400;">({key})</span></span>'
            f'<span>{pct:.2f}%</span></div><div class="bar-track">'
            f'<div class="{cls}" style="width:{pct:.2f}%"></div></div></div>'
        )
    return "".join(rows)


kb = load_kb()
cls_meta, confusable_groups = load_label_meta()

st.markdown(
    """
    <div class="hero">
      <h1>🌾 智农识禾 · 农作物图像识别与播种科普系统</h1>
      <p>7 科 15 类农作物实时识别 · 关联农学播种与栽培科普知识库 · 支持手机拍照与电脑端一键体验</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# 侧边栏：支持自动检测仓库权重，也支持临时上传 best_model.pth
active_ckpt: Optional[Path] = DEFAULT_CKPT_PATH if DEFAULT_CKPT_PATH.is_file() else None
with st.sidebar:
    st.header("⚙️ 系统设置")
    if active_ckpt is None:
        up_ckpt = st.file_uploader("上传模型权重 best_model.pth（可选）", type=["pth", "pt"])
        if up_ckpt is not None:
            saved_ckpt = Path(tempfile.gettempdir()) / "uploaded_best_model.pth"
            saved_ckpt.write_bytes(up_ckpt.getvalue())
            active_ckpt = saved_ckpt

    real_ready = real_predict_mod is not None and active_ckpt is not None
    use_mock = st.toggle("使用 Mock 演示模式", value=not real_ready)
    if real_ready and not use_mock:
        st.success("已接入真实模型：`model/best_model.pth`")
    else:
        st.info("当前运行 Mock 演示模式（将 `best_model.pth` 放入仓库 `model/` 目录或在上方上传即可自动切换真实模型）")

    thresh_pct = st.slider("低置信度兜底阈值 (%)", 30, 80, 50, 5)
    threshold = thresh_pct / 100.0
    st.caption(f"科普库已加载：{len(kb)} 类农作物")
    if cls_meta:
        st.caption("支持类别：" + " · ".join(v["cn_name"] for v in cls_meta.values()))

tab1, tab2 = st.tabs(["🔍 作物图像识别与科普", "🗓️ 按当前季节查看推荐播种作物"])

with tab1:
    c1, c2 = st.columns([1.0, 1.25], gap="large")
    with c1:
        st.subheader("1. 上传图片 / 拍照 / 示例图")
        mode = st.radio("输入方式", ["上传图片 / 示例图", "手机或电脑拍照"], horizontal=True, label_visibility="collapsed")
        img_obj: Optional[Image.Image] = None
        src_name = "upload.jpg"

        if mode == "手机或电脑拍照":
            cam = st.camera_input("拍摄农作物照片")
            if cam is not None:
                img_obj = Image.open(cam).convert("RGB")
                src_name = "camera.jpg"
        else:
            up = st.file_uploader("拖拽或点击上传作物照片 (JPG/PNG/WEBP)", type=["jpg", "jpeg", "png", "webp"])
            if up is not None:
                img_obj = Image.open(up).convert("RGB")
                src_name = up.name
                st.session_state["sample_choice"] = None

            st.markdown("**或点击一键试跑内置示例图（答辩演示推荐）：**")
            bcols = st.columns(len(BUILTIN_SAMPLE_URLS))
            for i, (skey, scn, surl) in enumerate(BUILTIN_SAMPLE_URLS):
                if bcols[i].button(f"🌿 {scn}", key=f"s_{skey}", use_container_width=True):
                    st.session_state["sample_choice"] = (skey, scn, surl)

            if img_obj is None and st.session_state.get("sample_choice"):
                skey, scn, surl = st.session_state["sample_choice"]
                local_sp = SAMPLES_DIR / f"sample_{skey}.jpg"
                if local_sp.is_file():
                    img_obj = Image.open(local_sp).convert("RGB")
                else:
                    raw_b = fetch_sample_bytes(surl)
                    if raw_b:
                        img_obj = Image.open(io.BytesIO(raw_b)).convert("RGB")
                src_name = f"sample_{skey}.jpg"

        if img_obj is not None:
            st.image(img_obj, caption=f"待识别图像：{src_name}", use_container_width=True)
        else:
            st.info("👆 上传一张农作物图片，或直接点击上方任意示例图开始体验。")

    with c2:
        st.subheader("2. 识别结果与 Top-3 概率分布")
        result = None
        if img_obj is None:
            st.markdown('<div class="card">等待输入图像…… 识别后将展示 Top-1 作物、置信度、Top-3 概率横向柱状图、推理耗时 (ms) 与播种栽培科普卡片。</div>', unsafe_allow_html=True)
        else:
            with st.spinner("正在执行推理..."):
                result, backend = run_predict(img_obj, src_name, use_mock, threshold, active_ckpt)
            conf_pct = float(result["confidence"]) * 100.0
            ms = float(result["inference_time_ms"])
            if not result["is_confident"]:
                st.markdown(
                    f'<div class="warn-box"><strong>⚠️ 可能非目标农作物或画面过暗，请重新拍摄</strong><br/>'
                    f'当前最高置信度仅 <b>{conf_pct:.2f}%</b>（低于阈值 {thresh_pct}%），建议在自然光下近距离拍摄作物叶片、花序或果实。</div>',
                    unsafe_allow_html=True,
                )
                with st.expander("查看低置信度 Top-3 参考"):
                    st.markdown(render_top3(result["top3"]), unsafe_allow_html=True)
                    st.caption(f"耗时：{ms:.1f} ms · 引擎：{backend}")
            else:
                top1_key = result["top1_key"]
                info = kb.get(top1_key, {})
                sci = html.escape(str(info.get("scientific_name", "")))
                st.markdown(
                    f'<div class="card"><h3 style="margin:0;color:#1B4332;">✅ {html.escape(result["top1_cn"])} '
                    f'<span style="font-size:.95rem;color:#5B6B61;font-weight:500;">({html.escape(top1_key)})</span></h3>'
                    f'<div style="font-size:.86rem;color:#5B6B61;margin-top:.2rem;">{sci}</div>'
                    f'<div><span class="pill">🎯 置信度：{conf_pct:.2f}%</span>'
                    f'<span class="pill">⚡ 单次推理耗时：{ms:.1f} ms</span>'
                    f'<span class="pill">🧠 {html.escape(backend)}</span></div>'
                    f'<div style="margin-top:.85rem;">{render_top3(result["top3"])}</div></div>',
                    unsafe_allow_html=True,
                )

    if img_obj is not None and result and result.get("is_confident"):
        top1_key = result["top1_key"]
        info = kb.get(top1_key)
        if info:
            st.markdown(f"### 🌱 {info['cn_name']} · 播种与栽培科普卡片")
            role = cls_meta.get(top1_key, {}).get("model_role")
            if role:
                st.caption(f"农学定位：{role}")
            st.markdown(
                f"""
                <div class="kb-grid">
                  <div class="kb-card"><div class="kb-t">📅 适宜播种季节与温湿度</div><div class="kb-b">{html.escape(info['sowing_season'])}</div></div>
                  <div class="kb-card"><div class="kb-t">🪴 土壤与整地要求</div><div class="kb-b">{html.escape(info['soil_requirement'])}</div></div>
                  <div class="kb-card"><div class="kb-t">📏 播深与株行距规范</div><div class="kb-b">{html.escape(info['sowing_method'])}</div></div>
                  <div class="kb-card"><div class="kb-t">💧 水肥管理与日常养护</div><div class="kb-b">{html.escape(info['care_tips'])}</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("🛡️ 常见病虫害提醒与绿色防控", expanded=True):
                st.write(info["common_pests"])
            for grp in confusable_groups:
                if top1_key in grp.get("keys", []):
                    peers = "、".join(cls_meta.get(k, {}).get("cn_name", k) for k in grp["keys"])
                    st.caption(f"🔎 近缘易混提示（{grp['group']}：{peers}）：{grp['reason']}")
                    break
            st.markdown(f'<div class="fun-box"><strong>💡 趣味农学小知识：</strong>{html.escape(info["fun_fact"])}</div>', unsafe_allow_html=True)

with tab2:
    month = datetime.date.today().month
    cur_season = get_season(month)
    st.subheader(f"🗓️ 按当前季节查看推荐播种作物（当前 {month} 月 · {cur_season}）")
    seasons = ["春季", "夏季", "秋季", "冬季"]
    sel = st.radio("切换季节浏览", seasons, index=seasons.index(cur_season), horizontal=True)
    kws = SEASON_KEYWORDS[sel]
    matched = [(k, v) for k, v in kb.items() if any(w in v.get("sowing_season", "") for w in kws)]
    st.markdown(f"**{sel}适宜播种 / 育苗越冬作物（共 {len(matched)} 种）：**")
    cols = st.columns(3, gap="medium")
    for idx, (k, v) in enumerate(matched):
        with cols[idx % 3]:
            st.markdown(
                f'<div class="card"><strong style="font-size:1.05rem;color:#1B4332;">🌱 {html.escape(v["cn_name"])}</strong> '
                f'<span style="color:#5B6B61;font-size:.82rem;">({html.escape(k)})</span><br/>'
                f'<span style="font-size:.8rem;color:#5B6B61;">{html.escape(v["scientific_name"])}</span>'
                f'<p style="font-size:.88rem;margin:.45rem 0 0;line-height:1.5;">{html.escape(v["sowing_season"])}</p></div>',
                unsafe_allow_html=True,
            )
            with st.expander(f"查看 {v['cn_name']} 播深与养护要点"):
                st.markdown(f"- **土壤**：{v['soil_requirement']}\n- **播深株距**：{v['sowing_method']}\n- **养护**：{v['care_tips']}\n- **病虫害**：{v['common_pests']}\n- **小知识**：{v['fun_fact']}")
