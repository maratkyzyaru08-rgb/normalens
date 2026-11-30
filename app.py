"""NormaLens: архитектура студенттеріне арналған норма тексергіш.
Python сан салыстыруын жасайды, ЖИ (Gemini) тек білім базасы бойынша түсіндіреді."""
import os
import json
from datetime import date

import pandas as pd
import streamlit as st
from fpdf import FPDF
from google import genai
from google.genai import types

st.set_page_config(page_title="NormaLens", page_icon="📐", layout="centered")

MODEL_NAME = "gemini-2.5-flash"  # қажет болса өзгертіңіз
LOCAL_KB = os.path.join(os.path.dirname(__file__), "norms.csv")

SYSTEM_PROMPT = """Сен ҚР құрылыс нормалары бойынша көмекші жүйесің (NormaLens).
Ережелер:
1. Тек төменде берілген білім базасының тармақтарына сүйен. Өз жадыңнан норма, сан немесе тармақ нөмірін қоспа.
2. Әр қорытындыда норма атауын, тармақ нөмірін және құжат редакциясын көрсет.
3. Сан есебін өзің жасама: «сәйкес / сәйкес емес» нәтижесі дайын берілген, соны қолдан.
4. Жауапты қарапайым қазақ тілінде, қысқа жаз.
5. Сәйкес емес параметр болса, қалай түзетуге болатынын нақты ұсын (мысалы, ені қанша болуы керек).
6. Сұрақтың жауабы білім базасында жоқ болса, тек «білім базасында жоқ» деп жауап бер.
7. Базада тармақ нөмірі «ТОЛТЫРЫҢЫЗ» деп тұрса, нөмір әлі расталмағанын ескерт."""

REQUIRED_COLS = ["param_id", "object_type", "parameter", "unit", "comparator",
                 "limit", "requirement", "norm_name", "clause", "edition"]


@st.cache_data(ttl=600, show_spinner="Білім базасы жүктелуде...")
def load_kb() -> tuple[pd.DataFrame, str]:
    """Алдымен Google Sheets, болмаса norms.csv."""
    url = st.secrets.get("SHEET_CSV_URL", "") if hasattr(st, "secrets") else ""
    source = "norms.csv (жергілікті)"
    try:
        if url:
            df = pd.read_csv(url)
            source = "Google Sheets"
        else:
            df = pd.read_csv(LOCAL_KB)
    except Exception:
        df = pd.read_csv(LOCAL_KB)
        source = "norms.csv (Google Sheets ашылмады)"
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        st.error(f"Кестеде бағандар жетіспейді: {missing}")
        st.stop()
    df["limit"] = pd.to_numeric(df["limit"], errors="coerce")
    return df.dropna(subset=["limit"]), source


def get_client():
    key = st.secrets.get("GEMINI_API_KEY", None) or os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    return genai.Client(api_key=key)


def check_values(rows: pd.DataFrame, values: dict) -> list[dict]:
    """Сан салыстыру: тек Python."""
    results = []
    for _, r in rows.iterrows():
        val = values.get(r["param_id"])
        if val is None:
            continue
        ok = val >= r["limit"] if r["comparator"].strip() == ">=" else val <= r["limit"]
        results.append({
            "parameter": r["parameter"], "unit": r["unit"],
            "your_value": round(float(val), 3), "comparator": r["comparator"],
            "limit": float(r["limit"]), "status": "сәйкес" if ok else "сәйкес емес",
            "requirement": r["requirement"], "norm_name": r["norm_name"],
            "clause": r["clause"], "edition": r["edition"],
        })
    return results


def ask_ai(client, user_text: str, kb_rows: pd.DataFrame, results: list[dict] | None = None) -> str:
    kb_json = kb_rows[REQUIRED_COLS].to_json(orient="records", force_ascii=False)
    parts = [f"БІЛІМ БАЗАСЫ (JSON):\n{kb_json}"]
    if results:
        parts.append("ТЕКСЕРУ НӘТИЖЕСІ (Python есептеген):\n" + json.dumps(results, ensure_ascii=False))
    parts.append(f"ТАПСЫРМА / СҰРАҚ:\n{user_text}")
    try:
        resp = client.models.generate_content(
            model=MODEL_NAME,
            contents="\n\n".join(parts),
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.2),
        )
        return resp.text or "Жауап келмеді."
    except Exception as e:
        return f"ЖИ қатесі: {e}"


def find_font() -> str | None:
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              os.path.join(os.path.dirname(__file__), "DejaVuSans.ttf"),
              "C:/Windows/Fonts/arial.ttf"]:
        if os.path.exists(p):
            return p
    return None


def build_pdf(obj: str, results: list[dict], explanation: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    font = find_font()
    if font:
        pdf.add_font("U", "", font)
        pdf.set_font("U", size=11)
    else:
        pdf.set_font("Helvetica", size=11)
    w = pdf.epw

    def line(txt, size=11):
        pdf.set_font(pdf.font_family, size=size)
        pdf.multi_cell(w, 6, txt, new_x="LMARGIN", new_y="NEXT")

    line("NormaLens: норма сәйкестігі есебі", 16)
    line(f"Күні: {date.today():%d.%m.%Y}    Нысан түрі: {obj}")
    pdf.ln(3)
    for r in results:
        line(f"{r['parameter']}: {r['status'].upper()}", 12)
        line(f"  Сіздің мәніңіз: {r['your_value']} {r['unit']}; талап: {r['comparator']} {r['limit']} {r['unit']}")
        line(f"  {r['norm_name']}, тармақ {r['clause']}, редакция: {r['edition']}")
        pdf.ln(1)
    pdf.ln(2)
    line("ЖИ түсіндірмесі", 13)
    line(explanation)
    pdf.ln(3)
    line("Ескерту: есеп оқу мақсатында жасалған. Нормалардың ресми мәтінімен тексеріңіз.", 9)
    return bytes(pdf.output())


# ---------------- ИНТЕРФЕЙС ----------------
st.title("📐 NormaLens")
st.caption("Жобалық өлшемдерді ҚР нормаларымен салыстыру көмекшісі")

kb, source = load_kb()
client = get_client()
st.sidebar.markdown(f"**Білім базасы:** {source}  \n**Тармақ саны:** {len(kb)}")
if client is None:
    st.sidebar.warning("GEMINI_API_KEY табылмады: ЖИ түсіндірмесі өшірулі.")

obj = st.selectbox("1. Нысан түрін таңдаңыз", sorted(kb["object_type"].unique()))
rows = kb[kb["object_type"] == obj]

st.subheader("2. Өлшемдерді енгізіңіз")
values: dict = {}
for _, r in rows.iterrows():
    pid = r["param_id"]
    if pid == "window_ratio":
        c1, c2 = st.columns(2)
        win = c1.number_input("Терезе ауданы, м²", min_value=0.0, value=0.0, step=0.1, key=f"w_{obj}")
        floor = c2.number_input("Еден ауданы, м²", min_value=0.0, value=0.0, step=0.1, key=f"f_{obj}")
        if floor > 0:
            values[pid] = win / floor
    else:
        v = st.number_input(f"{r['parameter']}, {r['unit']}", min_value=0.0, value=0.0,
                            step=0.05, format="%.2f", key=f"{pid}_{obj}")
        if v > 0:
            values[pid] = v

if st.button("✅ Тексеру", type="primary"):
    if not values:
        st.warning("Кемінде бір өлшем енгізіңіз.")
    else:
        results = check_values(rows, values)
        explanation = "ЖИ өшірулі (API кілті жоқ)."
        if client:
            with st.spinner("ЖИ түсіндірмесін дайындап жатыр..."):
                explanation = ask_ai(
                    client,
                    "Әр параметр бойынша қорытынды жаз: тармақ, талап, пайдаланушы мәні, түзету жолы.",
                    rows, results)
        st.session_state.update(results=results, explanation=explanation, obj=obj)

if st.session_state.get("results") and st.session_state.get("obj") == obj:
    results = st.session_state["results"]
    st.subheader("3. Нәтиже")
    table = pd.DataFrame([{
        "Параметр": r["parameter"],
        "Сіздің мән": f"{r['your_value']} {r['unit']}",
        "Талап": f"{r['comparator']} {r['limit']} {r['unit']}",
        "Нәтиже": ("✅ " if r["status"] == "сәйкес" else "❌ ") + r["status"],
        "Тармақ": r["clause"],
    } for r in results])
    st.dataframe(table, use_container_width=True, hide_index=True)

    st.subheader("4. ЖИ түсіндірмесі")
    st.write(st.session_state["explanation"])

    try:
        pdf_bytes = build_pdf(obj, results, st.session_state["explanation"])
        st.download_button("📄 PDF-есепті жүктеу", pdf_bytes,
                           file_name="normalens_report.pdf", mime="application/pdf")
    except Exception as e:
        st.error(f"PDF жасау қатесі: {e}")

st.divider()
st.subheader("Нормаға қатысты сұрақ қою")
q = st.text_input("Мысалы: Баспалдақ ені қанша болуы керек?")
if q:
    if client is None:
        st.info("ЖИ үшін GEMINI_API_KEY қажет.")
    else:
        with st.spinner("Жауап дайындалуда..."):
            st.write(ask_ai(client, q, kb))
