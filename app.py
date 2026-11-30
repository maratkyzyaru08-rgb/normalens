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
2. Әр қорытындыда нормативтік тармақты (құжат атауы мен тармақ нөмірі) көрсет.
3. Сан есебін өзің жасама: «сәйкес / сәйкес емес» нәтижесі дайын берілген, соны қолдан.
4. Жауапты қарапайым қазақ тілінде, қысқа жаз.
5. Сәйкес емес параметр болса, қалай түзетуге болатынын нақты ұсын (мысалы, ені қанша болуы керек).
6. Сұрақтың жауабы білім базасында жоқ болса, тек «білім базасында жоқ» деп жауап бер.
7. Мин мен Макс бос болса, ол жағынан шектеу жоқ деп есепте."""

REQUIRED_COLS = ["object_type", "parameter", "min", "max", "clause", "requirement"]


def read_table(src) -> pd.DataFrame:
    """CSV-ді төзімді оқу: үтір/нүктелі үтір, BOM, артық бағандар."""
    kwargs = dict(sep=None, engine="python", encoding="utf-8-sig",
                  on_bad_lines="skip", skipinitialspace=True)
    df = pd.read_csv(src, **kwargs)
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    return df


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Қазақша баған атауларын ішкі атауларға келтіру."""
    mapping = {}
    for c in df.columns:
        lc = c.lower()
        if "нысан" in lc: mapping[c] = "object_type"
        elif "параметр" in lc: mapping[c] = "parameter"
        elif "мин" in lc: mapping[c] = "min"
        elif "макс" in lc: mapping[c] = "max"
        elif "норматив" in lc: mapping[c] = "clause"
        elif "талап" in lc: mapping[c] = "requirement"
    df = df.rename(columns=mapping)
    for col in ("min", "max"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ".", regex=False),
                                    errors="coerce")
    return df


@st.cache_data(ttl=600, show_spinner="Білім базасы жүктелуде...")
def load_kb() -> tuple[pd.DataFrame, str]:
    """Алдымен Google Sheets, болмаса norms.csv."""
    url = st.secrets.get("SHEET_CSV_URL", "") if hasattr(st, "secrets") else ""
    source = "norms.csv (жергілікті)"
    df = None
    if url:
        try:
            df = normalize(read_table(url))
            source = "Google Sheets"
            if not set(REQUIRED_COLS).issubset(df.columns):
                df = None
                source = "norms.csv (Sheets бағандары сәйкес емес)"
        except Exception:
            df = None
            source = "norms.csv (Google Sheets ашылмады)"
    if df is None:
        df = normalize(read_table(LOCAL_KB))
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        st.error(f"Кестеде бағандар жетіспейді: {missing}. Табылған: {list(df.columns)}")
        st.stop()
    df = df.dropna(subset=["object_type", "parameter"]).reset_index(drop=True)
    df = df[~(df["min"].isna() & df["max"].isna())].reset_index(drop=True)
    if df.empty:
        st.error("Білім базасында жарамды қатар жоқ.")
        st.stop()
    return df, source


def get_client():
    key = st.secrets.get("GEMINI_API_KEY", None) or os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    return genai.Client(api_key=key)


def check_values(rows: pd.DataFrame, values: dict) -> list[dict]:
    """Сан салыстыру: тек Python."""
    results = []
    for idx, r in rows.iterrows():
        val = values.get(idx)
        if val is None:
            continue
        lo = None if pd.isna(r["min"]) else float(r["min"])
        hi = None if pd.isna(r["max"]) else float(r["max"])
        if lo is not None and val < lo:
            status, note = "сәйкес емес", f"мән минимумнан кіші (кемінде {lo:g} болуы керек)"
        elif hi is not None and val > hi:
            status, note = "сәйкес емес", f"мән максимумнан үлкен (көбі {hi:g} болуы керек)"
        else:
            status, note = "сәйкес", "рұқсат етілген аралықта"
        results.append({
            "parameter": r["parameter"], "your_value": round(float(val), 3),
            "min": lo, "max": hi, "status": status, "note": note,
            "requirement": r["requirement"], "clause": r["clause"],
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


def range_text(r: dict) -> str:
    lo, hi = r["min"], r["max"]
    if lo is not None and hi is not None:
        return f"{lo:g} – {hi:g}"
    return f"кемінде {lo:g}" if lo is not None else f"көбі {hi:g}"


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
        line(f"  Сіздің мәніңіз: {r['your_value']}; талап: {range_text(r)}")
        line(f"  {r['clause']}")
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
for idx, r in rows.iterrows():
    v = st.number_input(r["parameter"], min_value=0.0, value=0.0, step=0.05,
                        format="%.2f", key=f"p_{idx}")
    if v > 0:
        values[idx] = v
st.caption("Мәні 0 болған өрістер тексерілмейді.")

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
        "Сіздің мән": r["your_value"],
        "Талап": range_text(r),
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
