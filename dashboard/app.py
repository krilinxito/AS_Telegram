"""
dashboard/app.py — Análisis de sentimiento del grupo de Telegram.
Ejecutar: streamlit run app.py  (desde el directorio dashboard/)
"""

import json
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuración global
# ---------------------------------------------------------------------------

BASE    = Path(__file__).parent.parent
SCRIPTS = BASE / "scripts"

load_dotenv(dotenv_path=BASE / ".env")

PATHS = {
    "raw":       SCRIPTS / "data" / "raw"       / "raw_messages.json",
    "filtered":  SCRIPTS / "data" / "filtered"  / "filtered_messages.json",
    "processed": SCRIPTS / "data" / "processed" / "processed_messages.json",
    "sentiment": BASE / "data" / "results" / "sentiment_results.json",
    "topics":    BASE / "data" / "results" / "topic_emotion.json",
    "markov":    BASE / "data" / "results" / "markov_results.json",
}

EMOTIONS = ["anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust"]

C = {
    "positive":     "#5c8a6b",
    "negative":     "#8a5c5c",
    "neutral":      "#7a7a7a",
    "accent":       "#4a6fa5",
    "anger":        "#8a4f4f",
    "anticipation": "#8a7a4f",
    "disgust":      "#5f7a4f",
    "fear":         "#4f5f8a",
    "joy":          "#4f8a6b",
    "sadness":      "#4f6b8a",
    "surprise":     "#7a4f8a",
    "trust":        "#4f7a7a",
}

st.set_page_config(
    page_title="Análisis de Sentimiento",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------

@st.cache_data
def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_sentiment_df() -> pd.DataFrame:
    data = load_json(PATHS["sentiment"])
    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df["day"]  = df["date"].dt.date
    df["week"] = df["date"].dt.to_period("W").apply(lambda r: r.start_time.date())
    return df


@st.cache_data
def load_filtered_by_id() -> dict:
    return {m["id"]: m for m in load_json(PATHS["filtered"])}


@st.cache_data
def load_processed_by_id() -> dict:
    return {m["id"]: m for m in load_json(PATHS["processed"])}


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def safe_dict(val):
    return val if isinstance(val, dict) else {}


def aggregate_emotions(df: pd.DataFrame, col: str) -> dict:
    totals = defaultdict(int)
    for val in df[col]:
        for e in EMOTIONS:
            totals[e] += safe_dict(val).get(e, 0)
    return dict(totals)


def grouped_bar(method_dist: dict, title="") -> go.Figure:
    fig = go.Figure()
    for sent in ["positive", "negative", "neutral"]:
        fig.add_trace(go.Bar(
            name=sent,
            x=list(method_dist.keys()),
            y=[method_dist[m].get(sent, 0) for m in method_dist],
            marker_color=C[sent],
        ))
    fig.update_layout(
        title=title, barmode="group",
        template="plotly_white", height=340,
        legend_title="Sentimiento",
        margin=dict(t=40),
    )
    return fig


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def page_pipeline():
    st.title("Pipeline de análisis")

    phases = [
        ("Extracción",   PATHS["raw"],       "Mensajes descargados de Telegram (5 meses)"),
        ("Filtrado",     PATHS["filtered"],   "Se eliminan servicios, media sin texto y forwards"),
        ("Procesados",   PATHS["processed"],  "Lematización, negation tagging, stopwords"),
        ("Sentimiento",  PATHS["sentiment"],  "Lexicón NRC + coseno TF-IDF + emojis/reacciones"),
    ]

    cols = st.columns(len(phases))
    for i, (name, path, desc) in enumerate(phases):
        try:
            n = len(load_json(path))
        except Exception:
            n = "—"
        with cols[i]:
            st.metric(name, n, help=desc)

    st.markdown("---")
    st.subheader("Transformación de un mensaje a través del pipeline")

    try:
        filtered  = load_filtered_by_id()
        processed = load_processed_by_id()
        sent_list = load_json(PATHS["sentiment"])
        sent_by_id = {r["id"]: r for r in sent_list}
    except FileNotFoundError as e:
        st.warning(f"Datos no encontrados: {e}")
        return

    ids = sorted(filtered.keys())
    selected = st.selectbox("Seleccioná un ID de mensaje", ids, index=0)

    raw_msg  = filtered.get(selected, {})
    proc_msg = processed.get(selected, {})
    sent_msg = sent_by_id.get(selected, {})

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Texto original**")
        st.text_area("Texto original", raw_msg.get("text", ""), height=90, disabled=True, label_visibility="collapsed")

        if proc_msg.get("context_text"):
            st.markdown("**Contexto usado**")
            st.caption(proc_msg["context_text"][:250])

        st.markdown("**Tokens procesados**")
        tokens = proc_msg.get("tokens", [])
        st.code(" · ".join(tokens) if tokens else "(sin tokens)")

    with col_b:
        st.markdown("**Resultados**")
        score = sent_msg.get("combined_score", 0)
        label = sent_msg.get("combined_sentiment", "—")
        emo   = sent_msg.get("combined_dominant_emotion", "—")

        m1, m2, m3 = st.columns(3)
        m1.metric("Score", f"{score:+.2f}")
        m2.metric("Sentimiento", label)
        m3.metric("Emoción", emo)

        st.markdown("**Desglose de señales**")
        rows = [
            ("Lexicón", sent_msg.get("sentiment_score", 0)),
            ("Coseno",  sent_msg.get("cosine_score", 0)),
            ("Emojis",  sent_msg.get("emoji_score", 0)),
            ("Reacciones", sent_msg.get("reaction_score", 0)),
        ]
        for label_r, val in rows:
            st.markdown(f"- {label_r}: **{val:+.3f}**")

        react = raw_msg.get("reactions", {})
        if react:
            st.markdown(f"**Reacciones:** {dict(react)}")


# ---------------------------------------------------------------------------
# Sentimiento
# ---------------------------------------------------------------------------

def page_sentiment():
    st.title("Análisis de sentimiento")

    try:
        df = load_sentiment_df()
    except FileNotFoundError:
        st.error("Ejecutá el pipeline primero.")
        return

    n = len(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total mensajes", n)
    c2.metric("Positivos",  df["combined_sentiment"].eq("positive").sum(),
              f"{df['combined_sentiment'].eq('positive').mean()*100:.1f}%")
    c3.metric("Negativos",  df["combined_sentiment"].eq("negative").sum(),
              f"{df['combined_sentiment'].eq('negative').mean()*100:.1f}%")
    c4.metric("Neutros",    df["combined_sentiment"].eq("neutral").sum(),
              f"{df['combined_sentiment'].eq('neutral').mean()*100:.1f}%")

    st.markdown("---")
    st.subheader("Comparación de métodos")

    method_dist = {
        "Lexicón":  Counter(df["sentiment"]),
        "Coseno":   Counter(df["cosine_sentiment"]),
        "Combined": Counter(df["combined_sentiment"]),
    }

    col_chart, col_stats = st.columns([3, 1])
    with col_chart:
        st.plotly_chart(grouped_bar(method_dist), use_container_width=True)
    with col_stats:
        st.markdown("**Acuerdo entre métodos**")
        st.metric("Lexicón vs Coseno",   f"{(df['sentiment']==df['cosine_sentiment']).mean()*100:.1f}%")
        st.metric("Lexicón vs Combined", f"{(df['sentiment']==df['combined_sentiment']).mean()*100:.1f}%")
        st.metric("Coseno vs Combined",  f"{(df['cosine_sentiment']==df['combined_sentiment']).mean()*100:.1f}%")

    st.markdown("---")
    st.subheader("Evolución temporal")

    gran = st.radio("Granularidad", ["Diaria", "Semanal"], horizontal=True)
    grp  = "day" if gran == "Diaria" else "week"
    ts   = df.groupby(grp)["combined_score"].mean().reset_index()
    ts.columns = ["fecha", "score"]

    fig_ts = go.Figure()
    fig_ts.add_hline(y=0, line_dash="dash", line_color="#cccccc")
    fig_ts.add_trace(go.Scatter(
        x=ts["fecha"], y=ts["score"],
        mode="lines+markers",
        line=dict(color=C["accent"], width=2),
        marker=dict(
            color=[C["positive"] if v > 0 else (C["negative"] if v < 0 else C["neutral"])
                   for v in ts["score"]],
            size=7,
        ),
    ))
    fig_ts.update_layout(
        template="plotly_white", height=300,
        xaxis_title="Fecha", yaxis_title="Score promedio",
        margin=dict(t=10),
    )
    st.plotly_chart(fig_ts, use_container_width=True)

    st.markdown("---")
    st.subheader("Explorador de mensajes")

    fa, fb, fc = st.columns(3)
    with fa:
        sent_f = st.selectbox("Sentimiento", ["todos", "positive", "negative", "neutral"])
    with fb:
        emo_f  = st.selectbox("Emoción dominante", ["todas"] + EMOTIONS)
    with fc:
        n_rows = st.slider("Filas", 10, 100, 20)

    dff = df.copy()
    if sent_f != "todos":
        dff = dff[dff["combined_sentiment"] == sent_f]
    if emo_f != "todas":
        dff = dff[dff["combined_dominant_emotion"] == emo_f]

    filtered = load_filtered_by_id()
    dff = dff.copy()
    dff["texto"] = dff["id"].map(lambda i: filtered.get(i, {}).get("text", ""))

    cols_show = ["id", "date", "sender_name", "texto", "combined_sentiment",
                 "combined_score", "combined_dominant_emotion", "tokens_scored"]
    st.dataframe(
        dff[cols_show].head(n_rows),
        use_container_width=True,
        column_config={"texto": st.column_config.TextColumn("Texto", width="large")},
    )


# ---------------------------------------------------------------------------
# Emociones
# ---------------------------------------------------------------------------

def page_emotions():
    st.title("Emociones NRC")

    try:
        df = load_sentiment_df()
    except FileNotFoundError:
        st.error("Ejecutá el pipeline primero.")
        return

    combined_totals = aggregate_emotions(df, "combined_emotion_vector")
    lex_totals      = aggregate_emotions(df, "emotion_vector")

    emoji_totals  = defaultdict(int)
    react_totals  = defaultdict(int)
    for _, row in df.iterrows():
        for e, c in safe_dict(row.get("emoji_emotions")).items():
            if e in EMOTIONS:
                emoji_totals[e] += c
        for e, c in safe_dict(row.get("reaction_emotions")).items():
            if e in EMOTIONS:
                react_totals[e] += c

    total_e = sum(combined_totals.values()) or 1

    col_radar, col_bar = st.columns([1, 2])

    with col_radar:
        st.subheader("Distribución global")
        vals = [combined_totals.get(e, 0) / total_e * 100 for e in EMOTIONS]
        fig_r = go.Figure(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=EMOTIONS + [EMOTIONS[0]],
            fill="toself",
            fillcolor="rgba(74, 111, 165, 0.12)",
            line=dict(color=C["accent"], width=2),
        ))
        fig_r.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, max(vals) * 1.15 or 1])),
            template="plotly_white", height=370, showlegend=False,
            margin=dict(t=20),
        )
        st.plotly_chart(fig_r, use_container_width=True)

    with col_bar:
        st.subheader("Desglose por fuente")
        fig_b = go.Figure()
        for src_name, totals in [("Lexicón", lex_totals),
                                  ("Emojis", emoji_totals),
                                  ("Reacciones", react_totals)]:
            fig_b.add_trace(go.Bar(
                name=src_name,
                x=EMOTIONS,
                y=[totals.get(e, 0) for e in EMOTIONS],
            ))
        fig_b.update_layout(barmode="stack", template="plotly_white",
                             height=370, legend_title="Fuente", margin=dict(t=20))
        st.plotly_chart(fig_b, use_container_width=True)

    st.markdown("---")
    st.subheader("Top senders por emoción dominante")

    top_senders = df["sender_name"].value_counts().head(12).index.tolist()
    sender_df   = df[df["sender_name"].isin(top_senders)]
    pivot = (
        sender_df.groupby(["sender_name", "combined_dominant_emotion"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=EMOTIONS + ["neutral"], fill_value=0)
    )

    fig_hm = px.imshow(
        pivot,
        color_continuous_scale=[[0, "#f5f5f5"], [1, C["accent"]]],
        labels=dict(x="Emoción", y="Sender", color="Mensajes"),
        template="plotly_white",
    )
    fig_hm.update_layout(height=420)
    st.plotly_chart(fig_hm, use_container_width=True)

    st.markdown("---")
    st.subheader("Ejemplos por emoción")
    emo_sel  = st.selectbox("Emoción", EMOTIONS)
    filtered = load_filtered_by_id()
    sample   = df[df["combined_dominant_emotion"] == emo_sel].head(5)

    for _, row in sample.iterrows():
        text = filtered.get(row["id"], {}).get("text", "(sin texto)")
        st.markdown(f"**{row['sender_name']}** — score {row['combined_score']:+.2f}")
        st.caption(text[:300])
        st.divider()


# ---------------------------------------------------------------------------
# Tópicos
# ---------------------------------------------------------------------------

def page_topics():
    st.title("Análisis de tópicos")

    try:
        td = load_json(PATHS["topics"])
    except FileNotFoundError:
        st.error("Ejecutá topics.py primero.")
        return

    def render(topics, id_key="id"):
        labels = [f"T{t[id_key]}: {t['top_words'][0]}" for t in topics]
        heat   = [[t["emotion_dist"].get(e, 0) for e in EMOTIONS] for t in topics]

        fig_hm = px.imshow(
            heat, x=EMOTIONS, y=labels,
            color_continuous_scale=[[0, "#f5f5f5"], [1, C["accent"]]],
            labels=dict(x="Emoción", y="Tópico", color="Proporción"),
            template="plotly_white",
        )
        fig_hm.update_layout(height=max(250, len(topics) * 55))
        st.plotly_chart(fig_hm, use_container_width=True)

        n_cols = min(3, len(topics))
        cols   = st.columns(n_cols)
        for i, topic in enumerate(topics):
            with cols[i % n_cols]:
                st.markdown(f"**T{topic[id_key]}** — {topic['n_messages']} msgs")
                st.caption(f"Sent. medio: {topic['sentiment_mean']:+.2f}")
                words = topic["top_words"][:8]
                fig_w = go.Figure(go.Bar(
                    x=list(range(len(words), 0, -1)),
                    y=words,
                    orientation="h",
                    marker_color=C["accent"],
                ))
                fig_w.update_layout(
                    height=210, template="plotly_white", showlegend=False,
                    xaxis_visible=False, margin=dict(l=0, r=0, t=0, b=0),
                )
                st.plotly_chart(fig_w, use_container_width=True)

    tab_lda, tab_km = st.tabs(["LDA", "K-Means"])
    with tab_lda:
        render(td["lda"]["topics"])
    with tab_km:
        render(td["kmeans"]["clusters"])


# ---------------------------------------------------------------------------
# Markov
# ---------------------------------------------------------------------------

def page_markov():
    st.title("Cadenas de Markov")

    try:
        mk = load_json(PATHS["markov"])
    except FileNotFoundError:
        st.error("Ejecutá markov.py primero.")
        return

    states = mk["states"]
    tm     = mk["transition_matrix"]
    stat   = mk["stationary_distribution"]
    mrt    = mk["mean_residence_time"]
    mfpt   = mk["mean_first_passage_from_negative"]
    counts = mk["state_counts"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mensajes", mk["n_messages"])
    c2.metric("Permanencia neutral",   f"{mrt.get('neutral', 0):.2f} msgs")
    c3.metric("Permanencia positivo",  f"{mrt.get('positive', 0):.2f} msgs")
    c4.metric("Recuperación negativo", f"{mfpt:.2f} msgs",
              help="Mensajes promedio hasta salir del estado negativo")

    st.markdown("---")
    col_hm, col_pie = st.columns([2, 1])

    with col_hm:
        st.subheader("Matriz de transición")
        z = [[tm[s][t] for t in states] for s in states]
        fig_hm = go.Figure(go.Heatmap(
            z=z, x=states, y=states,
            text=[[f"{v:.3f}" for v in row] for row in z],
            texttemplate="%{text}",
            colorscale=[[0, "#f5f5f5"], [1, C["accent"]]],
            showscale=True,
        ))
        fig_hm.update_layout(
            template="plotly_white", height=320,
            xaxis_title="Siguiente estado",
            yaxis_title="Estado actual",
            margin=dict(t=10),
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    with col_pie:
        st.subheader("Distribución estacionaria")
        fig_pie = go.Figure(go.Pie(
            labels=states,
            values=[stat[s] for s in states],
            marker_colors=[C[s] for s in states],
            textinfo="label+percent",
            hole=0.35,
        ))
        fig_pie.update_layout(template="plotly_white", height=320,
                               showlegend=False, margin=dict(t=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("---")
    st.subheader("Flujo de transiciones (Sankey)")

    src_idx = {s: i for i, s in enumerate(states)}
    dst_idx = {s: i + len(states) for i, s in enumerate(states)}

    lk_src, lk_dst, lk_val, lk_lbl = [], [], [], []
    for s in states:
        for t in states:
            val = tm[s][t] * counts[s]
            if val > 0.5:
                lk_src.append(src_idx[s])
                lk_dst.append(dst_idx[t])
                lk_val.append(round(val))
                lk_lbl.append(f"{s}→{t}: {tm[s][t]:.2f}")

    fig_sk = go.Figure(go.Sankey(
        node=dict(
            label=states + states,
            color=[C[s] for s in states] + [C[s] for s in states],
            pad=20, thickness=20,
        ),
        link=dict(
            source=lk_src, target=lk_dst, value=lk_val, label=lk_lbl,
            color="rgba(150,150,150,0.25)",
        ),
    ))
    fig_sk.update_layout(template="plotly_white", height=340, margin=dict(t=10))
    st.plotly_chart(fig_sk, use_container_width=True)


# ---------------------------------------------------------------------------
# Actualizar datos
# ---------------------------------------------------------------------------

def page_update():
    st.title("Actualizar datos")

    raw = PATHS["raw"]
    if raw.exists():
        mtime = datetime.fromtimestamp(raw.stat().st_mtime, tz=timezone.utc)
        st.info(f"Última actualización: {mtime.strftime('%Y-%m-%d %H:%M UTC')}")
    else:
        st.warning("No se encontraron datos descargados.")

    st.markdown("""
    Ejecuta el pipeline completo sobre los mensajes nuevos del grupo.
    La sesión de Telegram ya está guardada — no se requiere autenticación.

    **Pasos:** fetch → filter → preprocess → sentiment → topics → markov
    """)

    if st.button("Descargar y re-analizar"):
        pipeline = [
            ("fetch.py",      "Descargando mensajes..."),
            ("filter.py",     "Filtrando..."),
            ("preprocess.py", "Preprocesando..."),
            ("sentiment.py",  "Analizando sentimiento..."),
            ("topics.py",     "Calculando tópicos..."),
            ("markov.py",     "Calculando Markov..."),
        ]
        progress = st.progress(0)

        for i, (script, msg) in enumerate(pipeline):
            with st.spinner(msg):
                result = subprocess.run(
                    [sys.executable, script],
                    cwd=SCRIPTS,
                    capture_output=True,
                    text=True,
                    timeout=600,
                )
            status = "OK" if result.returncode == 0 else "ERROR"
            with st.expander(f"{script} — {status}"):
                if result.stdout:
                    st.code(result.stdout)
                if result.stderr:
                    st.error(result.stderr[:800])
            if result.returncode != 0:
                st.error(f"Pipeline detenido en {script}.")
                break
            progress.progress((i + 1) / len(pipeline))
        else:
            st.success("Pipeline completado. Recargá la página para ver los datos actualizados.")
            st.cache_data.clear()


# ---------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-2.5-flash-lite:generateContent"
)

CLASSIFY_TOOL = {"function_declarations": [{
    "name": "classify_message",
    "description": "Clasifica sentimiento, emoción y tema de un mensaje universitario de Telegram",
    "parameters": {
        "type": "object",
        "properties": {
            "message_id":       {"type": "integer"},
            "sentiment":        {"type": "string", "enum": ["positive", "negative", "neutral"]},
            "dominant_emotion": {"type": "string", "enum": EMOTIONS},
            "topic":            {"type": "string",
                                 "description": "Tema del mensaje en 2-4 palabras en español"},
            "confidence":       {"type": "string", "enum": ["high", "medium", "low"]},
            "reasoning":        {"type": "string",
                                 "description": "Justificación en una oración"},
        },
        "required": ["message_id", "sentiment", "dominant_emotion",
                     "topic", "confidence", "reasoning"],
    },
}]}

SYSTEM_PROMPT = (
    "Sos un analizador de sentimiento para mensajes de un grupo universitario "
    "boliviano de Telegram. Para cada mensaje clasificá: sentimiento (positive/"
    "negative/neutral desde el punto de vista del emisor), emoción NRC dominante, "
    "tema del mensaje en 2-4 palabras en español, nivel de confianza y una "
    "justificación breve. Contexto: los mensajes hablan de materias, docentes, "
    "inscripciones, exámenes, el sistema universitario, etc. "
    "Usá classify_message para CADA mensaje por separado."
)


def gemini_post(payload: dict, api_key: str, max_retries: int = 7) -> dict:
    """POST a Gemini con retry exponencial ante 429."""
    url = f"{GEMINI_URL}?key={api_key}"
    delay = 30
    for attempt in range(max_retries):
        resp = requests.post(url, json=payload, timeout=120)
        if resp.status_code == 429:
            try:
                err_body = resp.json()
                err_msg = err_body.get("error", {}).get("message", str(err_body))
                err_status = err_body.get("error", {}).get("status", "")
            except Exception:
                err_msg = resp.text[:300]
                err_status = ""
            st.warning(f"429 ({err_status}): {err_msg}")
            if "limit: 0" in err_msg:
                raise RuntimeError(
                    "La API key de Google Cloud tiene cuota free-tier en 0. "
                    "Usá una key de Google AI Studio (aistudio.google.com) en lugar de una key de Google Cloud."
                )
            if "quota" in err_msg.lower() and "day" in err_msg.lower():
                raise RuntimeError(f"Cuota diaria agotada: {err_msg}")
            wait = delay + random.uniform(0, 5)
            st.toast(f"Rate limit (intento {attempt+1}/{max_retries}) — esperando {wait:.0f}s...")
            time.sleep(wait)
            delay = min(delay * 2, 240)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()
    return resp.json()


def call_gemini(messages: list[dict], api_key: str) -> list[dict]:
    msgs_text = "\n".join(
        f"[ID:{m['id']}] {m['text'].strip()}"
        for m in messages
        if m.get("text", "").strip()
    )
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text":
            f"Analizá cada mensaje y llamá classify_message para cada uno:\n\n{msgs_text}"
        }]}],
        "tools": [CLASSIFY_TOOL],
        "tool_config": {"function_calling_config": {"mode": "AUTO"}},
    }

    classifications = []
    for _ in range(15):
        data      = gemini_post(payload, api_key)
        candidate = data["candidates"][0]
        parts     = candidate.get("content", {}).get("parts", [])

        fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not fn_calls:
            break

        for fc in fn_calls:
            if fc["name"] == "classify_message":
                classifications.append(fc["args"])

        fn_responses = [
            {"functionResponse": {"name": fc["name"], "response": {"result": "ok"}}}
            for fc in fn_calls
        ]
        payload["contents"].append({"role": "model", "parts": parts})
        payload["contents"].append({"role": "user",  "parts": fn_responses})

        if len(classifications) >= len(messages):
            break

        # Pausa entre rounds para respetar el límite de 15 RPM del free tier
        time.sleep(5)

    return classifications


def page_gemini():
    st.title("Análisis con Gemini")

    api_key = os.getenv("gemini_api_key", "").strip()
    if not api_key:
        st.info(
            "Para habilitar esta sección, obtené una API key en "
            "https://aistudio.google.com y agregala al `.env` como:\n\n"
            "```\ngemini_api_key=tu_clave\n```"
        )
        return

    st.markdown(
        "Gemini recibe los mensajes directamente y hace su propio análisis "
        "de sentimiento, emoción y tema usando `classify_message`. "
        "Los resultados se comparan con los de nuestro pipeline."
    )

    try:
        df       = load_sentiment_df()
        filtered = load_filtered_by_id()
        td       = load_json(PATHS["topics"])
    except FileNotFoundError as e:
        st.error(f"Datos no encontrados: {e}")
        return

    lda_by_id = {m["id"]: m["topic"] for m in td["lda"]["messages"]}
    lda_words  = {t["id"]: t["top_words"][:3] for t in td["lda"]["topics"]}

    n_sample = st.slider("Mensajes a analizar", 5, 30, 15,
                         help="El tier gratuito de Gemini tiene límite de requests por minuto. Con más de 20 mensajes puede reintentar automáticamente.")

    # Muestra balanceada por sentimiento (sin groupby.apply por cambio en pandas 3.0)
    base = df[df["tokens_scored"] > 0]
    per_class = max(1, n_sample // 3)
    sample_df = (
        pd.concat([
            grp.sample(min(len(grp), per_class), random_state=42)
            for _, grp in base.groupby("combined_sentiment")
        ])
        .head(n_sample)
        .reset_index(drop=True)
    )

    msgs_batch = [
        {"id": r["id"], "text": filtered.get(r["id"], {}).get("text", "")}
        for _, r in sample_df.iterrows()
        if filtered.get(r["id"], {}).get("text", "").strip()
    ]

    with st.expander(f"Ver los {len(msgs_batch)} mensajes seleccionados"):
        for m in msgs_batch:
            st.caption(f"[{m['id']}] {m['text'][:120]}")

    if st.button("Analizar con Gemini"):
        with st.spinner(f"Enviando {len(msgs_batch)} mensajes a Gemini..."):
            try:
                results = call_gemini(msgs_batch, api_key)
            except (requests.RequestException, RuntimeError) as e:
                st.error(f"Error Gemini: {e}")
                return

        if not results:
            st.warning("Gemini no devolvió clasificaciones.")
            return

        st.success(f"Gemini clasificó {len(results)} mensajes.")
        gemini_by_id = {int(c["message_id"]): c for c in results}

        rows = []
        for _, row in sample_df.iterrows():
            gm = gemini_by_id.get(row["id"])
            if not gm:
                continue
            topic_id   = lda_by_id.get(row["id"])
            topic_lbl  = ", ".join(lda_words.get(topic_id, []))
            gemini_sent = gm.get("sentiment", "")
            rows.append({
                "ID":               row["id"],
                "Texto":            filtered.get(row["id"], {}).get("text", "")[:80],
                "Pipeline":         row["combined_sentiment"],
                "Gemini sent.":     gemini_sent,
                "Acuerdo":          row["combined_sentiment"] == gemini_sent,
                "Emocion pipeline": row.get("combined_dominant_emotion", ""),
                "Emocion Gemini":   gm.get("dominant_emotion", ""),
                "Tema Gemini":      gm.get("topic", ""),
                "Topico LDA":       topic_lbl,
                "Confianza":        gm.get("confidence", ""),
                "Razonamiento":     gm.get("reasoning", ""),
            })

        rdf = pd.DataFrame(rows)
        st.session_state["gemini_results"] = rdf

    if "gemini_results" not in st.session_state:
        return

    rdf = st.session_state["gemini_results"]

    if st.button("Exportar resultados a JSON"):
        out = Path(__file__).parent.parent / "data" / "results" / "gemini_results.json"
        rdf.to_json(out, orient="records", force_ascii=False, indent=2)
        st.success(f"Guardado en {out}")

    st.markdown("---")
    st.subheader("Tabla comparativa")
    st.dataframe(rdf.drop(columns=["Razonamiento"]), use_container_width=True)

    st.markdown("---")
    col_cm, col_agree = st.columns(2)

    with col_cm:
        st.subheader("Matriz de confusión")
        sentiments = ["positive", "negative", "neutral"]
        cm = pd.crosstab(
            rdf["Pipeline"], rdf["Gemini sent."],
            rownames=["Pipeline"], colnames=["Gemini"],
        ).reindex(index=sentiments, columns=sentiments, fill_value=0)

        fig_cm = px.imshow(
            cm, text_auto=True,
            color_continuous_scale=[[0, "#f5f5f5"], [1, C["accent"]]],
            template="plotly_white",
        )
        fig_cm.update_layout(height=300)
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_agree:
        st.subheader("Acuerdo por categoría")
        overall = rdf["Acuerdo"].mean()
        st.metric("Acuerdo total", f"{overall*100:.1f}%")
        for s, rate in rdf.groupby("Pipeline")["Acuerdo"].mean().items():
            st.metric(f"Acuerdo en {s}", f"{rate*100:.1f}%")

    st.markdown("---")
    st.subheader("Temas Gemini vs tópicos LDA")
    cross = (
        rdf.groupby(["Tema Gemini", "Topico LDA"])
        .size().reset_index(name="n")
        .sort_values("n", ascending=False)
        .head(20)
    )
    st.dataframe(cross, use_container_width=True)

    st.markdown("---")
    st.subheader("Mensajes donde difieren")
    disagree = rdf[~rdf["Acuerdo"]].head(6)
    for _, row in disagree.iterrows():
        st.markdown(f"**Pipeline:** {row['Pipeline']} &nbsp;|&nbsp; **Gemini:** {row['Gemini sent.']}")
        st.caption(f"[{row['ID']}] {row['Texto']}")
        st.caption(f"*{row['Razonamiento']}*")
        st.divider()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    st.sidebar.title("Análisis de Sentimiento")
    st.sidebar.caption("Pipeline NLP — Grupo Telegram")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Sección",
        ["Pipeline", "Sentimiento", "Emociones", "Tópicos", "Markov",
         "Actualizar datos", "Gemini"],
        label_visibility="collapsed",
    )

    {
        "Pipeline":        page_pipeline,
        "Sentimiento":     page_sentiment,
        "Emociones":       page_emotions,
        "Tópicos":         page_topics,
        "Markov":          page_markov,
        "Actualizar datos":page_update,
        "Gemini":          page_gemini,
    }[page]()


if __name__ == "__main__":
    main()
