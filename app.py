"""Streamlit UI: upload PDFs, ask questions, see cited and verified answers.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import os
import re
import tempfile

import streamlit as st

from rag_app import build_pipeline
from rag_app.schemas import PipelineResult

st.set_page_config(page_title="Akademik Doküman Asistanı", page_icon="📄", layout="wide")

VERDICTS = {
    "supported": ("✅ Belgeyle doğrulandı", "green"),
    "partial": ("⚠️ Kısmen doğrulandı", "orange"),
    "unsupported": ("❌ Belgede dayanak bulunamadı", "red"),
}

EXAMPLE_QUESTIONS = [
    "Bu makalenin temel katkısı nedir?",
    "Hangi veri seti ve yöntem kullanılmış?",
    "Sonuçlar ve sınırlılıklar neler?",
]

if "pipeline" not in st.session_state:
    st.session_state.pipeline = build_pipeline()
    st.session_state.history = []  # list[PipelineResult]
    st.session_state.loaded = {}  # file name -> chunk count

pipeline = st.session_state.pipeline


def add_uploaded_files(files) -> None:
    for file in files:
        if file.name in st.session_state.loaded:
            continue
        # Parsers take a path, so write the upload to disk under its own name.
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, os.path.basename(file.name))
            with open(path, "wb") as handle:
                handle.write(file.getbuffer())
            try:
                with st.spinner(f"{file.name} işleniyor…"):
                    chunks = pipeline.add_pdf(path)
            except Exception as error:  # a broken PDF must not take the app down
                st.error(f"{file.name} okunamadı: {error}")
                continue
        if not chunks:
            st.warning(f"{file.name} içinden metin çıkarılamadı (taranmış PDF olabilir).")
        st.session_state.loaded[file.name] = len(chunks)


def render_result(result: PipelineResult) -> None:
    label, color = VERDICTS[result.verification.verdict]
    st.markdown(result.answer.text)
    st.markdown(f":{color}[**{label}**] · güven %{result.verification.score * 100:.0f} · {result.seconds * 1000:.0f} ms")

    cited = {int(n) for n in re.findall(r"\[(\d+)\]", result.answer.text)}
    with st.expander(f"Kaynaklar ({len(result.retrieved)} parça)"):
        if not result.retrieved:
            st.caption("Bu soruyla eşleşen bir parça bulunamadı.")
        for position, item in enumerate(result.retrieved, start=1):
            chunk = item.chunk
            marker = "📌 " if position in cited else ""
            section = f" · {chunk.section}" if chunk.section else ""
            st.markdown(f"**{marker}[{position}] {chunk.source} · sayfa {chunk.page}{section}** · skor {item.score:.2f}")
            st.caption(chunk.text)

    with st.expander("Doğrulama ayrıntısı"):
        if not result.verification.claims:
            st.caption("Kontrol edilecek bir iddia yok.")
        for claim in result.verification.claims:
            icon = "✅" if claim.supported else "❌"
            st.markdown(f"{icon} {claim.claim}  \n:gray[örtüşme %{claim.score * 100:.0f}]")

    with st.expander("Ajan akışı"):
        st.dataframe(
            [
                {"Aşama": s.name, "Modül": s.implementation, "Süre (ms)": round(s.seconds * 1000, 1), "Çıktı": s.detail}
                for s in result.trace
            ],
            hide_index=True,
            use_container_width=True,
        )


with st.sidebar:
    st.header("📄 Belgeler")
    uploads = st.file_uploader("Akademik PDF yükle", type="pdf", accept_multiple_files=True)
    if uploads:
        add_uploaded_files(uploads)

    for name, count in st.session_state.loaded.items():
        st.markdown(f"- **{name}** · {count} parça")

    top_k = st.slider("Getirilecek parça sayısı (k)", min_value=1, max_value=10, value=5)

    if st.button("Sıfırla", use_container_width=True):
        st.session_state.clear()
        st.rerun()

    st.divider()
    st.caption("Etkin modüller")
    for stage, implementation in pipeline.stages.items():
        st.caption(f"**{stage}**  \n{implementation}")

st.title("Akademik Doküman Asistanı")
st.caption("Çoklu ajanlı RAG: yüklediğin makalelere soru sor, yanıtı kaynağıyla ve doğrulamasıyla gör.")

if not pipeline.chunks:
    st.info("Başlamak için soldan bir veya birden fazla PDF yükle.")
    st.stop()

for past in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(past.question)
    with st.chat_message("assistant"):
        render_result(past)

question = st.chat_input("Makale hakkında bir soru sor…")
if not st.session_state.history and not question:
    st.caption("Örnek sorular")
    for column, example in zip(st.columns(len(EXAMPLE_QUESTIONS)), EXAMPLE_QUESTIONS):
        if column.button(example, use_container_width=True):
            question = example

if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Ajanlar çalışıyor…"):
            result = pipeline.ask(question, k=top_k)
        render_result(result)
    st.session_state.history.append(result)
