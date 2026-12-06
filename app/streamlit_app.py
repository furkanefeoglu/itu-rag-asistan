"""İTÜ Yönetmelik Asistanı - demo arayüzü."""
import streamlit as st
from google.genai import errors

from itu_rag_asistan.generate import answer

st.set_page_config(page_title="İTÜ Yönetmelik Asistanı", page_icon="🎓")
st.title("🎓 İTÜ Yönetmelik Asistanı")
st.caption("İTÜ lisans yönetmelikleri ve senato esasları üzerinde kaynak gösteren soru-cevap.")

question = st.text_input("Sorunu yaz:", placeholder="Örn: Staj kaç iş günü olmalı?")

if question:
    with st.spinner("Yönetmelikler taranıyor..."):
        try:
            result = answer(question)
        except errors.APIError:
            st.error("Dil modeli şu anda kullanılamıyor, lütfen biraz sonra tekrar dene.")
            st.stop()

    st.markdown(result["answer"])
    st.caption(f"Model: {result['model']}")

    st.subheader("Kaynaklar")
    for i, c in enumerate(result["sources"], start=1):
        end = c.get("page_end", c["page"])
        pages = f"s.{c['page']}" if end == c["page"] else f"s.{c['page']}-{end}"
        with st.expander(f"[{i}] {c['source']} - {pages}"):
            st.text(c["text"])
