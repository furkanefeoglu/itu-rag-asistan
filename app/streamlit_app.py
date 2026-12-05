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
        except errors.ServerError:
            st.error("Model şu anda çok yoğun, lütfen biraz sonra tekrar dene.")
            st.stop()

    st.markdown(result["answer"])

    st.subheader("Kaynaklar")
    for i, c in enumerate(result["sources"], start=1):
        with st.expander(f"[{i}] {c['source']} - s.{c['page']} (benzerlik {c['score']:.2f})"):
            st.text(c["text"])