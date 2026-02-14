import os
import streamlit as st
from src.query_engine import QueryEngine

st.set_page_config(page_title="RAG QA", page_icon="🧠")

st.title("Retrieval-Augmented Generation — Local Docs")

engine = QueryEngine()

if 'indexed' not in st.session_state:
    st.session_state.indexed = False

with st.sidebar:
    st.header("Indexing")
    if st.button("Index documents now"):
        with st.spinner("Indexing ./data ..."):
            engine.index_documents('data')
            st.session_state.indexed = True
            st.success("Indexing complete")

st.markdown("Ask questions about the indexed documents. The model will only answer from these documents and will refuse otherwise.")

question = st.text_input("Question")
col1, col2 = st.columns(2)
with col1:
    k = st.number_input("Top-k retrieval", min_value=1, max_value=10, value=4)
with col2:
    use_mmr = st.checkbox("Enable MMR (diversity)", value=False)
show_debug = st.checkbox("Show retrieval similarities / rationale", value=True)
threshold = st.slider("Refusal similarity threshold", min_value=0.0, max_value=1.0, value=float(os.environ.get('REFUSAL_SIMILARITY_THRESHOLD', 0.65)), step=0.01)
os.environ['REFUSAL_SIMILARITY_THRESHOLD'] = str(threshold)

if st.button("Ask") and question.strip():
    if not st.session_state.indexed:
        st.info("Indexing documents first — this may take a little while.")
        engine.index_documents('data')
        st.session_state.indexed = True

    with st.spinner("Retrieving and generating answer..."):
        res = engine.query(question, k=int(k), use_mmr=use_mmr)

    st.subheader("Answer")
    st.write(res.get('answer'))

    st.subheader("Citations")
    for c in res.get('citations', []):
        st.write(c)

    if show_debug and res.get('rationale'):
        st.subheader("Rationale")
        st.json(res.get('rationale'))

    st.subheader("Retrieved Chunks")
    for r in res.get('retrieved', []):
        sim = r.get('similarity')
        sim_str = f", similarity={sim:.4f}" if (sim is not None and isinstance(sim, (int, float))) else ""
        st.write(f"{r['id']} (source: {r['source']}, dist: {r.get('distance')}{sim_str})")
        st.write(r['text'][:1000] + ("..." if len(r['text']) > 1000 else ""))

    st.write("---")
    st.write(f"Latency (ms): {res.get('latency_ms')}")
    st.write(f"Usage: {res.get('usage')}")
