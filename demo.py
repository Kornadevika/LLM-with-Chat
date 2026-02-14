import os
from src.query_engine import QueryEngine

def run_demo():
    # Set the refusal threshold for the demo to 0.5 (always)
    os.environ['REFUSAL_SIMILARITY_THRESHOLD'] = '0.5'
    engine = QueryEngine()
    print("Indexing ./data ...")
    engine.index_documents('data')
    print("Done indexing\n")

    # Three answerable questions from different docs
    q1 = "What is the main idea of the Transformer architecture?"
    q2 = "How does multi-head attention work?"
    q3 = "What are embeddings and how are they used in machine learning?"
    # Unanswerable question (not in docs)
    q4 = "What is the atomic number of Unobtainium?"

    for q in (q1, q2, q3, q4):
        print('\nQUESTION:', q)
        # Run with MMR enabled for better diversity
        res = engine.query(q, k=4, use_mmr=True)
        print('ANSWER:', res.get('answer'))
        print('CITATIONS:', res.get('citations'))
        # Print rationale (top similarity vs threshold) when available
        if res.get('rationale') is not None:
            print('RATIONALE:', res.get('rationale'))
        # Print per-candidate similarities for debugging/tuning
        retrieved = res.get('retrieved', [])
        if retrieved:
            print('RETRIEVED (id, source, similarity):')
            for r in retrieved:
                print(f"  - {r.get('id')} | {r.get('source')} | similarity={r.get('similarity')}")
        print('LATENCY_ms:', res.get('latency_ms'))

if __name__ == '__main__':
    run_demo()
