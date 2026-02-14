"""Clean re-indexing script: delete old index and rebuild from scratch."""
import os
import shutil
from src.query_engine import QueryEngine


def clean_reindex(data_path: str = "data"):
    """Delete persisted index and re-index all documents."""
    print("=" * 70)
    print("CLEAN RE-INDEXING")
    print("=" * 70)
    
    # Step 1: Delete old index
    chroma_db_path = os.path.join(os.getcwd(), "chroma_db")
    if os.path.exists(chroma_db_path):
        print(f"\n1. Removing old index from {chroma_db_path} ...")
        shutil.rmtree(chroma_db_path)
        print("   ✓ Old index deleted")
    else:
        print(f"\n1. No existing index found at {chroma_db_path}")
    
    # Step 2: Fresh index from data
    print(f"\n2. Re-indexing documents from {data_path} ...")
    engine = QueryEngine()
    engine.index_documents(data_path)
    print("   ✓ Indexing complete")
    
    print("\n" + "=" * 70)
    print("CLEAN RE-INDEXING COMPLETE ✓")
    print("=" * 70)
    print(f"\nIndex persisted to: {chroma_db_path}")
    print("You can now query the system with fresh embeddings.")


if __name__ == "__main__":
    clean_reindex()
