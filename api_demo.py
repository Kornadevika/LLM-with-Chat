"""Demo script to test the FastAPI RAG service."""
import requests
import json
import time

BASE_URL = "http://localhost:8000"


def test_api():
    """Test the RAG API with sample queries."""
    print("=" * 70)
    print("RAG FastAPI Demo")
    print("=" * 70)
    
    # Health check
    print("\n1. Health Check")
    try:
        resp = requests.get(f"{BASE_URL}/health", timeout=5)
        print(f"   Status: {resp.status_code}")
        print(f"   Response: {resp.json()}")
    except Exception as e:
        print(f"   Error: {e}")
        print("   (Is the API running? Try: uvicorn api:app --reload)")
        return
    
    # Index documents
    print("\n2. Index Documents")
    try:
        resp = requests.post(f"{BASE_URL}/index", params={"data_path": "data"}, timeout=30)
        if resp.status_code == 200:
            print(f"   ✓ Indexing complete: {resp.json()}")
        else:
            print(f"   Error ({resp.status_code}): {resp.text}")
    except Exception as e:
        print(f"   Error: {e}")
    
    # Sample queries
    queries = [
        "What is the main idea of the Transformer architecture?",
        "How does multi-head attention work?",
        "What is the atomic number of Unobtainium?"
    ]
    
    print("\n3. Test Queries")
    print("-" * 70)
    
    for i, q in enumerate(queries, 1):
        print(f"\nQuery {i}: {q}")
        try:
            payload = {"question": q, "k": 4}
            resp = requests.post(f"{BASE_URL}/answer", json=payload, timeout=30)
            
            if resp.status_code == 200:
                data = resp.json()
                print(f"   Answer: {data['answer'][:200]}...")
                print(f"   Citations: {data['citations']}")
                print(f"   Latency (ms): {data['latency_ms']}")
                if data.get('usage'):
                    print(f"   Usage: {data['usage']}")
            else:
                print(f"   Error ({resp.status_code}): {resp.text}")
        except requests.exceptions.ConnectionError:
            print("   Error: Cannot connect to API. Make sure it's running!")
        except Exception as e:
            print(f"   Error: {e}")
    
    print("\n" + "=" * 70)
    print("Demo complete!")
    print("=" * 70)


if __name__ == "__main__":
    test_api()
