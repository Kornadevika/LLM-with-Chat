from src.query_engine import QueryEngine

def main():
    # Initialize the query engine
    engine = QueryEngine()
    
    # Index your documents (replace 'data' with the path to your data directory)
    print("Indexing documents...")
    engine.index_documents('data')
    print("Indexing complete!")
    
    # Interactive query loop
    while True:
        query = input("\nEnter your question (or 'quit' to exit): ")
        if query.lower() == 'quit':
            break
            
        print("\nProcessing your question...")
        response = engine.query(query)
        print("\nResponse:", response)

if __name__ == "__main__":
    main()