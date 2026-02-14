from src.query_engine import QueryEngine

if __name__ == '__main__':
    engine = QueryEngine()
    print('Starting indexing of ./data ...')
    engine.index_documents('data')
    print('Indexing complete')
