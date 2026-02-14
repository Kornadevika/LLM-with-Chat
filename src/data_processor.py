import os
from pathlib import Path
from typing import List, Dict
import PyPDF2


class DataProcessor:
    """Simple data loader and fixed-size chunker.

    Output: List[dict] where each dict has keys: id, text, source
    """
    def __init__(self, chunk_size: int = 200, chunk_overlap: int = 50):
        # chunk_size/overlap are in words (approximate)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _chunk_text(self, text: str) -> List[str]:
        words = text.split()
        if not words:
            return []
        chunks = []
        step = max(1, self.chunk_size - self.chunk_overlap)
        for start in range(0, len(words), step):
            chunk = " ".join(words[start : start + self.chunk_size])
            chunks.append(chunk)
            if start + self.chunk_size >= len(words):
                break
        return chunks

    def load_documents(self, data_path: str) -> List[Dict]:
        """Load files (txt/md/pdf) and return list of dicts with source and text."""
        documents = []
        data_dir = Path(data_path)
        for file_path in sorted(data_dir.rglob('*')):
            if not file_path.is_file():
                continue
            suffix = file_path.suffix.lower()
            try:
                if suffix == '.pdf':
                    with open(file_path, 'rb') as fh:
                        reader = PyPDF2.PdfReader(fh)
                        text_pages = []
                        for page in reader.pages:
                            page_text = page.extract_text() or ""
                            text_pages.append(page_text)
                        text = '\n'.join(text_pages)
                elif suffix in ('.txt', '.md'):
                    # try common encodings
                    text = None
                    for enc in ('utf-8', 'latin1', 'cp1252'):
                        try:
                            with open(file_path, 'r', encoding=enc) as fh:
                                text = fh.read()
                            break
                        except Exception:
                            continue
                    if text is None:
                        print(f"Warning: failed to read {file_path}, skipping")
                        continue
                else:
                    # skip other file types
                    continue

                documents.append({
                    'source': file_path.name,
                    'text': text,
                    'path': str(file_path)
                })
                print(f"Loaded {file_path}")
            except Exception as e:
                print(f"Warning: could not load {file_path}: {e}")

        return documents

    def process_documents(self, data_path: str) -> List[Dict]:
        """Return a list of chunks with id, text, and source metadata."""
        docs = self.load_documents(data_path)
        chunks = []
        for doc in docs:
            text = doc['text']
            source = doc['source']
            for i, chunk in enumerate(self._chunk_text(text)):
                chunk_id = f"{source}:chunk_{i}"
                chunks.append({
                    'id': chunk_id,
                    'text': chunk,
                    'source': source,
                })
        return chunks