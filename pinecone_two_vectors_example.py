"""Пример: создание индекса (если его ещё нет) и запись двух тестовых векторов.

Как в типичном учебном коде: ``PineconeClient`` → ``connect_to_index`` → список словарей → ``upsert_vectors``.

Нужны в .env: PINECONE_API_KEY, PINECONE_CLOUD / PINECONE_REGION (или значения по умолчанию).

Запуск:

    python pinecone_two_vectors_example.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from pine import PineconeClient

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

DIMENSION = 1536
INDEX_NAME = (os.getenv("PINECONE_EXAMPLE_INDEX") or "test-index").strip()


def main() -> int:
    client = PineconeClient()
    client.connect_to_index(INDEX_NAME, dimension=DIMENSION)

    sample_vectors = [
        {
            "id": "vector-1",
            "values": [0.1, 0.2, 0.3] + [0.0] * (DIMENSION - 3),
            "metadata": {"text": "Пример текста 1", "category": "test"},
        },
        {
            "id": "vector-2",
            "values": [0.4, 0.5, 0.6] + [0.0] * (DIMENSION - 3),
            "metadata": {"text": "Пример текста 2", "category": "test"},
        },
    ]

    client.upsert_vectors(sample_vectors)

    stats = client.index.describe_index_stats()
    print(f"Индекс: {INDEX_NAME!r}, всего векторов в проекте: {stats.total_vector_count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
