"""Демонстрация: клиент Pinecone, тестовый индекс, два вектора с текстами, поиск, статистика.

Переменные окружения (.env):

    OPENAI_API_KEY, OPENAI_BASE_URL (опционально) — эмбеддинги;
    PINECONE_API_KEY, PINECONE_DIMENSION, PINECONE_CLOUD, PINECONE_REGION;
    PINECONE_INDEX — имя индекса ИЛИ PINECONE_DEMO_INDEX (если задано, используется оно).

Запуск:

    python pinecone_demo.py
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from car_phrases_ru import CAR_PHRASES_RU
from pine import PineconeVectorClient, ensure_serverless_index

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

logger = logging.getLogger(__name__)

DEMO_NAMESPACE = "demo-texts"
EMBED_MODEL = "text-embedding-3-small"

# Две фразы из общего списка: Nissan Juke и Volkswagen Beetle («Жук»).
SAMPLE_TEXTS = (CAR_PHRASES_RU[0], CAR_PHRASES_RU[50])


def _openai_client() -> OpenAI:
    base_url = (os.getenv("OPENAI_BASE_URL") or "").strip() or None
    return OpenAI(base_url=base_url) if base_url else OpenAI()


def embed_text(client: OpenAI, text: str) -> list[float]:
    response = client.embeddings.create(model=EMBED_MODEL, input=text)
    return list(response.data[0].embedding)


def _demo_index_name() -> str:
    name = (os.getenv("PINECONE_DEMO_INDEX") or os.getenv("PINECONE_INDEX") or "").strip()
    if not name:
        raise ValueError("Укажите PINECONE_INDEX или PINECONE_DEMO_INDEX в .env")
    return name


def main() -> int:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    try:
        index_name = _demo_index_name()
    except ValueError as e:
        logger.error("%s", e)
        return 1

    try:
        created = ensure_serverless_index(index_name=index_name)
    except ValueError as e:
        logger.error("%s", e)
        return 1
    logger.info("Индекс %r: %s", index_name, "создан" if created else "уже существовал")

    pine = PineconeVectorClient(index_name=index_name)
    oai = _openai_client()

    records = []
    for i, text in enumerate(SAMPLE_TEXTS):
        vec = embed_text(oai, text)
        records.append(
            {
                "id": f"demo-text-{i}",
                "values": vec,
                "metadata": {"text": text, "ordinal": i},
            }
        )
        logger.info("Эмбеддинг #%s: %s символов, dim=%s", i, len(text), len(vec))

    pine.upsert_vectors(records, namespace=DEMO_NAMESPACE)
    logger.info("Записано векторов: %s (namespace=%r)", len(records), DEMO_NAMESPACE)

    query_text = "Небольшой городской кроссовер Nissan с ярким кузовом"
    query_vec = embed_text(oai, query_text)
    logger.info('Запрос: "%s"', query_text)

    hits = pine.search_vectors(
        query_vec,
        top_k=2,
        include_metadata=True,
        filter_dict=None,
        namespace=DEMO_NAMESPACE,
    )
    logger.info("Похожие векторы (top 2):")
    for rank, h in enumerate(hits, start=1):
        meta = h.get("metadata") or {}
        snippet = (meta.get("text") or "")[:80]
        logger.info("  %s. id=%s score=%.4f text=%r", rank, h["id"], h["score"], snippet)

    stats = pine.index.describe_index_stats()
    logger.info(
        "Статистика индекса: dimension=%s, всего векторов=%s, namespaces=%s",
        stats.dimension,
        stats.total_vector_count,
        list((stats.namespaces or {}).keys()),
    )
    ns_stats = (stats.namespaces or {}).get(DEMO_NAMESPACE)
    if ns_stats is not None:
        vc = getattr(ns_stats, "vector_count", None)
        logger.info("  namespace %r: векторов=%s", DEMO_NAMESPACE, vc)

    print("\n--- Результат поиска (кратко) ---")
    for h in hits:
        print(f"id={h['id']!r} score={h['score']:.4f}")
    print(f"--- Статистика: total_vector_count={stats.total_vector_count} ---")
    return 0


if __name__ == "__main__":
    sys.exit(main())
