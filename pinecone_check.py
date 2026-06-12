"""Проверка Pinecone: статистика индекса, upsert, fetch, query, delete.

Запуск из каталога проекта с активированным .venv:

    python pinecone_check.py

Переменные окружения (или .env рядом со скриптом):

    PINECONE_API_KEY, PINECONE_INDEX — обязательно;
    PINECONE_CHECK_NAMESPACE — необязательно, по умолчанию ``pinecone-check``.
"""

from __future__ import annotations

import logging
import os
import sys

from pine import PineconeVectorClient

logger = logging.getLogger(__name__)

TEST_VECTOR_ID = "pinecone-smoke-test"


def _sample_vector(dimension: int) -> list[float]:
    """Вектор фиксированной размерности для теста (не нулевой)."""
    return [((i % 11) - 5) * 0.02 for i in range(dimension)]


def main() -> int:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ns = os.getenv("PINECONE_CHECK_NAMESPACE", "pinecone-check").strip() or "pinecone-check"

    try:
        client = PineconeVectorClient()
    except ValueError as e:
        logger.error("%s Заполните PINECONE_API_KEY и PINECONE_INDEX в .env.", e)
        return 1

    stats = client.index.describe_index_stats()
    dim = int(stats.dimension)
    logger.info("Индекс: dimension=%s, всего векторов=%s", dim, stats.total_vector_count)
    if ns in (stats.namespaces or {}):
        logger.info("В namespace %r сейчас векторов: %s", ns, stats.namespaces[ns].vector_count)

    vec = _sample_vector(dim)
    client.upsert(
        [{"id": TEST_VECTOR_ID, "values": vec, "metadata": {"source": "pinecone_check"}}],
        namespace=ns,
    )
    logger.info("Upsert: id=%r, namespace=%r", TEST_VECTOR_ID, ns)

    fetched = client.fetch([TEST_VECTOR_ID], namespace=ns)
    if not fetched.vectors or TEST_VECTOR_ID not in fetched.vectors:
        logger.error("Fetch не вернул вектор %r", TEST_VECTOR_ID)
        return 2
    logger.info("Fetch: ok, размер values=%s", len(fetched.vectors[TEST_VECTOR_ID].values or []))

    queried = client.query(vector=vec, top_k=3, namespace=ns, include_values=False)
    match_ids = [m.id for m in (queried.matches or [])]
    logger.info("Query top_k=3: id совпадений=%s", match_ids)
    if TEST_VECTOR_ID not in match_ids:
        logger.warning("Тестовый id не в топе — возможны другие вектора в namespace.")

    client.delete(ids=[TEST_VECTOR_ID], namespace=ns)
    logger.info("Delete: удалён id=%r", TEST_VECTOR_ID)

    logger.info("Pinecone: проверка завершена успешно.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
