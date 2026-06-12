"""Создание serverless-индекса Pinecone, если его ещё нет в проекте.

Текущий код приложения только **подключается** к индексу по имени; Pinecone не
создаёт индекс автоматически. Запустите этот скрипт один раз после настройки .env:

    python pinecone_create_index.py

Нужны PINECONE_API_KEY, PINECONE_INDEX и PINECONE_DIMENSION (и при необходимости
PINECONE_CLOUD, PINECONE_REGION, PINECONE_METRIC).
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone

from pine import ensure_serverless_index

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    log = logging.getLogger(__name__)

    try:
        created = ensure_serverless_index()
    except ValueError as e:
        log.error("%s", e)
        return 1

    key = (os.getenv("PINECONE_API_KEY") or "").strip()
    index_name = (os.getenv("PINECONE_INDEX") or "").strip()
    pc = Pinecone(api_key=key)
    names = pc.list_indexes().names()
    log.info("Индексы в проекте: %s", names)

    if created:
        log.info("Индекс %r создан и готов к записи.", index_name)
    else:
        log.info(
            "Индекс %r уже существует — новый не создавался. "
            "Проверьте консоль Pinecone и выбранный проект/API-ключ.",
            index_name,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
