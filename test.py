"""Тестовый сценарий: промпт → ~100 фраз (как выдача поиска) → список для эмбеддингов → get_vector для Pinecone."""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, TypedDict

from dotenv import load_dotenv
from openai import OpenAI

from pine import PineconeClient, PineconeVectorClient

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

logger = logging.getLogger(__name__)

# Индекс Pinecone «nemo» под text-embedding-3-small
NEMO_INDEX = "nemo"
NEMO_EMBED_DIMENSION = 1536

# Модели (через proxy совместимы с OpenAI API)
CHAT_MODEL = (os.getenv("OPENAI_CHAT_MODEL") or "gpt-4o-mini").strip()
EMBEDDING_MODEL = (os.getenv("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small").strip()
SEARCH_TOPIC = (
    os.getenv("SEARCH_TOPIC") or "автомобили Nissan Juke и история Volkswagen Beetle (Жук)"
).strip()
TARGET_PHRASES = max(1, min(200, int(os.getenv("SEARCH_PHRASES_COUNT", "100"))))

_openai_singleton: OpenAI | None = None

# После запуска ``main()`` сюда попадают фразы из промпта (для эмбеддингов / Pinecone).
PHRASES_FOR_EMBEDDING: list[str] = []


class VectorMetadata(TypedDict, total=False):
    """Метаданные к вектору для Pinecone (произвольные фильтруемые поля — по схеме индекса)."""

    text: str
    model: str
    text_length: int
    kind: str


class PineconeVectorRecord(TypedDict):
    """Шаблон вектора для upsert в Pinecone."""

    id: str
    values: list[float]
    metadata: dict[str, Any]


def make_vector_record(
    *,
    doc_id: str,
    values: list[float],
    metadata: VectorMetadata | dict[str, Any],
) -> PineconeVectorRecord:
    """Сборка записи ``id`` + ``values`` + ``metadata`` для ``upsert`` / ``upsert_vectors``."""
    return {
        "id": doc_id,
        "values": values,
        "metadata": dict(metadata),
    }


def _configure_logging() -> None:
    level_name = (os.getenv("LOG_LEVEL") or "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _make_client() -> OpenAI:
    base_url = (os.getenv("OPENAI_BASE_URL") or "").strip() or None
    if base_url:
        logger.info("Клиент OpenAI: base_url=%s", base_url)
        return OpenAI(base_url=base_url)
    logger.info("Клиент OpenAI: base_url по умолчанию (api.openai.com)")
    return OpenAI()


def _client_openai() -> OpenAI:
    global _openai_singleton
    if _openai_singleton is None:
        _openai_singleton = _make_client()
    return _openai_singleton


def get_vector(text: str) -> list[float]:
    """Эмбеддинг одной строки; вектор для загрузки в Pinecone (upsert).

    Использует ``OPENAI_EMBEDDING_MODEL`` (по умолчанию ``text-embedding-3-small``).
    """
    text_clean = (text or "").strip()
    if not text_clean:
        raise ValueError("get_vector: пустая строка")
    client = _client_openai()
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=text_clean)
    return list(response.data[0].embedding)


def get_embedding(text: str) -> list[float]:
    """То же, что :func:`get_vector`: векторное представление текста для Pinecone."""
    return get_vector(text)


getembedding = get_embedding


def upload_phrases_to_pinecone_index_nemo(phrases: list[str], *, index_name: str = NEMO_INDEX) -> None:
    """Для каждой фразы: id = порядковый номер, metadata с текстом фразы, values = get_embedding(phrase), upsert в Pinecone."""
    pine = PineconeVectorClient(index_name=index_name)
    for i, phrase in enumerate(phrases):
        phrase_clean = (phrase or "").strip()
        if not phrase_clean:
            logger.warning("Пропуск пустой фразы с индексом %s", i)
            continue
        vec = get_embedding(phrase_clean)
        pine.upsert_vectors(
            [
                {
                    "id": str(i),
                    "values": vec,
                    "metadata": {"text": phrase_clean},
                }
            ],
        )
        if (i + 1) % 10 == 0 or i == len(phrases) - 1:
            logger.info("Pinecone upsert: %s / %s (id=%s)", i + 1, len(phrases), i)
    logger.info("Загрузка в индекс %r завершена, обработано позиций: %s", index_name, len(phrases))


def _parse_phrases_json(raw: str) -> list[str]:
    raw = (raw or "").strip()
    # вырезать ```json ... ```
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if fence:
        raw = fence.group(1).strip()
    data = json.loads(raw)
    if isinstance(data, dict) and "phrases" in data:
        items = data["phrases"]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("Ожидался JSON с ключом phrases или массив строк")
    out: list[str] = []
    for x in items:
        if isinstance(x, str) and x.strip():
            out.append(x.strip())
    return out


def fetch_phrases_from_prompt(client: OpenAI, *, topic: str, target_count: int) -> list[str]:
    """Отправляет промпт в чат-модель и получает список фраз (имитация «выборки из поиска»)."""
    sys = (
        "Ты формируешь короткие информационные фразы, как типичные сниппеты из поисковой выдачи: "
        "без номеров списка, каждая фраза — 1–2 предложения, по делу. "
        f"Нужно ровно {target_count} уникальных фраз по теме пользователя."
    )
    user = (
        f"Тема: {topic}\n\n"
        f"Верни строго один JSON-объект вида {{\"phrases\": [\"...\", ...]}} "
        f"с массивом из {target_count} строк. Никакого текста до или после JSON."
    )
    try:
        completion = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": sys},
                {"role": "user", "content": user},
            ],
            temperature=0.5,
            response_format={"type": "json_object"},
        )
    except Exception:
        logger.warning("response_format json_object не поддержан — повтор без него")
        completion = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": sys},
                {"role": "user", "content": user},
            ],
            temperature=0.5,
        )
    content = completion.choices[0].message.content or ""
    phrases = _parse_phrases_json(content)
    if len(phrases) > target_count:
        phrases = phrases[:target_count]
    return phrases


def main() -> None:
    global _openai_singleton
    global PHRASES_FOR_EMBEDDING

    _configure_logging()
    client = _make_client()
    _openai_singleton = client

    logger.info("Чат-модель: %s, эмбеддинги: %s", CHAT_MODEL, EMBEDDING_MODEL)
    logger.info("Тема выборки: %s", SEARCH_TOPIC)

    phrases = fetch_phrases_from_prompt(
        client,
        topic=SEARCH_TOPIC,
        target_count=TARGET_PHRASES,
    )
    PHRASES_FOR_EMBEDDING = phrases
    logger.info("Получено фраз для эмбеддингов: %s", len(phrases))

    if not phrases:
        logger.error("Список фраз пуст — проверьте ответ модели и ключ API.")
        return

    # Пример: первый вектор (остальные — тем же get_vector при загрузке в Pinecone)
    sample_vec = get_vector(phrases[0])
    logger.info("get_vector(первая фраза): dim=%s, превью текста=%r", len(sample_vec), phrases[0][:80])

    print(f"Фраз в списке: {len(phrases)}")
    print(f"Пример [0]: {phrases[0][:120]}...")
    print(f"Размерность вектора [0]: {len(sample_vec)}")

    upload_phrases_to_pinecone_index_nemo(phrases, index_name=NEMO_INDEX)

    # Подключаемся к индексу «nemo» с размерностью 1536 (для text-embedding-3-small)
    pinecone_client = PineconeClient()
    pinecone_client.connect_to_index(NEMO_INDEX, dimension=NEMO_EMBED_DIMENSION)

    # Поиск по вектору: query_vector — список float из get_embedding / getembedding
    query_text = "Какой автомобиль стал символом эпохи хиппи?"
    data = pinecone_client.search_vectors(get_embedding(query_text))
    print("--- vector search (nemo) ---")
    print("Запрос:", query_text)
    print(data)

    # --- Закомментировано: прежний однострочный тест эмбеддинга + make_vector_record ---
    # text = "Пример текста для эмбеддинга"
    # model = "text-embedding-3-small"
    # logger.info("Запрос эмбеддинга: model=%s, длина текста=%s симв.", model, len(text))
    # response = client.embeddings.create(model=model, input=text)
    # vector = list(response.data[0].embedding)
    # meta: VectorMetadata = {
    #     "text": text,
    #     "model": model,
    #     "text_length": len(text),
    #     "kind": "test-embedding",
    # }
    # record = make_vector_record(doc_id="test-doc-1", values=vector, metadata=meta)
    # logger.info("Ответ: размерность вектора=%s", len(vector))
    # logger.info(
    #     "Шаблон записи Pinecone: id=%s, keys(metadata)=%s",
    #     record["id"],
    #     list(record.get("metadata", {})),
    # )
    # print(f"Размерность: {len(record['values'])}")
    # print(f"Первые 5 значений: {record['values'][:5]}")
    # print(f"Метаданные (фрагмент): text={record['metadata'].get('text', '')[:50]!r}...")


if __name__ == "__main__":
    main()
