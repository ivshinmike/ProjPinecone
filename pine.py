"""Клиент Pinecone: подключение к индексу и операции с векторами."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from pinecone.db_data.types import VectorTypedDict

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")


def _resolve_pinecone_credentials(
    index_name: str | None,
    api_key: str | None,
) -> tuple[str, str]:
    raw_key = api_key if api_key is not None else os.environ.get("PINECONE_API_KEY")
    raw_name = index_name if index_name is not None else os.environ.get("PINECONE_INDEX")
    key = (raw_key or "").strip()
    name = (raw_name or "").strip()
    if not key:
        raise ValueError("Нужен api_key или непустая переменная PINECONE_API_KEY")
    if not name:
        raise ValueError("Нужен index_name или непустая переменная PINECONE_INDEX")
    return key, name


def ensure_serverless_index(
    *,
    index_name: str | None = None,
    api_key: str | None = None,
    dimension: int | None = None,
    metric: str | None = None,
    cloud: str | None = None,
    region: str | None = None,
    wait_timeout_sec: int | None = 600,
) -> bool:
    """Создаёт serverless-индекс в проекте Pinecone, если его ещё нет.

    Имя и ключ берутся из аргументов или из ``PINECONE_INDEX`` / ``PINECONE_API_KEY``.
    Размерность и регион — из аргументов или ``PINECONE_DIMENSION`` (обязательна
    для нового индекса), ``PINECONE_METRIC`` (по умолчанию cosine), ``PINECONE_CLOUD``,
    ``PINECONE_REGION``.

    Pinecone **не создаёт** индекс сам при ``PineconeVectorClient()`` — только
    открывает существующий. Эту функцию нужно вызвать один раз (или создать индекс
    вручную в консоли https://app.pinecone.io ).

    Args:
        index_name: Имя индекса (строчные буквы, цифры, дефисы; не длиннее 45 символов).
        api_key: API-ключ проекта.
        dimension: Размер вектора; должен совпадать с эмбеддингами (например 1536 для
            OpenAI ``text-embedding-3-small``).
        metric: ``cosine``, ``dotproduct`` или ``euclidean``.
        cloud: ``aws``, ``gcp`` или ``azure``.
        region: Регион serverless (должен быть доступен вашему проекту).
        wait_timeout_sec: Сколько секунд ждать готовности индекса (``None`` — бесконечно).

    Returns:
        ``True``, если индекс был **создан** в этом вызове; ``False``, если с таким
        именем индекс уже существовал.

    Raises:
        ValueError: Нет ключей/имени, или для нового индекса не задана размерность.
        Ошибки API Pinecone при создании — из SDK.
    """
    key, name = _resolve_pinecone_credentials(index_name, api_key)

    dim_str = (
        str(dimension) if dimension is not None else (os.getenv("PINECONE_DIMENSION") or "").strip()
    )
    if not dim_str:
        raise ValueError(
            "Для создания индекса укажите dimension=... или переменную PINECONE_DIMENSION "
            "(например 1536 под text-embedding-3-small)"
        )
    dim = int(dim_str)
    metric_eff = (metric or os.getenv("PINECONE_METRIC") or "cosine").strip()
    cloud_eff = (cloud or os.getenv("PINECONE_CLOUD") or "aws").strip().lower()
    region_eff = (region or os.getenv("PINECONE_REGION") or "us-east-1").strip()

    pc = Pinecone(api_key=key)
    if pc.has_index(name):
        return False

    pc.create_index(
        name=name,
        dimension=dim,
        metric=metric_eff,
        spec=ServerlessSpec(cloud=cloud_eff, region=region_eff),
        timeout=wait_timeout_sec,
    )
    return True


class PineconeVectorClient:
    """Обёртка над индексом Pinecone для upsert, fetch, query и delete.

    При инициализации создаётся клиент ``Pinecone`` и объект индекса ``Index``
    для **уже существующего** индекса. Новый индекс в облаке не создаётся —
    используйте ``ensure_serverless_index()`` или консоль Pinecone. Ключ и имя
    задаются явно или через ``PINECONE_API_KEY`` и ``PINECONE_INDEX``.

    Атрибуты:
        index: Низкоуровневый клиент индекса Pinecone (тот же интерфейс, что
            возвращает ``Pinecone.Index``), для вызовов методов SDK вне обёртки.
    """

    def __init__(
        self,
        index_name: str | None = None,
        api_key: str | None = None,
        *,
        pool_threads: int = 30,
        connection_pool_maxsize: int = 30,
    ) -> None:
        """Подключается к Pinecone и открывает индекс по имени.

        Args:
            index_name: Имя индекса в проекте Pinecone. Если ``None`` —
                берётся ``os.environ["PINECONE_INDEX"]``.
            api_key: Ключ API Pinecone. Если ``None`` —
                берётся ``os.environ["PINECONE_API_KEY"]``.
            pool_threads: Число потоков HTTP-клиента индекса (рекомендуется >1
                при нагрузке без gRPC).
            connection_pool_maxsize: Максимум закэшированных HTTP-соединений.

        Raises:
            ValueError: Если не заданы непустые ``api_key`` / ``index_name`` и
                соответствующие переменные окружения пусты или отсутствуют.

        Side effects:
            Создаёт сетевой клиент; реальные запросы выполняются при вызовах
            методов индекса (upsert, query и т.д.).
        """
        key, name = _resolve_pinecone_credentials(index_name, api_key)

        self._pc = Pinecone(api_key=key)
        self.index = self._pc.Index(
            name=name,
            pool_threads=pool_threads,
            connection_pool_maxsize=connection_pool_maxsize,
        )

    def upsert(
        self,
        vectors: Sequence[VectorTypedDict],
        *,
        namespace: str | None = None,
        batch_size: int | None = None,
        **kwargs: Any,
    ) -> Any:
        """Записывает или обновляет векторы в индексе (upsert).

        Args:
            vectors: Список записей в формате Pinecone ``VectorTypedDict``:
                обязательны ``id`` и ``values``; ``metadata``, ``sparse_values`` —
                по необходимости.
            namespace: Логическое пространство имён внутри индекса. ``None`` —
                не передавать в запрос (поведение по умолчанию Pinecone).
            batch_size: Необязательный размер чанка при отправке (если поддерживается
                версией SDK).
            **kwargs: Дополнительные аргументы SDK (например, ``show_progress``).

        Returns:
            Ответ Pinecone на операцию upsert (объект с полями вроде ``upserted_count``
            в зависимости от версии SDK).

        Raises:
            Ошибки сети и API Pinecone пробрасываются из SDK.
        """
        opts: dict[str, Any] = dict(kwargs)
        if namespace is not None:
            opts["namespace"] = namespace
        if batch_size is not None:
            opts["batch_size"] = batch_size
        return self.index.upsert(vectors=list(vectors), **opts)

    def upsert_vectors(
        self,
        vectors: Sequence[VectorTypedDict],
        *,
        namespace: str | None = None,
        batch_size: int | None = None,
        **kwargs: Any,
    ) -> Any:
        """Записывает или обновляет векторы в индексе (алиас :meth:`upsert`).

        Одна и та же операция Pinecone ``upsert``: новые ``id`` добавляются,
        уже существующие — перезаписываются.

        Пример:

        .. code-block:: python

            from pine import PineconeVectorClient

            client = PineconeVectorClient()
            embedding = model.encode("Пример текста")  # list[float], len == dimension индекса

            client.upsert_vectors(
                [
                    {
                        "id": "doc-1",
                        "values": embedding,
                        "metadata": {"title": "Пример", "source": "test"},
                    }
                ],
                namespace="my-namespace",
            )

        Args:
            vectors: Список записей с ``id``, ``values`` и опционально ``metadata``.
            namespace: Namespace внутри индекса (необязательно).
            batch_size: Размер батча при массовой загрузке.
            **kwargs: Доп. параметры SDK (например ``show_progress=False``).

        Returns:
            Ответ Pinecone на upsert (структура зависит от версии SDK).
        """
        return self.upsert(vectors, namespace=namespace, batch_size=batch_size, **kwargs)

    def fetch(
        self,
        ids: Sequence[str],
        *,
        namespace: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Читает векторы по идентификаторам (fetch).

        Args:
            ids: Список строковых id векторов в индексе.
            namespace: Namespace Pinecone; ``None`` — значение по умолчанию API.
            **kwargs: Дополнительные параметры SDK для ``fetch``.

        Returns:
            Объект ответа ``fetch``: словарь/модель с полем ``vectors`` —
            найденные векторы (значения и метаданные при наличии).

        Raises:
            Ошибки сети и API Pinecone — из SDK.
        """
        opts: dict[str, Any] = dict(kwargs)
        if namespace is not None:
            opts["namespace"] = namespace
        return self.index.fetch(ids=list(ids), **opts)

    def query(
        self,
        vector: Sequence[float],
        top_k: int,
        *,
        namespace: str | None = None,
        filter: Mapping[str, Any] | None = None,
        include_values: bool = False,
        include_metadata: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Ищет ближайшие векторы по эмбеддингу запроса (query).

        Args:
            vector: Вектор запроса; длина должна совпадать с ``dimension`` индекса.
            top_k: Сколько ближайших соседей вернуть.
            namespace: Namespace для ограничения поиска; ``None`` — по умолчанию.
            filter: Фильтр по метаданным в синтаксисе Pinecone.
            include_values: Включать ли значения найденных векторов в ответ.
            include_metadata: Включать ли метаданные совпадений.
            **kwargs: Прочие параметры SDK (например, ``sparse_vector``).

        Returns:
            Объект результата запроса с полем ``matches`` (список совпадений со
            score, id и опционально values/metadata).

        Raises:
            Ошибки сети и API Pinecone — из SDK.
        """
        opts: dict[str, Any] = {
            "vector": list(vector),
            "top_k": top_k,
            "include_values": include_values,
            "include_metadata": include_metadata,
            **kwargs,
        }
        if namespace is not None:
            opts["namespace"] = namespace
        if filter is not None:
            opts["filter"] = dict(filter)
        return self.index.query(**opts)

    def search_vectors(
        self,
        query_vector: Sequence[float],
        top_k: int = 10,
        include_metadata: bool = True,
        filter_dict: Mapping[str, Any] | None = None,
        *,
        namespace: str | None = None,
        include_values: bool = False,
    ) -> list[dict[str, Any]]:
        """Поиск ближайших векторов; результат — список словарей (удобно для логов/JSON).

        Обёртка над :meth:`query`: те же параметры Pinecone, но возвращает
        ``list[dict]`` с полями ``id``, ``score``, при необходимости ``metadata`` и ``values``.

        Args:
            query_vector: Вектор запроса (длина = ``dimension`` индекса).
            top_k: Число ближайших соседей.
            include_metadata: Включать метаданные совпадений.
            filter_dict: Фильтр по метаданным Pinecone (как в :meth:`query`: ``filter``).
            namespace: Namespace индекса.
            include_values: Включать значения найденных векторов (тяжелее по трафику).

        Returns:
            Список словарей вида ``{"id": str, "score": float, "metadata"?: dict, "values"?: list}``.
        """
        resp = self.query(
            list(query_vector),
            top_k,
            namespace=namespace,
            filter=filter_dict,
            include_values=include_values,
            include_metadata=include_metadata,
        )
        rows: list[dict[str, Any]] = []
        for m in resp.matches or []:
            sc = getattr(m, "score", None)
            row: dict[str, Any] = {"id": m.id, "score": float(sc) if sc is not None else 0.0}
            if include_metadata and getattr(m, "metadata", None) is not None:
                meta = m.metadata
                row["metadata"] = dict(meta) if meta is not None else {}
            if include_values and getattr(m, "values", None) is not None and m.values is not None:
                row["values"] = list(m.values)
            rows.append(row)
        return rows

    def delete(
        self,
        ids: Sequence[str] | None = None,
        *,
        delete_all: bool = False,
        namespace: str | None = None,
        filter: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Удаляет векторы по id, по фильтру или все в namespace.

        Args:
            ids: Список id для удаления. Игнорируется, если задан ``delete_all``.
            delete_all: Если ``True``, удалить все векторы в указанном namespace
                (опасная операция; проверьте namespace).
            namespace: Namespace; для ``delete_all`` обычно задаётся явно.
            filter: Удаление по фильтру метаданных (если поддерживает индекс/SDK).
            **kwargs: Дополнительные параметры SDK.

        Returns:
            Ответ Pinecone на операцию удаления (структура зависит от версии SDK).

        Raises:
            ValueError: Если не указан ни один критерий удаления.
            Ошибки API/сети — из SDK.
        """
        opts: dict[str, Any] = dict(kwargs)
        if namespace is not None:
            opts["namespace"] = namespace
        if filter is not None:
            opts["filter"] = dict(filter)
        if delete_all:
            opts["delete_all"] = True
            return self.index.delete(**opts)
        if ids:
            opts["ids"] = list(ids)
            return self.index.delete(**opts)
        if filter is not None:
            return self.index.delete(**opts)
        raise ValueError("Укажите ids, delete_all=True или filter для удаления")


class PineconeClient:
    """Простой фасад в стиле учебных примеров: сначала ``connect_to_index``, затем операции с данными.

    Оборачивает :func:`ensure_serverless_index` и :class:`PineconeVectorClient`. Все методы
    экземпляра (``upsert_vectors``, ``search_vectors``, ``fetch``, …) делегируются клиенту
    данных после успешного ``connect_to_index``.
    """

    def __init__(self) -> None:
        self._inner: PineconeVectorClient | None = None

    def connect_to_index(
        self,
        index_name: str,
        *,
        dimension: int,
        metric: str | None = None,
        cloud: str | None = None,
        region: str | None = None,
        wait_timeout_sec: int | None = 600,
    ) -> None:
        """Создаёт serverless-индекс при отсутствии и подключается к нему.

        Args:
            index_name: Имя индекса (строчные буквы, цифры, дефисы), например ``test-index``.
            dimension: Размерность векторов (для ``text-embedding-3-small`` обычно 1536).
            metric: Метрика расстояния (по умолчанию из ``PINECONE_METRIC`` / ``cosine``).
            cloud: Облако serverless (по умолчанию из env / ``aws``).
            region: Регион (по умолчанию из env / ``us-east-1``).
            wait_timeout_sec: Ожидание готовности индекса после создания (секунды).

        Raises:
            ValueError: Нет ``PINECONE_API_KEY`` и т.п.
        """
        ensure_serverless_index(
            index_name=index_name,
            dimension=dimension,
            metric=metric,
            cloud=cloud,
            region=region,
            wait_timeout_sec=wait_timeout_sec,
        )
        self._inner = PineconeVectorClient(index_name=index_name)

    @property
    def index(self) -> Any:
        if self._inner is None:
            raise RuntimeError("Сначала вызовите connect_to_index(...)")
        return self._inner.index

    def __getattr__(self, name: str) -> Any:
        if self._inner is None:
            raise RuntimeError("Сначала вызовите connect_to_index(...)")
        return getattr(self._inner, name)
