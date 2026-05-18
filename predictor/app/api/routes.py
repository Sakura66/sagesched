"""FastAPI 路由：/predict、/ingest。"""

import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query

from app.models.schemas import (
    BatchIngestRequest,
    BatchIngestResponse,
    IngestRequest,
    IngestResponse,
    PredictRequest,
    PredictResponse,
)
from app.storage.database import prompt_hash
from app.services.normalization import normalize_prompt
from app.services.token_counter import count_prompt_tokens

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/models")
def list_models():
    """查看所有已注册 model 的 profile 状态（phase、sample 数、bucket 边界等）。"""
    from app.main import get_model_registry
    registry = get_model_registry()
    return {"models": registry.list_profiles()}


def get_predictor():
    from app.main import get_workload_predictor

    return get_workload_predictor()


def get_db():
    from app.main import get_history_db

    return get_history_db()


def get_faiss():
    from app.main import get_faiss_store_dep

    return get_faiss_store_dep()


def get_embedder():
    from app.main import get_embedder_dep

    return get_embedder_dep()


def _predict_response_from_dict(out: dict[str, Any]) -> PredictResponse:
    """保证字段齐全以通过 Pydantic 校验。"""
    base = dict(out)
    if "confidence_score" not in base:
        base["confidence_score"] = 0.2
    if "fallback_level" not in base:
        base["fallback_level"] = "heuristic_prior"
    for k in ("predicted_cost_p50", "predicted_cost_p90", "predicted_cost_p95"):
        if k not in base:
            base[k] = 0.0
    return PredictResponse(**base)


@router.post(
    "/predict",
    response_model=PredictResponse,
    response_model_exclude_none=True,
)
def predict(
    body: PredictRequest,
    predictor: Annotated[object, Depends(get_predictor)],
    include_distribution_summary: bool = Query(
        False,
        description="为 true 时额外返回 output/cost 分布摘要（直方图与分位数）",
    ),
):
    """Fail-open：`WorkloadPredictor.predict` 内部已回退启发式，正常返回 200。"""
    out = predictor.predict(
        body, include_distribution_summary=include_distribution_summary
    )
    return _predict_response_from_dict(out)


@router.post("/ingest", response_model=IngestResponse)
def ingest(
    body: IngestRequest,
    db: Annotated[object, Depends(get_db)],
    store: Annotated[object, Depends(get_faiss)],
    embedder: Annotated[object, Depends(get_embedder)],
):
    from app.main import get_settings_dep

    cfg = get_settings_dep()
    prompt_tokens, _ = count_prompt_tokens(body.prompt, body.model)
    ph = prompt_hash(body.prompt)

    row_id = db.insert_history(
        prompt=body.prompt,
        prompt_hash=ph,
        prompt_tokens=prompt_tokens,
        max_tokens=body.max_tokens,
        temperature=body.temperature,
        provider=body.provider,
        model=body.model,
        stream=body.stream,
        task_type=body.task_type,
        output_tokens=body.output_tokens,
        ttft_ms=body.ttft_ms,
        total_latency_ms=body.total_latency_ms,
        success=body.success,
        timeout=body.timeout,
        tenant_id=body.tenant_id,
    )

    # v4: 同时更新 model profile（per-model FAISS + stats）
    from app.main import get_model_registry
    registry = get_model_registry()

    indexed = True
    try:
        # 更新 legacy 全局 FAISS（向后兼容）
        vec = embedder.embed(normalize_prompt(body.prompt))
        store.add(row_id, vec)
        if cfg.faiss_autosave:
            store.save()

        # 更新 per-model profile
        registry.ingest(
            model_name=body.model,
            row_id=row_id,
            prompt=body.prompt,
            output_tokens=body.output_tokens,
            autosave=cfg.faiss_autosave,
        )

        # v5: 更新 model 统计 + 按需 retrain
        from app.main import get_output_model, train_output_model_from_db
        omodel = get_output_model()
        omodel.update_model_stats(body.model, body.output_tokens)
        if omodel.mark_new_sample():
            train_output_model_from_db(db, omodel)
    except Exception as e:
        indexed = False
        logger.exception(
            "ingest: FAISS/embedding failed for id=%s (row persisted): %s", row_id, e
        )

    logger.info(
        "ingest id=%s model=%s prompt_tokens=%s output_tokens=%s indexed=%s",
        row_id,
        body.model,
        prompt_tokens,
        body.output_tokens,
        indexed,
    )
    return IngestResponse(
        id=row_id,
        message="ok" if indexed else "ok_but_not_indexed",
        faiss_indexed=indexed,
    )


@router.post("/ingest/batch", response_model=BatchIngestResponse)
def ingest_batch(
    body: BatchIngestRequest,
    db: Annotated[object, Depends(get_db)],
    store: Annotated[object, Depends(get_faiss)],
    embedder: Annotated[object, Depends(get_embedder)],
):
    """批量 ingest，减少 SDK 的 HTTP 请求次数。"""
    from app.main import get_settings_dep, get_model_registry, get_output_model, train_output_model_from_db

    cfg = get_settings_dep()
    registry = get_model_registry()
    omodel = get_output_model()

    ids: list[int] = []
    failed = 0

    for item in body.items:
        try:
            prompt_tokens, _ = count_prompt_tokens(item.prompt, item.model)
            ph = prompt_hash(item.prompt)
            row_id = db.insert_history(
                prompt=item.prompt, prompt_hash=ph, prompt_tokens=prompt_tokens,
                max_tokens=item.max_tokens, temperature=item.temperature,
                provider=item.provider, model=item.model, stream=item.stream,
                task_type=item.task_type, output_tokens=item.output_tokens,
                ttft_ms=item.ttft_ms, total_latency_ms=item.total_latency_ms,
                success=item.success, timeout=item.timeout, tenant_id=item.tenant_id,
            )
            ids.append(row_id)

            try:
                vec = embedder.embed(normalize_prompt(item.prompt))
                store.add(row_id, vec)
                registry.ingest(
                    model_name=item.model, row_id=row_id,
                    prompt=item.prompt, output_tokens=item.output_tokens,
                    autosave=False,
                )
                omodel.update_model_stats(item.model, item.output_tokens)
                omodel.mark_new_sample()
            except Exception as e:
                logger.warning("batch ingest: index failed for id=%s: %s", row_id, e)
        except Exception as e:
            failed += 1
            logger.warning("batch ingest: insert failed: %s", e)

    # 批量结束后统一 save + retrain
    if ids:
        try:
            if cfg.faiss_autosave:
                store.save()
            if omodel.mark_new_sample():
                train_output_model_from_db(db, omodel)
        except Exception:
            pass

    logger.info("batch ingest: accepted=%d failed=%d", len(ids), failed)
    return BatchIngestResponse(accepted=len(ids), failed=failed, ids=ids)
