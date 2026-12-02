from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
from app.schemas.pipeline import PipelineContract, RuntimeConfig
from app.services.runtime_report import build_contract, build_runtime

router = APIRouter(prefix="/pipeline", tags=["pipeline"])


@router.get("/contract", response_model=PipelineContract)
def get_contract(settings: Settings = Depends(get_settings)) -> PipelineContract:
    return build_contract(settings)


@router.get("/runtime", response_model=RuntimeConfig)
def get_runtime(settings: Settings = Depends(get_settings)) -> RuntimeConfig:
    return build_runtime(settings)
