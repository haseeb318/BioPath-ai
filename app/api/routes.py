from fastapi import APIRouter

router = APIRouter()


@router.get("/", tags=["general"])
def root() -> dict[str, str]:
    return {
        "name": "BioPath",
        "description": "Your AI-powered adaptive biology learning assistant.",
        "status": "running",
    }


@router.get("/health", tags=["general"])
def health() -> dict[str, str]:
    return {"status": "ok"}
