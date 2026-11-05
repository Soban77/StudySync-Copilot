import secrets

from fastapi import Header, HTTPException

from app.config import SERVICE_API_KEY


async def require_service_key(x_service_key: str = Header(default="")) -> None:
    if not SERVICE_API_KEY or not secrets.compare_digest(x_service_key, SERVICE_API_KEY):
        raise HTTPException(status_code=401, detail="Invalid service credentials")
