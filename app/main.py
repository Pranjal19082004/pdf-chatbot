from fastapi import FastAPI 
from contextlib import asynccontextmanager
from app.core.config import get_settings
from app.api import upload , chat
from app.container import AppContainer
settings = get_settings()
# ---- lifespan ----
@asynccontextmanager
async def lifespan(app : FastAPI):
	app.state.container = AppContainer()
	yield
# ---- ----
app  = FastAPI(title=settings.APP_NAME , lifespan=lifespan)
app.include_router(upload.router)
app.include_router(chat.router)