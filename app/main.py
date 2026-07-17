from fastapi import FastAPI , UploadFile , File
from app.core.config import get_settings
from app.api import upload , chat

settings = get_settings()
app  = FastAPI(title=settings.APP_NAME)
app.include_router(upload.router)
app.include_router(chat.router)
@app.get("/")
def simple():
	return {
		"res": "ok"
	}

