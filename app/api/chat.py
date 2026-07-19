from fastapi import HTTPException, APIRouter
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from app.dependencies import getQueryPipeline
from fastapi import Depends
from app.pipelines.queryPipeline import QueryPipeline

class ChatRequest(BaseModel):
    query: str
router = APIRouter(prefix="/chat")
@router.post("/")
async def chat(payload: ChatRequest , queryPipeline:QueryPipeline = Depends(getQueryPipeline) ):
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="please send a query")
    res= await run_in_threadpool (queryPipeline.query  , question = query)
    return res
