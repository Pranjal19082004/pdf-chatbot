from fastapi import APIRouter  , UploadFile , File , HTTPException
from fastapi.concurrency import run_in_threadpool
import shutil
from pathlib import Path
from fastapi import Depends
from app.dependencies import getInjectionPipeline  
from typing import TYPE_CHECKING
from app.pipelines.ingestionPipeline import IngestionPipeline

UPLOAD_DIR  = Path("uploads/")
router  = APIRouter(prefix="/upload")
@router.post("/")
async def upload_file(file : UploadFile  = File(...) , injestionPipeline: IngestionPipeline= Depends(getInjectionPipeline)):
	if file.content_type != "application/pdf":
		raise HTTPException(
			status_code=400 , detail="Invalid file type"
		)
	# ----save the file ----
	try:
		UPLOAD_DIR.mkdir(parents=True , exist_ok=True)
		filePath  = UPLOAD_DIR/file.filename 
		with open(UPLOAD_DIR/file.filename , "wb") as f:
			shutil.copyfileobj(file.file , f)
	except Exception as e:
		print(e)
		raise HTTPException(status_code=400 ,detail="file cant be saved" )
	return await run_in_threadpool( injestionPipeline.ingest , file_path=str(filePath))



