import os
import uuid
from fastapi import APIRouter  , UploadFile , File , HTTPException
import shutil
from pathlib import Path
import pymupdf4llm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv
from app.core.config import get_settings

load_dotenv()
setting  = get_settings()
pinecone_key = os.getenv('PINECONE_KEY')
pc  = Pinecone(api_key  = pinecone_key)
INDEX_NAME  = setting.PINECONE_INDEX_NAME
if not pc.has_index(INDEX_NAME):
    pc.create_index(
        name=INDEX_NAME,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),  # pick your region
    )
index   = pc.Index(INDEX_NAME)
model =  SentenceTransformer(setting.EMBEDDING_MODEL)

UPLOAD_DIR  = Path("uploads/")

router  = APIRouter(prefix="/upload")
@router.post("/")
async def upload_file(file : UploadFile  = File(...)):
	if file.content_type != "application/pdf":
		raise HTTPException(
			status_code=400 , detail="Invalid file type"
		)
	# ----save the file ----
	UPLOAD_DIR.mkdir(parents=True , exist_ok=True)
	with open(UPLOAD_DIR/file.filename , "wb") as f:
		shutil.copyfileobj(file.file , f)
	# ---- extract the pages ----
	pages  = pymupdf4llm.to_markdown(doc = str(UPLOAD_DIR/file.filename),page_chunks =True  ,  write_images=True,image_path=str(UPLOAD_DIR),image_format="png" )
	for page in pages :
		print(f"{page}\n\n\n")
	doc = [Document(page_content=page["text"] , metadata = page['metadata'] ) for page in pages if page["text"].strip()]

	# ---- chunking ----
	splitter = RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50,length_function=len)
	chunks   = splitter.split_documents( documents=doc ) 
	if not chunks : 
		raise HTTPException( status = 422, detail="no extractable text is found ")

	# ---- embedding ----
	texts = [chunk.page_content for chunk  in chunks ]
	embeddings  = model.encode(texts , show_progress_bar=True , normalize_embeddings=True )
	# ---- converting embeddings in vector with flat and serializable metadata
	vectors = []
	for i  , (chunk ,embedding  ) in enumerate(zip(chunks ,embeddings )):
		vectors.append({
			"id":f"{file.filename}-{i}-{uuid.uuid4().hex[:8]}",
			"values":embedding.tolist(), 
			"metadata":{
				"text":chunk.page_content,
				"source":file.filename,
				"page":chunk.metadata.get("page" , -1),
				"chunk_index":i
			}
		})
	BATCH_SIZE = 100
	for start in range(0 , len(vectors) , BATCH_SIZE):
		index.upsert(vectors = vectors[start:start+BATCH_SIZE])

	# saving in repositories 
	return {"file-name": file.filename , "chunks_indexed":len(vectors) }