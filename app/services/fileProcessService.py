from pathlib import Path
import pymupdf4llm
from langchain_core.documents import Document
UPLOAD_DIR = Path("upload")
class FileProcessor:
	def __init__(self ):
		pass
	def process(self , file_path: str)->list[Document]:
		if not Path(file_path).is_file():
			raise TypeError(f"file path ({file_path}) is not file. file path of existing recommended")
		file = Path(file_path)
		pages  = pymupdf4llm.to_markdown(doc = file_path,page_chunks =True  ,  write_images=True,image_path=str(UPLOAD_DIR),image_format="png" )
		
		doc = [Document(page_content=page["text"] , metadata = page['metadata'] ) for page in pages if page["text"].strip()]
		return doc
			 
			 