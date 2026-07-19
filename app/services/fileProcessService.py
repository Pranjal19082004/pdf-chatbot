from pathlib import Path
import pymupdf4llm
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import Element , Text , Image , FigureCaption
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
			 
class OCRFileProcessor(FileProcessor) :
	def __init__(self):
		super().__init__()
	def process(self , file_path :str):
		if not Path(file_path).is_file():
			pass
		file   = Path(file_path)
		# raw_chunks = partition_pdf(
		# 	filename=str(file) , 
		# 	strategy="fast",  
		# 	infer_table_structure=True , 
		# 	extract_image_block_types=["Image" ,"Figure" ,"Table" ] , 
		# 	extract_image_block_to_payload=True , 
		# 	chunking_strategy=None , 
		# 	extract_image_block_output_dir=UPLOAD_DIR , 
		# )
		raw_chunks = partition_pdf(
			filename=str(file),
			strategy="fast",
			chunking_strategy=None,
			languages=["eng"]
			)

