from app.services.fileProcessService import FileProcessor
from app.services.chunkingService import ChunkingService
from app.services.embeddingService import Embedder , Embedding 
from app.services.storageService import StorageService
from pathlib import Path
class IngestionPipeline:
	def __init__(self , fileProcessor:FileProcessor , chunkingService:ChunkingService , embedder:Embedder , storage:StorageService):
		self.fileProcessor = fileProcessor
		self.chunkingService = chunkingService
		self.embedder = embedder
		self.storage = storage
	def ingest(self , file_path :str)->int:
		docs  = self.fileProcessor.process(file_path)
		chunked_docs  = self.chunkingService.chunker.split(docs)
		embeddings = self.embedder.embed(chunked_docs)
		return self.storage.store(chunked_docs , embeddings , file_name=Path(file_path).name , file_path=file_path)
