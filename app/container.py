from app.core.config import get_settings
from app.services.chunkingService import get_chunker , ChunkingService
from app.services.embeddingService import get_embedder
from app.services.fileProcessService import FileProcessor
from app.services.promptService import PromptBuilderService
from app.services.storageService import StorageService , StorageConfig
from app.services.searchStrategy import get_search_strategy
from app.services.llmService import LLMService
from app.pipelines.ingestionPipeline import IngestionPipeline
from app.pipelines.queryPipeline import QueryPipeline
class AppContainer:
	def __init__(self ):
		settings = get_settings()
	# ----file processor ----
		fileProcessor  = FileProcessor()
	# ----chunking service ----
		match settings.CHUNKING_STRATEGY:
		
			# here i only need to intialize chunking service
			#   
			case "title" | "recursive":
				chunker  = get_chunker(strategy=settings.CHUNKING_STRATEGY ,chunk_size = settings.CHUNK_SIZE , chunk_overlap = settings.CHUNK_OVERLAP)
			case "semantic":
				chunker = get_chunker(strategy=settings.CHUNKING_STRATEGY ,buffer_size = settings.SEMANTIC_CHUNKING_BUFFER_SIZE , add_start_index = settings.SEMANTIC_CHUNKING_ADD_START_INDEX)
			case _:
				raise TypeError(f"following chunking strategy ({settings.CHUNKING_STRATEGY}) is not defined")
		chunkingService = ChunkingService(chunker=chunker)
	#---- Storage Service---- 
		storageService = StorageService(StorageConfig(pinecone_key=settings.PINECONE_KEY , index_name=settings.PINECONE_INDEX_NAME , dimension=settings.EMBEDDING_DIMENSION , batch_size=settings.PINECONE_BATCH_SIZE , metric  = settings.PINECONE_METRIC , cloud=settings.PINECONE_CLOUD , region=settings.PINECONE_REGION))
	# ----Embedding Service & Search Service ----
		match settings.EMBEDDING_STRATEGY:
			# here i can intialize both embedding, storage and search service 
			case "dense": 
				embedder   = get_embedder(strategy=settings.EMBEDDING_STRATEGY  , model_name = settings.EMBEDDING_MODEL )
				searchStrategy = get_search_strategy(strategy="dense")
				
			case "hybrid":
				dense_embedder  = get_embedder(strategy="dense" , model_name = settings.EMBEDDING_MODEL )
				sparse_embedder = get_embedder(strategy= "sparse" , max_seq_len = settings.EMBEDDING_SPARSE_SPLADE_MAX_SEQ_LEN)
				embedder = get_embedder(strategy=settings.EMBEDDING_STRATEGY ,dense_embedder = dense_embedder , sparse_embedder = sparse_embedder )
				searchStrategy =get_search_strategy(strategy="hybrid" , alpha = settings.SEARCH_ALPHA)
			case _:
				raise TypeError(f"following embedding strategy ({settings.EMBEDDING_STRATEGY}) is not defined")
		promptBuilder  = PromptBuilderService(threshold_score=settings.CONTEXT_RELEVANCE_SCORE)
		llmService  = LLMService(client_host=settings.LLM_CLIENT_HOST , model=settings.LLM_MODEL)
		
		# ----inject Pipeline----
		self.injestPipeline  = IngestionPipeline(fileProcessor=fileProcessor , chunkingService=chunkingService , embedder=embedder , storage=storageService , )

		# ---- query Pipline --
		self.queryPipeline = QueryPipeline(embedder=embedder , promptService=promptBuilder , storage=storageService , llmService=llmService,llmModel=settings.LLM_MODEL , searchStrategy=searchStrategy ,top_k=settings.TOP_K)


		
		
			
		

				