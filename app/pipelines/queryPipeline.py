from app.services.embeddingService import Embedder
from app.services.promptService import PromptBuilderService
from app.services.storageService import StorageService , SearchMatch 
from app.services.searchStrategy import SearchStrategy
from app.services.llmService import LLMService
class QueryPipeline:
	def __init__(self , embedder :Embedder, promptService :PromptBuilderService, storage:StorageService ,llmService :LLMService ,  searchStrategy:SearchStrategy , llmModel:str , top_k =5 ):
		self.embedder = embedder
		self.promptService  =promptService
		self.storage = storage
		self.llmService = llmService
		self.strategy = searchStrategy
		self.top_k = top_k
		self.llmModel = llmModel
	def query( self , question:str , metadata_filter= None  )->str:
		embedding = self.embedder.embed_query(query = question)
		context = self.storage.search(strategy=self.strategy , query_embedding=embedding, metadata_filter=metadata_filter ,top_k=self.top_k)
		if not context:
			return "No relevant document found."
		if not (isinstance(context ,list  ) and isinstance(context[0] , SearchMatch)):
			raise TypeError("context should be of type lis[SearchMatch]")
		if not self.promptService.has_relevant_context(contexts=context):
			return "I don't know based on the provided document."
		prompt  = self.promptService.build_prompt(contexts=context , query= question   )
		response  = self.llmService.chat(model=self.llmModel , messages=[{"role":"user" , "content":prompt}])
		return response["message"]["content"]


