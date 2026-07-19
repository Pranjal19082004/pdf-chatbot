from functools import lru_cache
from pydantic_settings import BaseSettings , SettingsConfigDict
from typing import Literal
class Settings(BaseSettings):
    APP_NAME: str = "PDF Chatbot"
    APP_VERSION: str = "1.0.0"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    PINECONE_KEY:str
    PINECONE_INDEX_NAME:str 
    PINECONE_BATCH_SIZE:int = 100
    PINECONE_METRIC:Literal["cosine" , "dotproduct"] = "dotproduct"
    PINECONE_CLOUD:str = "aws"
    PINECONE_REGION:str = "us-east-1"
    
    SEARCH_STRATEGY :Literal["dense" , "hybrid"]= "hybrid"
    SEARCH_ALPHA :float = 0.5
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION :int  = 384
    CONTEXT_RELEVANCE_SCORE:float = 0.3
    LLM_MODEL: str = "llama3.2:latest"
    LLM_CLIENT_HOST:str = "http://localhost:11434"
    TOP_K: int = 5
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 150
    
    METADATA_PATH: str = "storage/metadata/metadata.db"
    UPLOAD_DIR: str = "uploads"
    LOG_LEVEL: str = "INFO"
    
    CHUNKING_STRATEGY:Literal["recursive" , "semantic" , "title"] = "title"
    SEMANTIC_CHUNKING_BUFFER_SIZE:int =1
    SEMANTIC_CHUNKING_ADD_START_INDEX:bool  = True
    EMBEDDING_STRATEGY:Literal["dense" ,"hybrid" ] = "hybrid"
    EMBEDDING_SPARSE_SPLADE_MAX_SEQ_LEN:int = 512
    
    model_config = SettingsConfigDict(env_file=".env" , case_sensitive=True)
@lru_cache
def get_settings()->Settings:
    return Settings()