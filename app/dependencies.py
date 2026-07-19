from fastapi import Request
from app.pipelines.ingestionPipeline import IngestionPipeline
from app.pipelines.queryPipeline import QueryPipeline
def getInjectionPipeline(request :Request)->IngestionPipeline:return request.app.state.container.injestPipeline
def getQueryPipeline(request :Request)->QueryPipeline:return request.app.state.container.queryPipeline
