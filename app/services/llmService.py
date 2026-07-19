from __future__ import annotations
from ollama import Client

class LLMService:
	def __init__(self , client_host :str, model :str ):

		self.client = Client(host=client_host)
		self.model = model
	def chat (self , model :str , messages:list[dict]):
		return self.client.chat( model=self.model , messages = messages )