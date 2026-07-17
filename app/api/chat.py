from fastapi import HTTPException, APIRouter
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from app.core.config import get_settings
from pinecone import Pinecone
from ollama import Client

settings = get_settings()

model = SentenceTransformer(settings.EMBEDDING_MODEL)

pc = Pinecone(api_key=settings.PINECONE_KEY)          # instantiate the client with the API key
index = pc.Index(settings.PINECONE_INDEX_NAME)         # then fetch the index by NAME (add this setting)

client = Client(host=settings.LLM_CLIENT_HOST)
router = APIRouter(prefix="/chat")


class ChatRequest(BaseModel):
    query: str


@router.post("/")
async def chat(payload: ChatRequest):
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="please send a query")

    # ---- embed query ----
    query_embedding = model.encode(query, normalize_embeddings=True).tolist()

    # ---- search nearest neighbours ----
    result = index.query(
        vector=query_embedding,
        top_k=5,
        include_metadata=True,
    )

    matches = result.get("matches", [])
    if not matches:
        return {"res": "I don't know based on the provided document."}

    # ---- prepare context from match metadata ----
    context = "\n\n".join(
        match["metadata"]["text"]
        for match in matches
        if match.get("metadata", {}).get("text")
    )

    prompt = f"""
	You are a helpful assistant.

	Answer ONLY using the provided context.

	If the answer is not in the context, reply:

	"I don't know based on the provided document."

	Context:

	{context}

	Question:

	{query}

	Answer:
	"""

    response = client.chat(
        model="llama3.2:latest",
        messages=[{"role": "user", "content": prompt}],
    )

    return {"res": response["message"]["content"] , "context" : context}