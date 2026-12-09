from pinecone import Pinecone

from ragbot_backend.config import settings

if not settings.pinecone_api_key:
    raise ValueError("PINECONE_API_KEY must be set to use Pinecone.")

pc = Pinecone(api_key=settings.pinecone_api_key)
index = pc.index(settings.pinecone_index_name)
