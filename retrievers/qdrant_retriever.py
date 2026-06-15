# retrievers/qdrant_retriever.py
from typing import List, Any, Optional
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from embeddings.colqwen_embeddings import ColQwenEmbeddingCore

class QdrantMultimodalRetriever(BaseRetriever):
    """Retrieves document pages using multi-vector similarity matching.[9, 2]"""
    client: Any
    collection_name: str
    embedding_core: ColQwenEmbeddingCore
    top_k: int = 3

    class Config:
        arbitrary_types_allowed = True


    def _get_relevant_documents(
        self, query: str, *, run_manager: Optional[CallbackManagerForRetrieverRun] = None
    ) -> List:
        # Encode textual query into its constituent token vectors 
        query_vectors = self.embedding_core.generate_query_embeddings(query)
        
        # Execute late-interaction MaxSim query token matching in Qdrant 
        search_results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vectors,
            using="colqwen_vectors",
            limit=self.top_k,
        )
        
        documents = []
        for point in search_results.points:
            doc = Document(
                page_content=point.payload.get("raw_text", ""),
                metadata={
                    "document_id": point.payload["document_id"],
                    "page_number": point.payload["page_number"],
                    "base64_image": point.payload["base64_image"]
                }
            )
            documents.append(doc)
        return documents
    
    