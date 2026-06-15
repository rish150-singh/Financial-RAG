import io
import uuid
import base64
from qdrant_client import models as qdrant_models

class RAGDataManager:
    """Handles document ingestion and retrieval logic."""
    
    def __init__(self, client, collection_name: str):
        self.client = client
        self.collection_name = collection_name

    def ingest_pdf_document(self, parsed_pages, embeddings, document_id: str):
        """Processes and embeds parsed data into the Qdrant store."""
        db_points = []
        for idx, page in enumerate(parsed_pages):
            buffer = io.BytesIO()
            page["image_high"].save(buffer, format="PNG")
            b64_string = base64.b64encode(buffer.getvalue()).decode("utf-8")
            
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{document_id}::page::{page['page_number']}"))
            
            db_points.append(qdrant_models.PointStruct(
                id=point_id,
                vector={"colqwen_vectors": embeddings[idx]},
                payload={
                    "document_id": document_id,
                    "page_number": page["page_number"],
                    "raw_text": page["text"],
                    "base64_image": b64_string
                }
            ))
            
        self.client.upsert(collection_name=self.collection_name, points=db_points)

    