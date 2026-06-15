from qdrant_client import QdrantClient
from qdrant_client import models as qdrant_models

class RAGSchemaManager:
    """Handles Qdrant collection lifecycle and schema configuration."""

    def __init__(self,collection_name="financial_visual_store"):

        self.collection_name = collection_name
        self.client = QdrantClient(path="./qdrant_data")

    def ensure_collection_exists(self):
        """Builds Qdrant collection optimized for Late-Interaction multi-vectors."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "colqwen_vectors": qdrant_models.VectorParams(
                        size=128,
                        distance=qdrant_models.Distance.COSINE,
                        multivector_config=qdrant_models.MultiVectorConfig(
                            comparator=qdrant_models.MultiVectorComparator.MAX_SIM
                        ),
                        hnsw_config=qdrant_models.HnswConfigDiff(m=0)
                    )
                }
            )