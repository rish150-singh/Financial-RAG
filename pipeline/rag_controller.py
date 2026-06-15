import uuid

from database.schema_database import RAGSchemaManager
from database.data_database import RAGDataManager
from embeddings.colqwen_embeddings import ColQwenEmbeddingCore
from memory.memory_manager import MemoryManager
from parsers.pdf_parser import MultiEngineDocParser
from retrievers.qdrant_retriever import QdrantMultimodalRetriever
from schemas.citation_schemas import (
    CitationBoundingBox,
    StructuredGroundedResponse
)
from finalLLM.text_generator import (
    ResponseWithInputAsRelevantPageAndQuery
)

class VisualRAGPipelineController:

    def __init__(self,pdf_path: str = ""):


        self.schema = RAGSchemaManager()
        self.db = RAGDataManager( self.schema.client,"financial_visual_store")
        self.embed = ColQwenEmbeddingCore()
        self.memory = MemoryManager( "You are a helpful financial assistant...")
        self.response_generator = ResponseWithInputAsRelevantPageAndQuery()
        self.pdf = MultiEngineDocParser()
        

        # chaining starts
        print("1 controller started")

        self.schema.ensure_collection_exists()
        print("2 collection checked")

        self.parsed_pages = (self.pdf.parse_with_pymupdf(pdf_path))
        print(" 3 PDF parsed")

        low_res_images = [
            page["image_low"]
            for page in self.parsed_pages
        ]
        print(" 4 images extracted")

        self.parsed_pages_embeddings = (self.embed.generate_visual_embeddings(low_res_images))
        print(" 5 embeddings generated")

        self.document_id = str(uuid.uuid4())
        self.db.ingest_pdf_document(
            self.parsed_pages,
            self.parsed_pages_embeddings,
            self.document_id
        )
        print(" 6 data stored")


        self.retriever = QdrantMultimodalRetriever(
            client=self.schema.client,
            collection_name="financial_visual_store",
            embedding_core=self.embed
        )
        print(" 7 retreival done")

    def run_query(self,query: str) -> StructuredGroundedResponse:

       
        retrieved_docs = (self.retriever._get_relevant_documents(query))        
        self.memory.add_user_interaction(query,retrieved_docs)
        response_llm = (self.response_generator.generate_response(self.memory.get_history()))       
        self.memory.add_ai_response(response_llm.content)
        
        citations = [
            CitationBoundingBox(
                document_id=doc.metadata["document_id"],
                page_number=doc.metadata["page_number"],
                semantic_content=doc.page_content,
                page_image=doc.metadata["base64_image"]
            )
            for doc in retrieved_docs
        ]

        return StructuredGroundedResponse(
            answer=response_llm.content,
            visual_citations=citations
        )