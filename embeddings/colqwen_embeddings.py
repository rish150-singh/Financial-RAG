# embeddings/colqwen_embeddings.py
import torch
import PIL.Image
from typing import List
from colpali_engine.models import ColQwen2, ColQwen2Processor

class ColQwenEmbeddingCore:
    """Generates high-dimensional late-interaction visual and text embeddings.[5, 2]"""
    
    def __init__(self, model_id: str = "vidore/colqwen2-v1.0"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load the model with standard mixed precision configurations 
        self.model = ColQwen2.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            device_map=self.device
        ).eval()
        self.processor = ColQwen2Processor.from_pretrained(model_id)

    def generate_visual_embeddings(self, images: List[PIL.Image.Image]) -> List[List[List[float]]]:
        """Maps page images to localized spatial patch vectors."""
        inputs = self.processor.process_images(images).to(self.model.device)
        with torch.no_grad():
            embeddings = self.model(**inputs)
        return embeddings.cpu().float().numpy().tolist()

    def generate_query_embeddings(self, query: str) -> List[List[float]]:
        """Maps user string queries to aligned visual token spaces."""
        inputs = self.processor.process_queries([query]).to(self.model.device)
        with torch.no_grad():
            embeddings = self.model(**inputs)
        return embeddings.cpu().float().numpy().tolist()
    