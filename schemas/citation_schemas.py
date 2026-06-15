# schemas/citation_schemas.py
from pydantic import BaseModel, Field
from typing import List

class CitationBoundingBox(BaseModel):
    """Coordinate boundaries and associated metadata for localized citations.[11, 2]"""
    document_id : str = Field ( ... , description= " docume no it is")
    page_number: int = Field(..., description="The source page number containing the referenced data.")
    semantic_content: str = Field(..., description="The text, table cell, or chart metric located inside the box.")
    page_image : str = Field ( ... , description="image of the page")

class StructuredGroundedResponse(BaseModel):
    """The final generated answer bound to dynamic visual citations.[11, 2]"""
    answer: str = Field(..., description="The text response synthesizing data from retrieved visual segments.")
    visual_citations: List[CitationBoundingBox] = Field(
       ..., 
        description="A list of coordinate citation pages grounding the answer."
    )