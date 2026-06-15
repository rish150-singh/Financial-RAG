# parsers/pdf_parser.py
import io
import pymupdf  # fitz
import PIL.Image
from typing import List, Dict, Any
from docling_parse.pdf_parser import DoclingPdfParser
from docling_core.types.doc.page import TextCellUnit

class MultiEngineDocParser:
    """Parses and renders PDF pages using PyMuPDF and Docling Parse."""
    
    @staticmethod
    def parse_with_pymupdf(pdf_path: str, dpi: int = 150) -> List[Dict] :
        """
        Renders PDF pages as high-res images for multimodal model ingestion
        and low-res images for indexing.
        """
        doc = pymupdf.open(pdf_path)
        parsed_pages =[]
        try:
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                
                # Check orientation and fetch rotation matrix 
                if page.rotation!= 0:
                    rotation_mat = page.rotation_matrix
                else:
                    rotation_mat = None
                    
                # High-res rendering for Vision-Language Generator 
                pix_high = page.get_pixmap(dpi=dpi)
                img_high_bytes = pix_high.tobytes("png")
                img_high = PIL.Image.open(io.BytesIO(img_high_bytes))
                
                # Low-res resized rendering for Late-Interaction Embeddings 
                pix_low = page.get_pixmap(dpi=72)
                img_low_bytes = pix_low.tobytes("png")
                img_low = PIL.Image.open(io.BytesIO(img_low_bytes)).resize((448, 448))
                
                parsed_pages.append({
                    "page_number": page_idx + 1,
                    "image_high": img_high,
                    "image_low": img_low,
                    "text": page.get_text("text"),
                })
        finally:
            doc.close()
        return parsed_pages

    @staticmethod
    def extract_cells_with_docling(pdf_path: str) -> List[Dict]:
        """Extracts individual word-cells and visual bounding boxes using Docling.[1, 3]"""
        parser = DoclingPdfParser()
        pdf_doc = parser.load(path_or_stream=pdf_path)
        extracted_layout =[]
        
        for page_no, pred_page in pdf_doc.iterate_pages():
            word_cells =[]
            for word in pred_page.iterate_cells(unit_type=TextCellUnit.WORD):
                word_cells.append({
                    "text": word.text,
                    "bbox": [word.rect.l, word.rect.t, word.rect.r, word.rect.b]
                })
            extracted_layout.append({
                "page_number": page_no,
                "word_cells": word_cells
            })
        return extracted_layout