import streamlit as st
import tempfile
import base64

from pipeline.rag_controller import VisualRAGPipelineController
st.title("Financial Visual RAG")

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

query = st.text_input(
    "Ask a question"
)

if st.button("Submit"):

    if uploaded_file and query:

        with tempfile.NamedTemporaryFile(delete=False,suffix=".pdf") as tmp:

            tmp.write(uploaded_file.read())
            pdf_path = tmp.name

        controller = VisualRAGPipelineController(pdf_path=pdf_path)
        try :
        
            result = controller.run_query(query)
            st.subheader("Answer")
            st.write(result.answer)
            st.subheader("Sources")
            for citation in result.visual_citations:
                st.write(f"Document: {citation.document_id}")
                st.write(f"Page: {citation.page_number}")
                st.write(f"Content :{citation.semantic_content}")
                img_bytes = base64.b64decode(citation.page_image)
                st.write(f"Images")
                st.image(img_bytes)

        except: 

            st.error("error in pipeline ")
            