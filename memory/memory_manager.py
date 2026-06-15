from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

class MemoryManager:
    def __init__(self, system_instruction: str):
        # Initialize with the system instructions
        self.history = [SystemMessage(content=system_instruction)]

    def add_user_interaction(self, query: str, retrieved_docs: list):
        """Append user query and retrieved context."""
        context = "\n".join([f"Doc ID: {d.metadata['document_id']}, Page: {d.metadata['page_number']}" for d in retrieved_docs])
        content = f"User Query: {query}\n\nContext:\n{context}"
        self.history.append(HumanMessage(content=content))

    def add_ai_response(self, response: str):
        """Append AI response to history."""
        self.history.append(AIMessage(content=response))

    def get_history(self):
        return self.history