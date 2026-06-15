import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

class ResponseWithInputAsRelevantPageAndQuery:

    def generate_response(self, user_message):

        generator_model = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.0,
            groq_api_key=os.getenv("GROQ_API_KEY")
        )

        response = generator_model.invoke(
            [user_message]
        )

        return response