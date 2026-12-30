# app/api_client.py

# app/api_client.py

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

ROOT = Path(__file__).resolve().parent.parent  # project root
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from logger.logger import CustomLogger  # must come after sys.path.insert


class GroqClient:
    """Class to interact with the Groq API."""

    def __init__(self):
        self.api_key = os.getenv("API_KEY")
        self.client = Groq(api_key=self.api_key)
        self.logger = CustomLogger().get_logger()

    def get_response(self, messages):
        """
        Send messages to the Groq API and return the response.

        :param messages: List of messages for the conversation.
        :return: AI response as a string.
        """
        try:
            self.logger.info("Sending messages to Groq API...")
            chat_completion = self.client.chat.completions.create(
                messages=messages,
                model="openai/gpt-oss-120b",
            )
            response = chat_completion.choices[0].message.content
            self.logger.info("Received response from Groq API.")
            return response
        except Exception as e:
            self.logger.error(f"Error communicating with Groq API: {e}")
            return "Sorry, I couldn't get a response at this time."