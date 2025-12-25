"""Memory management module for conversation history."""

from typing import List, Optional, Dict, Any

# Memory classes - standard LangChain imports
from langchain.memory import (
    ConversationBufferMemory,
    ConversationBufferWindowMemory,
    ConversationSummaryMemory,
)
from langchain.memory.chat_memory import BaseChatMemory
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from src.config import config


class ConversationMemory:
    """Manages session-level conversation memory for RAG system."""
    
    def __init__(
        self,
        memory_type: Optional[str] = None,
        window_size: Optional[int] = None,
        llm=None,  # Required for summary memory, optional otherwise
    ):
        """
        Initialize conversation memory.
        
        Args:
            memory_type: Type of memory ("buffer", "windowed", "summary")
            window_size: Window size for windowed memory (only if memory_type="windowed")
            llm: LLM instance for summary memory (only if memory_type="summary")
        """
        self.memory_type = memory_type or config.MEMORY_TYPE
        self.window_size = window_size or config.MEMORY_WINDOW_SIZE
        self.llm = llm
        
        # Initialize the appropriate memory type
        self.memory: BaseChatMemory = self._create_memory()
    
    def _create_memory(self) -> BaseChatMemory:
        """Create memory instance based on configured type."""
        if self.memory_type == "buffer":
            return ConversationBufferMemory(
                return_messages=True,  # Return as message objects, not strings
                memory_key="chat_history",
            )
        
        elif self.memory_type == "windowed":
            return ConversationBufferWindowMemory(
                k=self.window_size,
                return_messages=True,
                memory_key="chat_history",
            )
        
        elif self.memory_type == "summary":
            if self.llm is None:
                raise ValueError(
                    "LLM instance is required for summary memory. "
                    "Please provide llm parameter when initializing ConversationMemory."
                )
            return ConversationSummaryMemory(
                llm=self.llm,
                return_messages=True,
                memory_key="chat_history",
            )
        
        else:
            raise ValueError(
                f"Invalid memory_type: {self.memory_type}. "
                f"Must be one of: buffer, windowed, summary"
            )
    
    def add_user_message(self, message: str) -> None:
        """
        Add a user message to memory.
        
        Args:
            message: User's message content
        """
        self.memory.chat_memory.add_user_message(message)
    
    def add_ai_message(self, message: str) -> None:
        """
        Add an AI response to memory.
        
        Args:
            message: AI's response content
        """
        self.memory.chat_memory.add_ai_message(message)
    
    def save_context(self, user_input: str, ai_output: str) -> None:
        """
        Save a conversation turn to memory.
        
        Args:
            user_input: User's question/input
            ai_output: AI's response
        """
        self.memory.save_context(
            {"input": user_input},
            {"output": ai_output}
        )
    
    def get_chat_history(self) -> List[BaseMessage]:
        """
        Get chat history as LangChain message objects.
        
        Returns:
            List of BaseMessage objects (HumanMessage, AIMessage)
        """
        return self.memory.chat_memory.messages
    
    def get_chat_history_as_string(self) -> str:
        """
        Get chat history as a formatted string.
        
        Returns:
            Formatted string representation of chat history
        """
        messages = self.get_chat_history()
        history_str = ""
        for msg in messages:
            if isinstance(msg, HumanMessage):
                history_str += f"Human: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                history_str += f"Assistant: {msg.content}\n"
        return history_str.strip()
    
    def get_chat_history_for_prompt(self) -> List[BaseMessage]:
        """
        Get chat history formatted for use in prompt templates.
        
        This is the same as get_chat_history() but provided for clarity.
        
        Returns:
            List of BaseMessage objects ready for prompt templates
        """
        return self.get_chat_history()
    
    def clear(self) -> None:
        """Clear all conversation history."""
        self.memory.clear()
    
    def get_memory_variables(self) -> Dict[str, Any]:
        """
        Get memory variables as dictionary (for use with chains).
        
        Returns:
            Dictionary with memory variables (typically {"chat_history": [...]})
        """
        return self.memory.load_memory_variables({})
    
    def __len__(self) -> int:
        """Return the number of messages in memory."""
        return len(self.memory.chat_memory.messages)
    
    def is_empty(self) -> bool:
        """Check if memory is empty."""
        return len(self) == 0


def create_memory(
    memory_type: Optional[str] = None,
    window_size: Optional[int] = None,
    llm=None,
) -> ConversationMemory:
    """
    Factory function to create a ConversationMemory instance.
    
    Args:
        memory_type: Type of memory ("buffer", "windowed", "summary")
        window_size: Window size for windowed memory
        llm: LLM instance for summary memory
        
    Returns:
        ConversationMemory instance
    """
    return ConversationMemory(
        memory_type=memory_type,
        window_size=window_size,
        llm=llm,
    )


# Example usage and integration patterns
"""
Usage Examples:

# 1. Buffer Memory (default, keeps all history)
memory = ConversationMemory(memory_type="buffer")
memory.save_context("What is AI?", "AI is artificial intelligence...")
history = memory.get_chat_history()

# 2. Windowed Memory (keeps last N messages)
memory = ConversationMemory(memory_type="windowed", window_size=10)
memory.save_context("Q1", "A1")
memory.save_context("Q2", "A2")
# ... after 10+ messages, older ones are automatically removed

# 3. Summary Memory (requires LLM)
from langchain_community.llms import HuggingFacePipeline
llm = HuggingFacePipeline(...)
memory = ConversationMemory(memory_type="summary", llm=llm)
memory.save_context("Q1", "A1")
# Long conversations are automatically summarized

# 4. Integration with prompts
memory = ConversationMemory()
memory.save_context("What is ML?", "ML is machine learning...")
history = memory.get_chat_history_for_prompt()
# Use history in prompt templates

# 5. Clear memory for new session
memory.clear()
"""