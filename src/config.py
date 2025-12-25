"""Configuration management for Document QA RAG System."""

import os
from typing import Literal
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    """Configuration class for the Document QA system."""
    
    # HuggingFace Configuration
    HUGGINGFACE_API_TOKEN: str = os.getenv(
        "HUGGINGFACE_API_TOKEN"
    )
    
    # Model Configuration
    LLM_MODEL_NAME: str = os.getenv(
        "LLM_MODEL_NAME",
        "meta-llama/Meta-Llama-3-8B-Instruct"
    )
    
    EMBEDDING_MODEL_NAME: str = os.getenv(
        "EMBEDDING_MODEL_NAME",
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # RAG Configuration
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    TOP_K: int = int(os.getenv("TOP_K", "4"))
    
    # Memory Configuration
    MEMORY_TYPE: Literal["buffer", "windowed", "summary"] = os.getenv(
        "MEMORY_TYPE",
        "buffer"
    )  # type: ignore
    
    MEMORY_WINDOW_SIZE: int = int(os.getenv("MEMORY_WINDOW_SIZE", "10"))
    
    # Vector Store Configuration
    VECTORSTORE_PATH: str = os.getenv("VECTORSTORE_PATH", "./vectorstore")
    PERSIST_DIRECTORY: str = os.getenv("PERSIST_DIRECTORY", "./vectorstore")
    
    # Data Directory
    DATA_DIRECTORY: str = os.getenv("DATA_DIRECTORY", "./data")
    
    @classmethod
    def validate(cls) -> None:
        """Validate configuration settings."""
        if not cls.HUGGINGFACE_API_TOKEN:
            raise ValueError(
                "HUGGINGFACE_API_TOKEN is required. "
                "Please set it in your .env file or environment variables."
            )
        
        if cls.CHUNK_SIZE <= 0:
            raise ValueError("CHUNK_SIZE must be greater than 0")
        
        if cls.CHUNK_OVERLAP < 0:
            raise ValueError("CHUNK_OVERLAP must be non-negative")
        
        if cls.CHUNK_OVERLAP >= cls.CHUNK_SIZE:
            raise ValueError("CHUNK_OVERLAP must be less than CHUNK_SIZE")
        
        if cls.TOP_K <= 0:
            raise ValueError("TOP_K must be greater than 0")
        
        if cls.MEMORY_TYPE not in ["buffer", "windowed", "summary"]:
            raise ValueError(
                f"MEMORY_TYPE must be one of: buffer, windowed, summary. "
                f"Got: {cls.MEMORY_TYPE}"
            )
        
        if cls.MEMORY_TYPE == "windowed" and cls.MEMORY_WINDOW_SIZE <= 0:
            raise ValueError(
                "MEMORY_WINDOW_SIZE must be greater than 0 when using windowed memory"
            )
    
    @classmethod
    def get_config_summary(cls) -> dict:
        """Get a summary of current configuration."""
        return {
            "llm_model": cls.LLM_MODEL_NAME,
            "embedding_model": cls.EMBEDDING_MODEL_NAME,
            "chunk_size": cls.CHUNK_SIZE,
            "chunk_overlap": cls.CHUNK_OVERLAP,
            "top_k": cls.TOP_K,
            "memory_type": cls.MEMORY_TYPE,
            "memory_window_size": cls.MEMORY_WINDOW_SIZE if cls.MEMORY_TYPE == "windowed" else None,
            "vectorstore_path": cls.VECTORSTORE_PATH,
            "data_directory": cls.DATA_DIRECTORY,
        }


# Create a global config instance
config = Config()
