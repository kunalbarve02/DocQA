"""Retrieval module for semantic search and document retrieval."""

from typing import List, Optional

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.config import config


class DocumentRetriever:
    """Handles vector store loading and semantic document retrieval."""
    
    def __init__(
        self,
        persist_directory: Optional[str] = None,
        embedding_model_name: Optional[str] = None,
        collection_name: str = "docqa_collection",
        top_k: Optional[int] = None,
    ):
        """
        Initialize the document retriever.
        
        Args:
            persist_directory: Directory where vector store is persisted
            embedding_model_name: HuggingFace embedding model name
            collection_name: Name of the Chroma collection
            top_k: Number of documents to retrieve (defaults to config.TOP_K)
        """
        self.persist_directory = persist_directory or config.PERSIST_DIRECTORY
        self.embedding_model_name = embedding_model_name or config.EMBEDDING_MODEL_NAME
        self.collection_name = collection_name
        self.top_k = top_k or config.TOP_K
        
        # Initialize embeddings (must match ingestion embeddings)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        
        # Vector store will be loaded when needed
        self._vectorstore: Optional[Chroma] = None
        self._retriever: Optional[BaseRetriever] = None
    
    def load_vector_store(self) -> Chroma:
        """
        Load the existing Chroma vector store from disk.
        
        Returns:
            Chroma vector store instance
            
        Raises:
            FileNotFoundError: If vector store doesn't exist
        """
        try:
            self._vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_name=self.collection_name,
            )
            print(f"Loaded vector store from {self.persist_directory}")
            return self._vectorstore
        except Exception as e:
            raise FileNotFoundError(
                f"Vector store not found at {self.persist_directory}. "
                f"Please ingest documents first. Error: {e}"
            )
    
    def get_vector_store(self) -> Chroma:
        """
        Get the vector store, loading it if necessary.
        
        Returns:
            Chroma vector store instance
        """
        if self._vectorstore is None:
            self._vectorstore = self.load_vector_store()
        return self._vectorstore
    
    def get_retriever(self, top_k: Optional[int] = None) -> BaseRetriever:
        """
        Get a retriever configured with top-k search.
        
        Args:
            top_k: Number of documents to retrieve (overrides instance default)
            
        Returns:
            Configured retriever instance
        """
        vectorstore = self.get_vector_store()
        
        # Use provided top_k or instance default
        k = top_k if top_k is not None else self.top_k
        
        # Create retriever with search kwargs
        self._retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )
        
        return self._retriever
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[Document]:
        """
        Retrieve relevant documents for a query.
        
        This is query-driven retrieval - independent of chat memory.
        The query is used directly for semantic search.
        
        Args:
            query: User's question or search query
            top_k: Number of documents to retrieve (overrides instance default)
            
        Returns:
            List of relevant Document objects
        """
        retriever = self.get_retriever(top_k=top_k)
        documents = retriever.get_relevant_documents(query)
        return documents
    
    def retrieve_with_scores(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[tuple[Document, float]]:
        """
        Retrieve documents with similarity scores.
        
        Args:
            query: User's question or search query
            top_k: Number of documents to retrieve
            
        Returns:
            List of tuples (Document, similarity_score)
        """
        vectorstore = self.get_vector_store()
        k = top_k if top_k is not None else self.top_k
        
        # Use similarity_search_with_score for scores
        results = vectorstore.similarity_search_with_score(query, k=k)
        return results
    
    def set_top_k(self, top_k: int) -> None:
        """
        Update the default top_k value.
        
        Args:
            top_k: New default number of documents to retrieve
        """
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        self.top_k = top_k
        # Reset retriever so new top_k is used
        self._retriever = None


# Convenience function for quick retrieval
def retrieve_documents(
    query: str,
    persist_directory: Optional[str] = None,
    top_k: Optional[int] = None,
    collection_name: str = "docqa_collection",
) -> List[Document]:
    """
    Convenience function to retrieve documents for a query.
    
    Args:
        query: User's question or search query
        persist_directory: Directory where vector store is persisted
        top_k: Number of documents to retrieve
        collection_name: Name of the Chroma collection
        
    Returns:
        List of relevant Document objects
    """
    retriever = DocumentRetriever(
        persist_directory=persist_directory,
        top_k=top_k,
        collection_name=collection_name,
    )
    return retriever.retrieve(query)


def get_retriever(
    persist_directory: Optional[str] = None,
    top_k: Optional[int] = None,
    collection_name: str = "docqa_collection",
) -> BaseRetriever:
    """
    Get a configured retriever instance.
    
    Args:
        persist_directory: Directory where vector store is persisted
        top_k: Number of documents to retrieve
        collection_name: Name of the Chroma collection
        
    Returns:
        Configured retriever instance
    """
    retriever_obj = DocumentRetriever(
        persist_directory=persist_directory,
        top_k=top_k,
        collection_name=collection_name,
    )
    return retriever_obj.get_retriever()