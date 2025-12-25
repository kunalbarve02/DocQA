"""Document ingestion module for loading, chunking, and storing documents."""

import os
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from src.config import config


class DocumentIngester:
    """Handles document loading, chunking, and vector store creation."""
    
    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        embedding_model_name: Optional[str] = None,
        persist_directory: Optional[str] = None,
    ):
        """
        Initialize the document ingester.
        
        Args:
            chunk_size: Size of text chunks (defaults to config.CHUNK_SIZE)
            chunk_overlap: Overlap between chunks (defaults to config.CHUNK_OVERLAP)
            embedding_model_name: HuggingFace embedding model (defaults to config)
            persist_directory: Directory to persist vector store (defaults to config)
        """
        self.chunk_size = chunk_size or config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP
        self.embedding_model_name = embedding_model_name or config.EMBEDDING_MODEL_NAME
        self.persist_directory = persist_directory or config.PERSIST_DIRECTORY
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )
        
        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            model_kwargs={"device": "cpu"},  # Use "cuda" if GPU available
            encode_kwargs={"normalize_embeddings": True},
        )
    
    def load_document(self, file_path: str) -> List[Document]:
        """
        Load a document from file path.
        
        Supports:
        - PDF files (.pdf)
        - Text files (.txt)
        - Markdown files (.md)
        
        Args:
            file_path: Path to the document file
            
        Returns:
            List of Document objects
            
        Raises:
            ValueError: If file type is not supported
            FileNotFoundError: If file doesn't exist
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_extension = file_path.suffix.lower()
        
        # Load based on file type
        if file_extension == ".pdf":
            loader = PyPDFLoader(str(file_path))
        elif file_extension == ".txt":
            loader = TextLoader(str(file_path), encoding="utf-8")
        elif file_extension == ".md":
            loader = UnstructuredMarkdownLoader(str(file_path))
        else:
            raise ValueError(
                f"Unsupported file type: {file_extension}. "
                f"Supported types: .pdf, .txt, .md"
            )
        
        documents = loader.load()
        
        # Add source metadata to each document
        for doc in documents:
            if not doc.metadata.get("source"):
                doc.metadata["source"] = str(file_path)
            doc.metadata["file_name"] = file_path.name
        
        return documents
    
    def load_documents_from_directory(self, directory: str) -> List[Document]:
        """
        Load all supported documents from a directory.
        
        Args:
            directory: Path to directory containing documents
            
        Returns:
            List of all loaded Document objects
        """
        directory = Path(directory)
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        all_documents = []
        supported_extensions = {".pdf", ".txt", ".md"}
        
        # Recursively find all supported files
        for file_path in directory.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                try:
                    documents = self.load_document(str(file_path))
                    all_documents.extend(documents)
                    print(f"Loaded {len(documents)} chunks from {file_path.name}")
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
                    continue
        
        return all_documents
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks.
        
        Args:
            documents: List of Document objects to chunk
            
        Returns:
            List of chunked Document objects
        """
        if not documents:
            return []
        
        chunks = self.text_splitter.split_documents(documents)
        return chunks
    
    def create_vector_store(
        self,
        documents: List[Document],
        collection_name: str = "docqa_collection",
        persist: bool = True,
    ) -> Chroma:
        """
        Create a Chroma vector store from documents.
        
        Args:
            documents: List of Document objects to store
            collection_name: Name for the Chroma collection
            persist: Whether to persist the vector store to disk
            
        Returns:
            Chroma vector store instance
        """
        if not documents:
            raise ValueError("Cannot create vector store from empty document list")
        
        # Create persist directory if it doesn't exist
        if persist:
            os.makedirs(self.persist_directory, exist_ok=True)
        
        # Create vector store
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory if persist else None,
            collection_name=collection_name,
        )
        
        if persist:
            vectorstore.persist()
            print(f"Vector store persisted to {self.persist_directory}")
        
        return vectorstore
    
    def add_documents_to_existing_store(
        self,
        documents: List[Document],
        collection_name: str = "docqa_collection",
    ) -> Chroma:
        """
        Add documents to an existing vector store.
        
        Args:
            documents: List of Document objects to add
            collection_name: Name of the existing collection
            
        Returns:
            Updated Chroma vector store instance
        """
        # Load existing vector store
        vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings,
            collection_name=collection_name,
        )
        
        # Add new documents
        vectorstore.add_documents(documents)
        vectorstore.persist()
        
        print(f"Added {len(documents)} documents to existing vector store")
        return vectorstore
    
    def ingest_file(
        self,
        file_path: str,
        collection_name: str = "docqa_collection",
        persist: bool = True,
    ) -> Chroma:
        """
        Complete ingestion pipeline: load, chunk, and store a single file.
        
        Args:
            file_path: Path to document file
            collection_name: Name for the Chroma collection
            persist: Whether to persist the vector store
            
        Returns:
            Chroma vector store instance
        """
        print(f"Loading document: {file_path}")
        documents = self.load_document(file_path)
        
        print(f"Chunking {len(documents)} document(s)...")
        chunks = self.chunk_documents(documents)
        print(f"Created {len(chunks)} chunks")
        
        print("Creating vector store...")
        vectorstore = self.create_vector_store(
            chunks, collection_name=collection_name, persist=persist
        )
        
        return vectorstore
    
    def ingest_directory(
        self,
        directory: str,
        collection_name: str = "docqa_collection",
        persist: bool = True,
    ) -> Chroma:
        """
        Complete ingestion pipeline: load, chunk, and store all documents in a directory.
        
        Args:
            directory: Path to directory containing documents
            collection_name: Name for the Chroma collection
            persist: Whether to persist the vector store
            
        Returns:
            Chroma vector store instance
        """
        print(f"Loading documents from: {directory}")
        documents = self.load_documents_from_directory(directory)
        
        if not documents:
            raise ValueError(f"No documents found in {directory}")
        
        print(f"Chunking {len(documents)} document(s)...")
        chunks = self.chunk_documents(documents)
        print(f"Created {len(chunks)} chunks")
        
        print("Creating vector store...")
        vectorstore = self.create_vector_store(
            chunks, collection_name=collection_name, persist=persist
        )
        
        return vectorstore


# Convenience function for quick ingestion
def ingest_documents(
    file_path: Optional[str] = None,
    directory: Optional[str] = None,
    collection_name: str = "docqa_collection",
) -> Chroma:
    """
    Convenience function to ingest documents.
    
    Args:
        file_path: Path to a single document file
        directory: Path to directory containing documents
        collection_name: Name for the Chroma collection
        
    Returns:
        Chroma vector store instance
        
    Raises:
        ValueError: If neither file_path nor directory is provided
    """
    ingester = DocumentIngester()
    
    if file_path:
        return ingester.ingest_file(file_path, collection_name=collection_name)
    elif directory:
        return ingester.ingest_directory(directory, collection_name=collection_name)
    else:
        raise ValueError("Either file_path or directory must be provided")