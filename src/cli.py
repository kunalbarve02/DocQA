"""Command-line interface for Document QA RAG System."""

import sys
import argparse
from pathlib import Path
from typing import Optional

from src.config import config
from src.ingestion import DocumentIngester, ingest_documents
from src.pipeline import RAGPipeline, create_pipeline
from src.retrieval import DocumentRetriever
from src.chat_context import ConversationMemory


class DocQACLI:
    """Command-line interface for Document QA system."""
    
    def __init__(self):
        """Initialize the CLI."""
        self.pipeline: Optional[RAGPipeline] = None
        self.ingester = DocumentIngester()
    
    def ingest_command(self, file_path: Optional[str] = None, directory: Optional[str] = None):
        """
        Ingest documents into the vector store.
        
        Args:
            file_path: Path to a single document file
            directory: Path to directory containing documents
        """
        if not file_path and not directory:
            # Default to data directory
            directory = config.DATA_DIRECTORY
        
        try:
            print("\n" + "="*60)
            print("Document Ingestion")
            print("="*60)
            
            if file_path:
                print(f"Ingesting file: {file_path}")
                vectorstore = self.ingester.ingest_file(file_path)
            elif directory:
                print(f"Ingesting directory: {directory}")
                vectorstore = self.ingester.ingest_directory(directory)
            else:
                print("Error: No file or directory specified")
                return
            
            print(f"\n✓ Successfully ingested documents!")
            print(f"  Vector store location: {config.PERSIST_DIRECTORY}")
            print(f"  Collection: docqa_collection")
            print("="*60 + "\n")
            
        except Exception as e:
            print(f"\n✗ Error during ingestion: {e}\n")
            sys.exit(1)
    
    def chat_command(self, interactive: bool = True):
        """
        Start interactive chat session.
        
        Args:
            interactive: Whether to run in interactive mode
        """
        # Check if vector store exists
        try:
            retriever = DocumentRetriever()
            retriever.load_vector_store()
        except FileNotFoundError:
            print("\n" + "="*60)
            print("Error: Vector store not found!")
            print("="*60)
            print("Please ingest documents first using:")
            print("  python -m src.cli ingest --file <path>")
            print("  or")
            print("  python -m src.cli ingest --directory <path>")
            print("="*60 + "\n")
            sys.exit(1)
        
        # Initialize pipeline
        if self.pipeline is None:
            print("\nInitializing RAG pipeline...")
            self.pipeline = create_pipeline()
            print("✓ Pipeline ready!\n")
        
        if interactive:
            self._interactive_chat()
        else:
            # Non-interactive mode (for single question)
            pass
    
    def _interactive_chat(self):
        """Run interactive chat loop."""
        print("\n" + "="*60)
        print("Document QA Chat Session")
        print("="*60)
        print("Commands:")
        print("  - Type your question and press Enter")
        print("  - Type '/clear' to clear conversation history")
        print("  - Type '/memory' to view conversation history")
        print("  - Type '/config' to view configuration")
        print("  - Type '/quit' or '/exit' to exit")
        print("="*60 + "\n")
        
        while True:
            try:
                # Get user input
                user_input = input("You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.lower() in ['/quit', '/exit', '/q']:
                    print("\nGoodbye!\n")
                    break
                
                elif user_input.lower() == '/clear':
                    self.pipeline.clear_memory()
                    print("✓ Conversation history cleared.\n")
                    continue
                
                elif user_input.lower() == '/memory':
                    self._show_memory()
                    continue
                
                elif user_input.lower() == '/config':
                    self._show_config()
                    continue
                
                # Process question
                print("\nThinking...")
                result = self.pipeline.invoke(user_input)
                
                # Display answer
                print(f"\nAssistant: {result['answer']}\n")
                
                # Optionally show context sources
                if result.get('retrieved_documents'):
                    print(f"[Retrieved {len(result['retrieved_documents'])} relevant document(s)]\n")
                
            except KeyboardInterrupt:
                print("\n\nInterrupted. Type '/quit' to exit or continue chatting.\n")
                continue
            except Exception as e:
                print(f"\n✗ Error: {e}\n")
                continue
    
    def _show_memory(self):
        """Display conversation history."""
        memory = self.pipeline.get_memory()
        history = memory.get_chat_history()
        
        if not history:
            print("\nNo conversation history.\n")
            return
        
        print("\n" + "-"*60)
        print("Conversation History")
        print("-"*60)
        
        for i, msg in enumerate(history, 1):
            if hasattr(msg, 'content'):
                role = "You" if msg.__class__.__name__ == "HumanMessage" else "Assistant"
                print(f"{i}. {role}: {msg.content}")
        
        print("-"*60 + "\n")
    
    def _show_config(self):
        """Display current configuration."""
        summary = config.get_config_summary()
        
        print("\n" + "-"*60)
        print("Configuration")
        print("-"*60)
        for key, value in summary.items():
            print(f"  {key}: {value}")
        print("-"*60 + "\n")
    
    def run(self, args):
        """
        Run CLI based on parsed arguments.
        
        Args:
            args: Parsed command-line arguments
        """
        if args.command == 'ingest':
            self.ingest_command(
                file_path=args.file,
                directory=args.directory
            )
        
        elif args.command == 'chat':
            self.chat_command(interactive=True)
        
        else:
            print(f"Unknown command: {args.command}")


def main():
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(
        description="Document QA RAG System - Chat with your documents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
    Examples:
    # Ingest a single document
    python -m src.cli ingest --file data/document.pdf
    
    # Ingest all documents in a directory
    python -m src.cli ingest --directory data/
    
    # Start interactive chat
    python -m src.cli chat
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Ingest command
    ingest_parser = subparsers.add_parser('ingest', help='Ingest documents into vector store')
    ingest_group = ingest_parser.add_mutually_exclusive_group(required=False)
    ingest_group.add_argument(
        '--file',
        type=str,
        help='Path to a single document file (PDF, TXT, or MD)'
    )
    ingest_group.add_argument(
        '--directory',
        type=str,
        help='Path to directory containing documents'
    )
    
    # Chat command
    chat_parser = subparsers.add_parser('chat', help='Start interactive chat session')
    
    # Parse arguments
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Validate config
    try:
        config.validate()
    except ValueError as e:
        print(f"\n✗ Configuration Error: {e}\n")
        print("Please check your .env file or environment variables.\n")
        sys.exit(1)
    
    # Run CLI
    cli = DocQACLI()
    cli.run(args)


if __name__ == "__main__":
    main()