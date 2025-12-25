"""RAG Pipeline using LangChain Runnable-based architecture."""

from typing import Dict, Any, Optional, List

from langchain_community.llms import HuggingFacePipeline
from langchain_community.chat_models import ChatHuggingFace
from langchain_core.runnables import (
    RunnableSequence,
    RunnablePassthrough,
    RunnableLambda,
    RunnableParallel,
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import BaseMessage
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

from src.config import config
from src.prompts import (
    get_query_rewrite_prompt,
    get_answer_generation_prompt,
    format_chat_history,
    format_context,
)
from src.retrieval import DocumentRetriever
from src.memory import ConversationMemory


class RAGPipeline:
    """Runnable-based RAG pipeline for Document QA."""
    
    def __init__(
        self,
        retriever: Optional[DocumentRetriever] = None,
        memory: Optional[ConversationMemory] = None,
        llm=None,
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            retriever: DocumentRetriever instance (creates new if None)
            memory: ConversationMemory instance (creates new if None)
            llm: LLM instance (creates new if None)
        """
        self.retriever = retriever or DocumentRetriever()
        self.memory = memory or ConversationMemory()
        
        # Initialize LLM if not provided
        if llm is None:
            self.llm = self._create_llm()
        else:
            self.llm = llm
        
        # Build the pipeline
        self.pipeline = self._build_pipeline()
    
    def _create_llm(self):
        """Create HuggingFace LLM instance for Llama3."""
        try:
            # Try using ChatHuggingFace (for hosted models via API)
            # If using local model, use HuggingFacePipeline instead
            model_name = config.LLM_MODEL_NAME
            token = config.HUGGINGFACE_API_TOKEN
            
            # Option 1: Using HuggingFace Inference API (hosted)
            # Uncomment if using hosted API:
            # return ChatHuggingFace(
            #     model=model_name,
            #     huggingfacehub_api_token=token,
            # )
            
            # Option 2: Using local model with pipeline
            # This loads the model locally
            print(f"Loading model: {model_name}")
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                token=token,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                token=token,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            
            # Create pipeline
            hf_pipeline = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=512,
                temperature=0.7,
                do_sample=True,
                return_full_text=False,
            )
            
            return HuggingFacePipeline(pipeline=hf_pipeline)
            
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize LLM: {e}. "
                f"Make sure HUGGINGFACE_API_TOKEN is set correctly."
            )
    
    def _rewrite_query(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Rewrite user question using chat history for context.
        
        This is a RunnableLambda function that:
        1. Gets chat history from memory
        2. Formats it for the prompt
        3. Rewrites the query using LLM
        4. Returns rewritten query
        
        Args:
            inputs: Dictionary with "question" key
            
        Returns:
            Dictionary with "rewritten_query" added
        """
        question = inputs["question"]
        
        # Get chat history from memory
        chat_history = self.memory.get_chat_history_for_prompt()
        formatted_history = format_chat_history(chat_history)
        
        # Get rewrite prompt
        rewrite_prompt = get_query_rewrite_prompt()
        
        # Format prompt with history and question
        messages = rewrite_prompt.format_messages(
            chat_history=formatted_history,
            question=question,
        )
        
        # Get rewritten query from LLM
        response = self.llm.invoke(messages)
        rewritten_query = response.content if hasattr(response, 'content') else str(response)
        
        # If rewriting didn't change much, use original
        if not rewritten_query or len(rewritten_query.strip()) < len(question) * 0.5:
            rewritten_query = question
        
        inputs["rewritten_query"] = rewritten_query
        return inputs
    
    def _retrieve_context(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Retrieve relevant documents using rewritten query.
        
        This is a RunnableLambda function that:
        1. Uses rewritten_query (or original if no rewriting)
        2. Retrieves top-k documents
        3. Formats context
        4. Returns context
        
        Args:
            inputs: Dictionary with "rewritten_query" key
            
        Returns:
            Dictionary with "context" added
        """
        query = inputs.get("rewritten_query", inputs.get("question", ""))
        
        # Retrieve documents (query-driven, independent of memory)
        documents = self.retriever.retrieve(query)
        
        # Format context
        context = format_context(documents)
        
        inputs["context"] = context
        inputs["retrieved_documents"] = documents  # Keep for reference
        return inputs
    
    def _generate_answer(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate answer using context, history, and question.
        
        This is a RunnableLambda function that:
        1. Gets chat history
        2. Formats answer generation prompt
        3. Generates answer using LLM
        4. Returns answer
        
        Args:
            inputs: Dictionary with "question", "context", "chat_history"
            
        Returns:
            Dictionary with "answer" added
        """
        question = inputs["question"]
        context = inputs["context"]
        
        # Get chat history
        chat_history = self.memory.get_chat_history_for_prompt()
        formatted_history = format_chat_history(chat_history)
        
        # Get answer generation prompt
        answer_prompt = get_answer_generation_prompt()
        
        # Format prompt
        messages = answer_prompt.format_messages(
            chat_history=formatted_history,
            context=context,
            question=question,
        )
        
        # Generate answer
        response = self.llm.invoke(messages)
        answer = response.content if hasattr(response, 'content') else str(response)
        
        inputs["answer"] = answer
        return inputs
    
    def _update_memory(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Update conversation memory with Q&A.
        
        Args:
            inputs: Dictionary with "question" and "answer"
            
        Returns:
            Same dictionary (passthrough)
        """
        question = inputs["question"]
        answer = inputs["answer"]
        
        # Save to memory
        self.memory.save_context(question, answer)
        
        return inputs
    
    def _build_pipeline(self) -> RunnableSequence:
        """
        Build the Runnable-based RAG pipeline.
        
        Pipeline flow:
        1. User question → Memory retrieval
        2. Query rewriting (history-aware)
        3. Vector retrieval (query-driven, top-k)
        4. Answer generation (context + history + question)
        5. Memory update
        
        Returns:
            RunnableSequence representing the full pipeline
        """
        # Step 1: Start with user question
        # Step 2: Rewrite query using history
        rewrite_step = RunnableLambda(self._rewrite_query)
        
        # Step 3: Retrieve context (parallel: can retrieve while preparing other inputs)
        retrieve_step = RunnableLambda(self._retrieve_context)
        
        # Step 4: Generate answer
        generate_step = RunnableLambda(self._generate_answer)
        
        # Step 5: Update memory
        update_step = RunnableLambda(self._update_memory)
        
        # Build sequence: question → rewrite → retrieve → generate → update
        pipeline = (
            RunnablePassthrough()  # Pass through initial question
            | rewrite_step         # Rewrite query
            | retrieve_step        # Retrieve context
            | generate_step        # Generate answer
            | update_step          # Update memory
        )
        
        return pipeline
    
    def invoke(self, question: str) -> Dict[str, Any]:
        """
        Process a user question through the RAG pipeline.
        
        Args:
            question: User's question
            
        Returns:
            Dictionary with:
            - question: Original question
            - rewritten_query: Rewritten query (if different)
            - context: Retrieved context
            - answer: Generated answer
            - retrieved_documents: List of retrieved Document objects
        """
        inputs = {"question": question}
        result = self.pipeline.invoke(inputs)
        return result
    
    def stream(self, question: str):
        """
        Stream the answer generation (if LLM supports streaming).
        
        Args:
            question: User's question
            
        Yields:
            Chunks of the generated answer
        """
        inputs = {"question": question}
        
        # Stream through the pipeline
        for chunk in self.pipeline.stream(inputs):
            if "answer" in chunk:
                yield chunk["answer"]
    
    def get_memory(self) -> ConversationMemory:
        """Get the conversation memory instance."""
        return self.memory
    
    def clear_memory(self) -> None:
        """Clear conversation memory."""
        self.memory.clear()


# Convenience function
def create_pipeline(
    retriever: Optional[DocumentRetriever] = None,
    memory: Optional[ConversationMemory] = None,
    llm=None,
) -> RAGPipeline:
    """
    Factory function to create a RAGPipeline instance.
    
    Args:
        retriever: DocumentRetriever instance
        memory: ConversationMemory instance
        llm: LLM instance
        
    Returns:
        RAGPipeline instance
    """
    return RAGPipeline(retriever=retriever, memory=memory, llm=llm)