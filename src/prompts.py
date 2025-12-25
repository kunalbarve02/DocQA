"""Prompt templates for Document QA RAG System."""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage


def get_query_rewrite_prompt() -> ChatPromptTemplate:
    """
    Create a prompt template for rewriting user questions using chat history.
    
    This prompt helps make ambiguous questions more specific by using
    conversation context.
    """
    return ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant that rewrites user questions to be more specific and clear, 
using the conversation history as context.

Your task is to rewrite the user's current question to:
1. Resolve any ambiguous references (pronouns, "that", "this", etc.)
2. Incorporate relevant context from the conversation history
3. Make the question standalone and clear for document retrieval

If the question is already clear and doesn't need rewriting, return it as-is.
If there's no relevant history, return the original question.

Only output the rewritten question, nothing else."""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "Original question: {question}\n\nRewritten question:"),
    ])


def get_answer_generation_prompt() -> ChatPromptTemplate:
    """
    Create a prompt template for generating answers using retrieved context.
    
    This prompt combines:
    - Retrieved document context
    - Conversation history
    - User's question
    """
    return ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant that answers questions based on the provided document context.

Instructions:
1. Answer the question using ONLY the information from the provided context
2. If the context doesn't contain enough information to answer, say so clearly
3. Use the conversation history to maintain context and continuity
4. Be concise but complete
5. Cite specific parts of the context when relevant
6. If asked a follow-up question, use both the context and previous conversation to provide a coherent answer

Do not make up information or use knowledge outside the provided context."""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", """Context from documents:
{context}

Question: {question}

Answer based on the context above:"""),
    ])


def format_chat_history(messages: list) -> list:
    """
    Format chat history messages for prompt templates.
    
    Args:
        messages: List of message tuples (role, content) or LangChain messages
        
    Returns:
        List of formatted messages for LangChain prompts
    """
    formatted = []
    for msg in messages:
        if isinstance(msg, (HumanMessage, AIMessage)):
            formatted.append(msg)
        elif isinstance(msg, tuple):
            role, content = msg
            if role == "human" or role == "user":
                formatted.append(HumanMessage(content=content))
            elif role == "assistant" or role == "ai":
                formatted.append(AIMessage(content=content))
        elif isinstance(msg, dict):
            role = msg.get("role", "human")
            content = msg.get("content", "")
            if role == "human" or role == "user":
                formatted.append(HumanMessage(content=content))
            elif role == "assistant" or role == "ai":
                formatted.append(AIMessage(content=content))
    
    return formatted


def format_context(documents: list) -> str:
    """
    Format retrieved documents into a context string.
    
    Args:
        documents: List of Document objects from vector store
        
    Returns:
        Formatted context string
    """
    if not documents:
        return "No relevant context found."
    
    context_parts = []
    for i, doc in enumerate(documents, 1):
        content = doc.page_content if hasattr(doc, 'page_content') else str(doc)
        metadata = doc.metadata if hasattr(doc, 'metadata') else {}
        source = metadata.get('source', 'Unknown')
        
        context_parts.append(f"[Document {i} - Source: {source}]\n{content}\n")
    
    return "\n---\n\n".join(context_parts)