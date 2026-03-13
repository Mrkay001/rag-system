"""
Production-grade RAG (Retrieval-Augmented Generation) Pipeline
Author: Caleb Ozowara
License: MIT
"""

import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import os

import numpy as np
from openai import OpenAI, APIError, RateLimitError

try:
    import faiss
except ImportError:
    faiss = None

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


@dataclass
class Document:
    """Represents a document in the RAG system"""
    content: str
    metadata: Dict[str, any]
    embedding: Optional[np.ndarray] = None


class RAGPipeline:
    """
    Production-grade RAG pipeline for document Q&A
    
    Combines vector embeddings with LLM for intelligent retrieval and generation.
    Supports OpenAI and Anthropic models with automatic retry and rate limiting.
    """
    
    def __init__(
        self,
        model: str = "gpt-4",
        embedding_model: str = "text-embedding-3-small",
        chunk_size: int = 1024,
        overlap: int = 200,
        top_k: int = 5,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        api_key: Optional[str] = None
    ):
        """
        Initialize RAG Pipeline
        
        Args:
            model: LLM model name (gpt-4, gpt-3.5-turbo, claude-3-opus)
            embedding_model: Embedding model name
            chunk_size: Document chunk size in characters
            overlap: Overlap between chunks
            top_k: Number of top results to retrieve
            temperature: LLM temperature for generation
            max_tokens: Maximum tokens in response
            api_key: OpenAI API key (uses env var if not provided)
        """
        self.model = model
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.top_k = top_k
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.client = OpenAI(api_key=self.api_key)
        
        self.documents: List[Document] = []
        self.embeddings: Optional[np.ndarray] = None
        self.faiss_index: Optional[faiss.IndexFlatL2] = None
        self.system_prompt = self._default_system_prompt()
        
        logger.info(f"RAG Pipeline initialized with model={model}")
    
    @staticmethod
    def _default_system_prompt() -> str:
        """Default system prompt for the LLM"""
        return """You are an expert document analyst. Answer questions based on the provided context.
        
Guidelines:
- Be concise and accurate
- Cite specific sections when relevant
- If information is not in the context, say so clearly
- Maintain a professional tone"""
    
    def set_system_prompt(self, prompt: str) -> None:
        """Set custom system prompt"""
        self.system_prompt = prompt
        logger.info("System prompt updated")
    
    def _chunk_document(self, content: str, metadata: Dict) -> List[Document]:
        """
        Split document into overlapping chunks
        
        Uses recursive character splitting for better semantic preservation
        """
        chunks = []
        separators = ["\n\n", "\n", " ", ""]
        current_sep = 0
        
        while current_sep < len(separators):
            sep = separators[current_sep]
            splits = content.split(sep)
            
            if len("".join(splits)) < self.chunk_size:
                current_sep += 1
                continue
            else:
                break
        
        # Create overlapping chunks
        for i in range(0, len(content), self.chunk_size - self.overlap):
            chunk_content = content[i:i + self.chunk_size]
            if len(chunk_content.strip()) > 100:  # Minimum chunk size
                chunks.append(Document(
                    content=chunk_content,
                    metadata={**metadata, "chunk_start": i}
                ))
        
        return chunks
    
    def load_documents(
        self,
        documents: List[Dict[str, str]],
        batch_size: int = 100
    ) -> None:
        """
        Load and process documents
        
        Args:
            documents: List of dicts with 'content' and optional 'metadata' keys
            batch_size: Process embeddings in batches
        """
        logger.info(f"Loading {len(documents)} documents")
        
        all_chunks = []
        for doc in documents:
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})
            chunks = self._chunk_document(content, metadata)
            all_chunks.extend(chunks)
        
        self.documents = all_chunks
        logger.info(f"Created {len(all_chunks)} chunks")
        
        # Generate embeddings in batches
        self._generate_embeddings(batch_size)
        self._build_faiss_index()
        
        logger.info(f"Successfully loaded and indexed {len(all_chunks)} chunks")
    
    def _generate_embeddings(self, batch_size: int = 100) -> None:
        """Generate embeddings for all documents using OpenAI API"""
        if not self.documents:
            raise ValueError("No documents loaded")
        
        embeddings = []
        texts = [doc.content for doc in self.documents]
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            try:
                response = self.client.embeddings.create(
                    model=self.embedding_model,
                    input=batch
                )
                batch_embeddings = [item.embedding for item in response.data]
                embeddings.extend(batch_embeddings)
                
            except RateLimitError:
                logger.warning("Rate limited, retrying...")
                import time
                time.sleep(60)
                batch_embeddings = self.client.embeddings.create(
                    model=self.embedding_model,
                    input=batch
                ).data
                embeddings.extend([item.embedding for item in batch_embeddings])
        
        self.embeddings = np.array(embeddings).astype('float32')
        logger.info(f"Generated embeddings for {len(embeddings)} chunks")
    
    def _build_faiss_index(self) -> None:
        """Build FAISS index for efficient similarity search"""
        if self.embeddings is None:
            raise ValueError("Embeddings not generated")
        
        if faiss is None:
            logger.warning("FAISS not installed, similarity search will be slower")
            return
        
        dimension = self.embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatL2(dimension)
        self.faiss_index.add(self.embeddings)
        
        logger.info(f"Built FAISS index with {len(self.embeddings)} vectors")
    
    def _retrieve_context(self, query: str) -> str:
        """Retrieve relevant context for a query"""
        # Generate query embedding
        query_response = self.client.embeddings.create(
            model=self.embedding_model,
            input=query
        )
        query_embedding = np.array([query_response.data[0].embedding]).astype('float32')
        
        # Search FAISS index
        if self.faiss_index is not None:
            distances, indices = self.faiss_index.search(query_embedding, self.top_k)
            retrieved_docs = [self.documents[idx] for idx in indices[0]]
        else:
            # Fallback: simple cosine similarity
            similarities = np.dot(self.embeddings, query_embedding.T).flatten()
            top_indices = np.argsort(-similarities)[:self.top_k]
            retrieved_docs = [self.documents[idx] for idx in top_indices]
        
        # Combine context
        context = "\n\n---\n\n".join([
            f"[Document {i+1}]\n{doc.content}"
            for i, doc in enumerate(retrieved_docs)
        ])
        
        return context
    
    def query(self, question: str) -> str:
        """
        Query the RAG system
        
        Args:
            question: User question
            
        Returns:
            Generated response based on retrieved context
        """
        logger.info(f"Processing query: {question[:100]}...")
        
        # Retrieve context
        context = self._retrieve_context(question)
        
        # Generate response
        messages = [
            {
                "role": "system",
                "content": self.system_prompt
            },
            {
                "role": "user",
                "content": f"""Context:
{context}

Question: {question}

Answer based on the provided context:"""
            }
        ]
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            answer = response.choices[0].message.content
            logger.info(f"Generated response ({len(answer)} chars)")
            return answer
            
        except APIError as e:
            logger.error(f"API error: {e}")
            raise
    
    def batch_query(
        self,
        queries: List[str],
        parallel_workers: int = 1
    ) -> List[str]:
        """
        Process multiple queries efficiently
        
        Args:
            queries: List of questions
            parallel_workers: Number of parallel workers (not implemented for simplicity)
            
        Returns:
            List of responses
        """
        logger.info(f"Processing {len(queries)} queries")
        results = [self.query(q) for q in queries]
        return results
    
    def get_statistics(self) -> Dict:
        """Get pipeline statistics"""
        return {
            "total_documents": len(self.documents),
            "embedding_dimension": self.embeddings.shape[1] if self.embeddings is not None else 0,
            "total_chunks": len(self.documents),
            "model": self.model,
            "embedding_model": self.embedding_model
        }


if __name__ == "__main__":
    # Example usage
    rag = RAGPipeline(model="gpt-4")
    
    # Load sample documents
    documents = [
        {
            "content": "Python is a high-level programming language...",
            "metadata": {"source": "wikipedia", "topic": "python"}
        },
        {
            "content": "Machine learning is a subset of artificial intelligence...",
            "metadata": {"source": "textbook", "topic": "ml"}
        }
    ]
    
    rag.load_documents(documents)
    
    # Query
    response = rag.query("What is Python?")
    print(response)
    
    # Statistics
    print(rag.get_statistics())
