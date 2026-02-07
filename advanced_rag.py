"""
Advanced RAG Chatbot with Transformer Embeddings
This version uses sentence-transformers for better semantic understanding.

To use this version, install: pip install sentence-transformers
"""

import json
import numpy as np
from typing import List, Tuple, Dict
from datetime import datetime
import re

try:
    from sentence_transformers import SentenceTransformer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("⚠️  sentence-transformers not installed. Using basic embeddings.")
    print("   Install with: pip install sentence-transformers")


class AdvancedTransactionRAG:
    """Advanced RAG Chatbot using transformer embeddings."""
    
    def __init__(self, transactions_file: str = "transactions.json", 
                 model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the advanced chatbot.
        
        Args:
            transactions_file: Path to JSON file
            model_name: Sentence transformer model name
        """
        self.transactions = self.load_transactions(transactions_file)
        self.transaction_texts = []
        self.embeddings = []
        self.conversation_history = []
        
        # Initialize embedding model
        if TRANSFORMERS_AVAILABLE:
            print(f"📥 Loading transformer model: {model_name}")
            self.model = SentenceTransformer(model_name)
            self.use_transformers = True
        else:
            self.model = None
            self.use_transformers = False
        
        # Preprocess and create embeddings
        self.preprocess_transactions()
        self.create_embeddings()
    
    def load_transactions(self, filepath: str) -> List[Dict]:
        """Load transaction data from JSON file."""
        with open(filepath, 'r') as f:
            return json.load(f)
    
    def preprocess_transactions(self):
        """Convert each transaction into a descriptive text string."""
        for txn in self.transactions:
            # Create multiple representations for better retrieval
            base_text = (f"On {txn['date']}, {txn['customer']} purchased a "
                        f"{txn['product']} for {txn['amount']}.")
            
            # Add semantic variants
            month = datetime.strptime(txn['date'], '%Y-%m-%d').strftime('%B %Y')
            semantic_text = (f"{txn['customer']} bought {txn['product']} "
                           f"in {month} spending {txn['amount']} rupees. "
                           f"Transaction date: {txn['date']}. "
                           f"Product category: {txn['product']}. "
                           f"Amount: {txn['amount']}.")
            
            # Store the base text for display, semantic for embedding
            self.transaction_texts.append({
                'display': base_text,
                'semantic': semantic_text,
                'data': txn
            })
        
        print(f"✓ Preprocessed {len(self.transaction_texts)} transactions")
    
    def create_embeddings(self):
        """Create embeddings using sentence transformers or fallback."""
        if self.use_transformers:
            # Use transformer model
            semantic_texts = [t['semantic'] for t in self.transaction_texts]
            self.embeddings = self.model.encode(
                semantic_texts, 
                convert_to_numpy=True,
                show_progress_bar=True
            )
            print(f"✓ Created transformer embeddings: {self.embeddings.shape}")
        else:
            # Fallback to simple embeddings
            from rag_chatbot import TransactionRAGChatbot
            simple_bot = TransactionRAGChatbot.__new__(TransactionRAGChatbot)
            self.embeddings = [
                simple_bot.simple_embedding(t['semantic']) 
                for t in self.transaction_texts
            ]
            print(f"✓ Created basic embeddings: {len(self.embeddings)}")
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        if len(vec1.shape) > 1:
            vec1 = vec1.flatten()
        if len(vec2.shape) > 1:
            vec2 = vec2.flatten()
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def retrieve_transactions(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Retrieve the top_k most relevant transactions.
        
        Args:
            query: User query string
            top_k: Number of top results to return
            
        Returns:
            List of transaction dictionaries with similarity scores
        """
        # Create embedding for the query
        if self.use_transformers:
            query_embedding = self.model.encode(query, convert_to_numpy=True)
        else:
            from rag_chatbot import TransactionRAGChatbot
            simple_bot = TransactionRAGChatbot.__new__(TransactionRAGChatbot)
            query_embedding = simple_bot.simple_embedding(query)
        
        # Calculate similarities
        similarities = []
        for i, txn_embedding in enumerate(self.embeddings):
            sim = self.cosine_similarity(query_embedding, txn_embedding)
            similarities.append({
                'score': sim,
                'index': i,
                'text': self.transaction_texts[i]['display'],
                'data': self.transaction_texts[i]['data']
            })
        
        # Sort by similarity (descending) and get top_k
        similarities.sort(reverse=True, key=lambda x: x['score'])
        
        return similarities[:top_k]
    
    def generate_answer(self, query: str, retrieved_docs: List[Dict]) -> str:
        """
        Generate answer using retrieved context.
        
        Args:
            query: User question
            retrieved_docs: Retrieved transaction documents
            
        Returns:
            Generated answer
        """
        # Import the logic from base chatbot
        from rag_chatbot import TransactionRAGChatbot
        base_bot = TransactionRAGChatbot.__new__(TransactionRAGChatbot)
        base_bot.transactions = self.transactions
        
        # Get intent and direct answer
        intent = base_bot.analyze_query_intent(query)
        direct_answer = base_bot.calculate_direct_answer(query, intent)
        
        if direct_answer:
            return direct_answer
        
        # Fallback to context-based answer
        if not retrieved_docs:
            return "I couldn't find any relevant transactions for your query."
        
        # Format with similarity scores for transparency
        if len(retrieved_docs) == 1:
            doc = retrieved_docs[0]
            return f"Based on the transaction data (relevance: {doc['score']:.2%}): {doc['text']}"
        else:
            response = "Based on the transaction data:\n"
            for i, doc in enumerate(retrieved_docs, 1):
                response += f"{i}. {doc['text']} (relevance: {doc['score']:.2%})\n"
            return response.strip()
    
    def chat(self, query: str, top_k: int = 3, show_scores: bool = False) -> str:
        """
        Main chat interface.
        
        Args:
            query: User question
            top_k: Number of transactions to retrieve
            show_scores: Whether to show relevance scores
            
        Returns:
            Bot response
        """
        # Store in conversation history
        self.conversation_history.append({"role": "user", "content": query})
        
        # Retrieve relevant transactions
        retrieved_docs = self.retrieve_transactions(query, top_k)
        
        # Generate answer
        answer = self.generate_answer(query, retrieved_docs)
        
        # Optionally show retrieval scores
        if show_scores and retrieved_docs:
            scores_info = "\n\n[Retrieval scores: " + ", ".join(
                [f"{doc['score']:.3f}" for doc in retrieved_docs]
            ) + "]"
            answer += scores_info
        
        # Store response in history
        self.conversation_history.append({"role": "assistant", "content": answer})
        
        return answer


def main():
    """Demo the advanced chatbot."""
    print("=" * 70)
    print("Advanced RAG Chatbot with Transformer Embeddings")
    print("=" * 70)
    print()
    
    # Initialize chatbot
    chatbot = AdvancedTransactionRAG("transactions.json")
    print()
    
    # Example queries
    queries = [
        "Show me Riya's purchase history.",
        "What is Amit's total spending?",
        "What electronics were bought?",
        "Who spent the most money?",
        "What was the cheapest purchase?",
    ]
    
    print("Example Interactions:")
    print("-" * 70)
    
    for query in queries:
        print(f"\n👤 User: {query}")
        response = chatbot.chat(query, top_k=3, show_scores=True)
        print(f"🤖 Bot: {response}")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
