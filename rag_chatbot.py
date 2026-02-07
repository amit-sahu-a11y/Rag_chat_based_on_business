"""
RAG-Powered Chatbot for Transactional Data
A retrieval-augmented generation chatbot that answers questions about customer transactions.
"""

import json
import numpy as np
from typing import List, Tuple, Dict
from datetime import datetime
import re


class TransactionRAGChatbot:
    """RAG Chatbot for querying transactional data."""
    
    def __init__(self, transactions_file: str = "transactions.json"):
        """
        Initialize the chatbot with transaction data.
        
        Args:
            transactions_file: Path to the JSON file containing transactions
        """
        self.transactions = self.load_transactions(transactions_file)
        self.transaction_texts = []
        self.embeddings = []
        self.conversation_history = []
        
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
            text = (f"On {txn['date']}, {txn['customer']} purchased a "
                   f"{txn['product']} for {txn['amount']}.")
            self.transaction_texts.append(text)
        
        print(f"✓ Preprocessed {len(self.transaction_texts)} transactions")
    
    def simple_embedding(self, text: str) -> np.ndarray:
        """
        Create a simple embedding using character n-grams and word features.
        This is a lightweight alternative to transformer models.
        
        Args:
            text: Input text to embed
            
        Returns:
            Embedding vector as numpy array
        """
        # Feature extraction
        features = []
        
        # 1. Word-based features
        words = text.lower().split()
        word_vocab = ['amit', 'riya', 'karan', 'laptop', 'mouse', 'mobile', 
                     'earbuds', 'keyboard', 'purchased', 'january', 'february', 
                     'march', '2024', 'total', 'spending', 'amount']
        
        for word in word_vocab:
            features.append(sum(1 for w in words if word in w))
        
        # 2. Character n-grams (bigrams and trigrams)
        text_clean = text.lower()
        bigrams = [text_clean[i:i+2] for i in range(len(text_clean)-1)]
        trigrams = [text_clean[i:i+3] for i in range(len(text_clean)-2)]
        
        # Common character patterns
        char_patterns = ['on', 'ch', 'ed', 'se', 'or', 'the', 'ing', 'pur']
        for pattern in char_patterns:
            features.append(bigrams.count(pattern) + trigrams.count(pattern))
        
        # 3. Numeric features
        numbers = re.findall(r'\d+', text)
        features.append(len(numbers))  # Count of numbers
        if numbers:
            features.append(int(numbers[-1]) / 10000)  # Normalized last number
        else:
            features.append(0)
        
        # 4. Date features
        months = ['01', '02', '03', '04', '05', '06']
        for month in months:
            features.append(1 if month in text else 0)
        
        # 5. Length features
        features.append(len(text) / 100)
        features.append(len(words) / 20)
        
        # Convert to numpy array and normalize
        embedding = np.array(features, dtype=np.float32)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
    
    def create_embeddings(self):
        """Create embeddings for all transaction texts."""
        self.embeddings = [self.simple_embedding(text) for text in self.transaction_texts]
        print(f"✓ Created {len(self.embeddings)} embeddings")
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def retrieve_transactions(self, query: str, top_k: int = 3) -> List[str]:
        """
        Retrieve the top_k most relevant transaction texts based on cosine similarity.
        
        Args:
            query: User query string
            top_k: Number of top results to return
            
        Returns:
            List of most relevant transaction texts
        """
        # Create embedding for the query
        query_embedding = self.simple_embedding(query)
        
        # Calculate similarities
        similarities = []
        for i, txn_embedding in enumerate(self.embeddings):
            sim = self.cosine_similarity(query_embedding, txn_embedding)
            similarities.append((sim, i, self.transaction_texts[i]))
        
        # Sort by similarity (descending) and get top_k
        similarities.sort(reverse=True, key=lambda x: x[0])
        
        return [text for _, _, text in similarities[:top_k]]
    
    def analyze_query_intent(self, query: str) -> Dict:
        """
        Analyze the query to understand intent and extract entities.
        
        Returns:
            Dictionary with intent type and relevant parameters
        """
        query_lower = query.lower()
        
        intent = {
            'type': 'general',
            'customer': None,
            'month': None,
            'aggregate': None
        }
        
        # Detect customer names
        customers = ['amit', 'riya', 'karan']
        for customer in customers:
            if customer in query_lower:
                intent['customer'] = customer.capitalize()
        
        # Detect month
        months = {
            'january': '2024-01', 'jan': '2024-01',
            'february': '2024-02', 'feb': '2024-02',
            'march': '2024-03', 'mar': '2024-03'
        }
        for month_name, month_code in months.items():
            if month_name in query_lower:
                intent['month'] = month_code
        
        # Detect aggregation type
        if any(word in query_lower for word in ['total', 'sum', 'spending', 'spent']):
            intent['aggregate'] = 'sum'
            intent['type'] = 'aggregate'
        elif any(word in query_lower for word in ['average', 'mean', 'avg']):
            intent['aggregate'] = 'average'
            intent['type'] = 'aggregate'
        elif any(word in query_lower for word in ['most', 'popular', 'frequently', 'often']):
            intent['type'] = 'most_common'
        elif any(word in query_lower for word in ['list', 'show', 'history', 'all']):
            intent['type'] = 'list'
        
        return intent
    
    def calculate_direct_answer(self, query: str, intent: Dict) -> str:
        """
        Calculate direct answers for analytical queries.
        
        Args:
            query: User query
            intent: Intent dictionary from analyze_query_intent
            
        Returns:
            Direct answer string or empty string if not applicable
        """
        # Filter transactions based on intent
        filtered_txns = self.transactions.copy()
        
        if intent['customer']:
            filtered_txns = [t for t in filtered_txns 
                           if t['customer'].lower() == intent['customer'].lower()]
        
        if intent['month']:
            filtered_txns = [t for t in filtered_txns 
                           if t['date'].startswith(intent['month'])]
        
        if not filtered_txns:
            return ""
        
        # Calculate based on intent type
        if intent['type'] == 'aggregate':
            if intent['aggregate'] == 'sum':
                total = sum(t['amount'] for t in filtered_txns)
                customer_name = intent['customer'] if intent['customer'] else "all customers"
                return f"{customer_name} spent a total of ₹{total:,}."
            
            elif intent['aggregate'] == 'average':
                avg = sum(t['amount'] for t in filtered_txns) / len(filtered_txns)
                return f"The average order amount is ₹{avg:,.2f}."
        
        elif intent['type'] == 'most_common':
            from collections import Counter
            products = [t['product'] for t in filtered_txns]
            most_common = Counter(products).most_common(1)
            if most_common:
                product, count = most_common[0]
                return f"The most frequently purchased product is {product} ({count} time{'s' if count > 1 else ''})."
        
        elif intent['type'] == 'list':
            if intent['customer']:
                purchases = []
                for t in filtered_txns:
                    purchases.append(f"a {t['product']} for ₹{t['amount']:,} on {t['date']}")
                
                if len(purchases) == 1:
                    return f"{intent['customer']} purchased {purchases[0]}."
                elif len(purchases) == 2:
                    return f"{intent['customer']} made two purchases: {purchases[0]} and {purchases[1]}."
                else:
                    purchase_list = ", ".join(purchases[:-1]) + f", and {purchases[-1]}"
                    return f"{intent['customer']} made {len(purchases)} purchases: {purchase_list}."
        
        return ""
    
    def generate_answer(self, query: str, context: List[str]) -> str:
        """
        Generate answer using retrieved context and rule-based logic.
        This simulates an LLM response using the RAG pattern.
        
        Args:
            query: User question
            context: Retrieved transaction texts
            
        Returns:
            Generated answer
        """
        # Analyze query intent
        intent = self.analyze_query_intent(query)
        
        # Try to get direct answer
        direct_answer = self.calculate_direct_answer(query, intent)
        if direct_answer:
            return direct_answer
        
        # Fallback: Format context as answer
        if not context:
            return "I couldn't find any relevant transactions for your query."
        
        # Format the context nicely
        if len(context) == 1:
            return f"Based on the transaction data: {context[0]}"
        else:
            response = "Based on the transaction data:\n"
            for i, txn_text in enumerate(context, 1):
                response += f"{i}. {txn_text}\n"
            return response.strip()
    
    def chat(self, query: str, top_k: int = 3) -> str:
        """
        Main chat interface.
        
        Args:
            query: User question
            top_k: Number of transactions to retrieve
            
        Returns:
            Bot response
        """
        # Store in conversation history
        self.conversation_history.append({"role": "user", "content": query})
        
        # Retrieve relevant transactions
        relevant_contexts = self.retrieve_transactions(query, top_k)
        
        # Generate answer
        answer = self.generate_answer(query, relevant_contexts)
        
        # Store response in history
        self.conversation_history.append({"role": "assistant", "content": answer})
        
        return answer
    
    def get_last_question(self) -> str:
        """Get the last user question from conversation history."""
        for message in reversed(self.conversation_history):
            if message["role"] == "user":
                return message["content"]
        return "No previous questions found."
    
    def get_statistics(self) -> Dict:
        """Get statistical insights from the transaction data."""
        total_transactions = len(self.transactions)
        total_revenue = sum(t['amount'] for t in self.transactions)
        avg_transaction = total_revenue / total_transactions if total_transactions > 0 else 0
        
        # Customer breakdown
        customers = {}
        for t in self.transactions:
            if t['customer'] not in customers:
                customers[t['customer']] = {'count': 0, 'total': 0}
            customers[t['customer']]['count'] += 1
            customers[t['customer']]['total'] += t['amount']
        
        # Monthly breakdown
        months = {}
        for t in self.transactions:
            month = t['date'][:7]  # YYYY-MM
            if month not in months:
                months[month] = 0
            months[month] += t['amount']
        
        return {
            'total_transactions': total_transactions,
            'total_revenue': total_revenue,
            'avg_transaction': avg_transaction,
            'customers': customers,
            'monthly_revenue': months
        }


def main():
    """Demo the chatbot with example queries."""
    print("=" * 60)
    print("RAG-Powered Transactional Data Chatbot")
    print("=" * 60)
    print()
    
    # Initialize chatbot
    chatbot = TransactionRAGChatbot("transactions.json")
    print()
    
    # Example queries
    queries = [
        "Show me Riya's purchase history.",
        "What is Amit's total spending?",
        "What was purchased in January 2024?",
        "What is the average order amount?",
        "Which product was purchased most often?",
        "Show me Karan's transactions.",
    ]
    
    print("Example Interactions:")
    print("-" * 60)
    
    for query in queries:
        print(f"\n👤 User: {query}")
        response = chatbot.chat(query)
        print(f"🤖 Bot: {response}")
    
    print("\n" + "=" * 60)
    print("\nConversation History Test:")
    print("-" * 60)
    last_q = chatbot.get_last_question()
    print(f"Last question: {last_q}")
    
    print("\n" + "=" * 60)
    print("\nStatistics:")
    print("-" * 60)
    stats = chatbot.get_statistics()
    print(f"Total Transactions: {stats['total_transactions']}")
    print(f"Total Revenue: ₹{stats['total_revenue']:,}")
    print(f"Average Transaction: ₹{stats['avg_transaction']:,.2f}")
    print(f"\nCustomer Breakdown:")
    for customer, data in stats['customers'].items():
        print(f"  {customer}: {data['count']} transactions, ₹{data['total']:,} total")
    print(f"\nMonthly Revenue:")
    for month, revenue in sorted(stats['monthly_revenue'].items()):
        print(f"  {month}: ₹{revenue:,}")


if __name__ == "__main__":
    main()
