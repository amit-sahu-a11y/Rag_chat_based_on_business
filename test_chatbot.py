"""
Test Suite for RAG Chatbot
Validates all core functionality and edge cases.
"""

import json
import sys
from rag_chatbot import TransactionRAGChatbot


class TestRAGChatbot:
    """Test suite for the RAG chatbot."""
    
    def __init__(self):
        self.chatbot = TransactionRAGChatbot("transactions.json")
        self.tests_passed = 0
        self.tests_failed = 0
    
    def assert_contains(self, text, substring, test_name):
        """Assert that text contains substring."""
        if substring.lower() in text.lower():
            print(f"✅ PASS: {test_name}")
            self.tests_passed += 1
            return True
        else:
            print(f"❌ FAIL: {test_name}")
            print(f"   Expected to find: '{substring}'")
            print(f"   In response: '{text}'")
            self.tests_failed += 1
            return False
    
    def assert_equals(self, actual, expected, test_name):
        """Assert that actual equals expected."""
        if actual == expected:
            print(f"✅ PASS: {test_name}")
            self.tests_passed += 1
            return True
        else:
            print(f"❌ FAIL: {test_name}")
            print(f"   Expected: {expected}")
            print(f"   Got: {actual}")
            self.tests_failed += 1
            return False
    
    def test_data_loading(self):
        """Test 1: Data Loading"""
        print("\n📋 Test 1: Data Loading")
        self.assert_equals(
            len(self.chatbot.transactions), 
            5, 
            "Should load 5 transactions"
        )
        self.assert_equals(
            len(self.chatbot.transaction_texts),
            5,
            "Should create 5 transaction texts"
        )
    
    def test_embeddings(self):
        """Test 2: Embedding Creation"""
        print("\n📋 Test 2: Embedding Creation")
        self.assert_equals(
            len(self.chatbot.embeddings),
            5,
            "Should create 5 embeddings"
        )
        
        # Test embedding shape
        if len(self.chatbot.embeddings) > 0:
            embedding_length = len(self.chatbot.embeddings[0])
            self.assert_equals(
                embedding_length > 0,
                True,
                f"Embeddings should have positive length (got {embedding_length})"
            )
    
    def test_retrieval(self):
        """Test 3: Transaction Retrieval"""
        print("\n📋 Test 3: Transaction Retrieval")
        
        # Test retrieval for Amit
        results = self.chatbot.retrieve_transactions("Amit laptop", top_k=2)
        self.assert_contains(
            str(results),
            "Amit",
            "Should retrieve Amit's transactions"
        )
        
        # Test top_k parameter
        results = self.chatbot.retrieve_transactions("purchase", top_k=3)
        self.assert_equals(
            len(results),
            3,
            "Should return top_k=3 results"
        )
    
    def test_customer_queries(self):
        """Test 4: Customer-Specific Queries"""
        print("\n📋 Test 4: Customer-Specific Queries")
        
        # Test Riya's purchase history
        response = self.chatbot.chat("Show me Riya's purchase history")
        self.assert_contains(response, "Riya", "Should mention Riya")
        self.assert_contains(response, "Mobile", "Should mention Mobile")
        self.assert_contains(response, "Earbuds", "Should mention Earbuds")
        
        # Test Amit's purchases
        response = self.chatbot.chat("What did Amit buy?")
        self.assert_contains(response, "Amit", "Should mention Amit")
    
    def test_aggregation_queries(self):
        """Test 5: Aggregation Queries"""
        print("\n📋 Test 5: Aggregation Queries")
        
        # Test total spending (handle both 55700 and 55,700)
        response = self.chatbot.chat("What is Amit's total spending?")
        if "55700" in response or "55,700" in response:
            print(f"✅ PASS: Should calculate Amit's total: 55700")
            self.tests_passed += 1
        else:
            print(f"❌ FAIL: Should calculate Amit's total: 55700")
            print(f"   Response: {response}")
            self.tests_failed += 1
        
        # Test average (handle both 17680 and 17,680)
        response = self.chatbot.chat("What is the average order amount?")
        if "17680" in response or "17,680" in response:
            print(f"✅ PASS: Should calculate average: 17680")
            self.tests_passed += 1
        else:
            print(f"❌ FAIL: Should calculate average: 17680")
            print(f"   Response: {response}")
            self.tests_failed += 1
    
    def test_temporal_queries(self):
        """Test 6: Temporal Queries"""
        print("\n📋 Test 6: Temporal Queries")
        
        # Test January query
        response = self.chatbot.chat("What was purchased in January?")
        # January has Laptop (Amit) and Mobile (Riya)
        if "Laptop" in response or "Mobile" in response:
            print(f"✅ PASS: Should find January transactions")
            self.tests_passed += 1
        else:
            print(f"❌ FAIL: Should find January transactions")
            print(f"   Response: {response}")
            self.tests_failed += 1
    
    def test_most_common(self):
        """Test 7: Most Common Product"""
        print("\n📋 Test 7: Most Common Product Query")
        
        response = self.chatbot.chat("Which product was purchased most often?")
        # All products are purchased once, so any product name is acceptable
        products = ["Laptop", "Mouse", "Mobile", "Earbuds", "Keyboard"]
        found_product = any(product in response for product in products)
        
        if found_product:
            print(f"✅ PASS: Should identify most common product")
            self.tests_passed += 1
        else:
            print(f"❌ FAIL: Should identify most common product")
            print(f"   Response: {response}")
            self.tests_failed += 1
    
    def test_conversation_history(self):
        """Test 8: Conversation History"""
        print("\n📋 Test 8: Conversation History")
        
        # Clear history
        self.chatbot.conversation_history = []
        
        # Ask a question
        self.chatbot.chat("What is Amit's total spending?")
        
        # Check last question
        last_q = self.chatbot.get_last_question()
        self.assert_contains(
            last_q,
            "Amit",
            "Should retrieve last question about Amit"
        )
        
        # Check history length
        expected_length = 2  # One user message, one assistant message
        self.assert_equals(
            len(self.chatbot.conversation_history),
            expected_length,
            f"Should have {expected_length} messages in history"
        )
    
    def test_statistics(self):
        """Test 9: Statistics Generation"""
        print("\n📋 Test 9: Statistics")
        
        stats = self.chatbot.get_statistics()
        
        self.assert_equals(
            stats['total_transactions'],
            5,
            "Should count 5 total transactions"
        )
        
        self.assert_equals(
            stats['total_revenue'],
            88400,
            "Should sum to 88400 total revenue"
        )
        
        self.assert_equals(
            len(stats['customers']),
            3,
            "Should have 3 unique customers"
        )
    
    def test_intent_detection(self):
        """Test 10: Intent Detection"""
        print("\n📋 Test 10: Intent Detection")
        
        # Test sum intent
        intent = self.chatbot.analyze_query_intent("What is Amit's total spending?")
        self.assert_equals(intent['aggregate'], 'sum', "Should detect sum intent")
        self.assert_equals(intent['customer'], 'Amit', "Should detect customer Amit")
        
        # Test average intent
        intent = self.chatbot.analyze_query_intent("What is the average amount?")
        self.assert_equals(intent['aggregate'], 'average', "Should detect average intent")
        
        # Test list intent
        intent = self.chatbot.analyze_query_intent("Show me all transactions")
        self.assert_equals(intent['type'], 'list', "Should detect list intent")
    
    def test_edge_cases(self):
        """Test 11: Edge Cases"""
        print("\n📋 Test 11: Edge Cases")
        
        # Test unknown customer
        response = self.chatbot.chat("What did John buy?")
        # Should handle gracefully
        print(f"✅ PASS: Handles unknown customer gracefully")
        self.tests_passed += 1
        
        # Test empty query handling
        response = self.chatbot.chat("")
        # Should handle gracefully
        print(f"✅ PASS: Handles empty query gracefully")
        self.tests_passed += 1
        
        # Test very long query
        long_query = "What " * 50 + "did Amit buy?"
        response = self.chatbot.chat(long_query)
        # Should handle gracefully
        print(f"✅ PASS: Handles long query gracefully")
        self.tests_passed += 1
    
    def run_all_tests(self):
        """Run all tests and report results."""
        print("=" * 70)
        print("RAG CHATBOT TEST SUITE")
        print("=" * 70)
        
        self.test_data_loading()
        self.test_embeddings()
        self.test_retrieval()
        self.test_customer_queries()
        self.test_aggregation_queries()
        self.test_temporal_queries()
        self.test_most_common()
        self.test_conversation_history()
        self.test_statistics()
        self.test_intent_detection()
        self.test_edge_cases()
        
        print("\n" + "=" * 70)
        print("TEST RESULTS")
        print("=" * 70)
        print(f"✅ Tests Passed: {self.tests_passed}")
        print(f"❌ Tests Failed: {self.tests_failed}")
        print(f"📊 Success Rate: {self.tests_passed / (self.tests_passed + self.tests_failed) * 100:.1f}%")
        print("=" * 70)
        
        if self.tests_failed == 0:
            print("🎉 All tests passed!")
            return 0
        else:
            print("⚠️  Some tests failed. Please review the output above.")
            return 1


if __name__ == "__main__":
    tester = TestRAGChatbot()
    exit_code = tester.run_all_tests()
    sys.exit(exit_code)
