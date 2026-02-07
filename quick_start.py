"""
Quick Start Guide - RAG Chatbot
================================

This script provides a quick interactive demo of the chatbot.
"""

from rag_chatbot import TransactionRAGChatbot


def print_header():
    """Print welcome header."""
    print("\n" + "=" * 70)
    print("🤖 RAG-Powered Transaction Chatbot - Quick Start")
    print("=" * 70)
    print("\nWelcome! This chatbot can answer questions about customer transactions.")
    print("Try asking about purchases, spending, or products!")
    print("\n💡 Example questions:")
    print("  • What is Amit's total spending?")
    print("  • Show me Riya's purchase history")
    print("  • What was purchased in January?")
    print("  • Which product was bought most often?")
    print("  • What is the average order amount?")
    print("\nType 'quit' or 'exit' to end the conversation.")
    print("=" * 70 + "\n")


def interactive_chat():
    """Run an interactive chat session."""
    print_header()
    
    # Initialize chatbot
    print("⏳ Initializing chatbot...")
    chatbot = TransactionRAGChatbot("transactions.json")
    print("✅ Ready!\n")
    
    # Main chat loop
    while True:
        try:
            # Get user input
            user_input = input("👤 You: ").strip()
            
            # Check for exit commands
            if user_input.lower() in ['quit', 'exit', 'bye', 'goodbye']:
                print("\n🤖 Bot: Goodbye! Thanks for chatting!")
                print("\n📊 Session Summary:")
                stats = chatbot.get_statistics()
                print(f"  • Questions asked: {len([m for m in chatbot.conversation_history if m['role'] == 'user'])}")
                print(f"  • Transactions in database: {stats['total_transactions']}")
                print(f"  • Total revenue tracked: ₹{stats['total_revenue']:,}")
                break
            
            # Skip empty input
            if not user_input:
                continue
            
            # Special commands
            if user_input.lower() == 'help':
                print("\n🤖 Bot: Here are some things you can ask:")
                print("  • Customer queries: 'Show me [name]'s purchases'")
                print("  • Totals: 'What is [name]'s total spending?'")
                print("  • Averages: 'What is the average order amount?'")
                print("  • Time-based: 'What was purchased in [month]?'")
                print("  • Products: 'Which product was bought most often?'")
                print("  • History: 'Show my last question'\n")
                continue
            
            if user_input.lower() == 'stats':
                stats = chatbot.get_statistics()
                print("\n🤖 Bot: Here are the current statistics:")
                print(f"  📊 Total Transactions: {stats['total_transactions']}")
                print(f"  💰 Total Revenue: ₹{stats['total_revenue']:,}")
                print(f"  📈 Average Transaction: ₹{stats['avg_transaction']:,.2f}")
                print(f"  👥 Customers: {len(stats['customers'])}")
                print("\n  Customer Breakdown:")
                for customer, data in stats['customers'].items():
                    print(f"    • {customer}: {data['count']} transactions, ₹{data['total']:,} total")
                print()
                continue
            
            if user_input.lower() == 'last':
                last_q = chatbot.get_last_question()
                print(f"\n🤖 Bot: Your last question was: '{last_q}'\n")
                continue
            
            # Get bot response
            response = chatbot.chat(user_input)
            print(f"\n🤖 Bot: {response}\n")
            
        except KeyboardInterrupt:
            print("\n\n🤖 Bot: Chat interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Please try again with a different question.\n")
    
    print("\n" + "=" * 70)
    print("Thanks for using the RAG Transaction Chatbot!")
    print("=" * 70 + "\n")


def run_demo():
    """Run a quick demo with predefined questions."""
    print("\n" + "=" * 70)
    print("🎬 RAG Chatbot Demo Mode")
    print("=" * 70 + "\n")
    
    # Initialize chatbot
    chatbot = TransactionRAGChatbot("transactions.json")
    print()
    
    # Demo questions
    demo_questions = [
        ("Customer Query", "Show me Riya's purchase history"),
        ("Total Spending", "What is Amit's total spending?"),
        ("Monthly Query", "What was purchased in January?"),
        ("Average Calculation", "What is the average order amount?"),
        ("Product Popularity", "Which product was bought most often?"),
    ]
    
    for category, question in demo_questions:
        print(f"📌 {category}")
        print(f"👤 User: {question}")
        response = chatbot.chat(question)
        print(f"🤖 Bot: {response}")
        print()
    
    # Show statistics
    print("=" * 70)
    print("📊 Transaction Statistics")
    print("=" * 70)
    stats = chatbot.get_statistics()
    print(f"Total Transactions: {stats['total_transactions']}")
    print(f"Total Revenue: ₹{stats['total_revenue']:,}")
    print(f"Average Transaction: ₹{stats['avg_transaction']:,.2f}")
    print(f"\nCustomer Breakdown:")
    for customer, data in stats['customers'].items():
        print(f"  {customer}: {data['count']} transactions, ₹{data['total']:,} total")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    import sys
    
    print("\n🚀 RAG Transaction Chatbot")
    print("\nChoose a mode:")
    print("  1. Interactive Chat (recommended)")
    print("  2. Quick Demo")
    
    try:
        choice = input("\nEnter your choice (1 or 2): ").strip()
        
        if choice == "1":
            interactive_chat()
        elif choice == "2":
            run_demo()
        else:
            print("\nInvalid choice. Running demo mode...")
            run_demo()
    
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)
