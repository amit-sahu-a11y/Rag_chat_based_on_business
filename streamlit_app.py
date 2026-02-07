"""
Streamlit UI for RAG-Powered Transactional Data Chatbot
Interactive web interface with charts and conversation history.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from rag_chatbot import TransactionRAGChatbot


# Page configuration
st.set_page_config(
    page_title="Transaction Chatbot",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================
# Custom CSS (UPDATED)
# =========================
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        color: #000000; /* TEXT BLACK */
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
        color: #000000;
    }
    .bot-message {
        background-color: #bbdefb;   /* BLUE BOT CHAT */
        border-left: 4px solid #0d47a1;
        color: #000000;
    }
    .stat-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        color: #000000;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_chatbot():
    return TransactionRAGChatbot("transactions.json")


def format_currency(amount):
    return f"₹{amount:,.2f}"


def create_spending_chart(stats):
    customers = []
    spending = []

    for customer, data in stats['customers'].items():
        customers.append(customer)
        spending.append(data['total'])

    fig = px.bar(
        x=customers,
        y=spending,
        labels={'x': 'Customer', 'y': 'Total Spending (₹)'},
        title='Customer Spending Overview',
        color=spending,
        color_continuous_scale='Blues'
    )

    fig.update_layout(showlegend=False, height=400, yaxis_tickformat=',')

    return fig


def create_monthly_chart(stats):
    months = []
    revenue = []

    for month, rev in sorted(stats['monthly_revenue'].items()):
        months.append(datetime.strptime(month, '%Y-%m').strftime('%B %Y'))
        revenue.append(rev)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=months,
        y=revenue,
        mode='lines+markers',
        line=dict(color='#2196f3', width=3),
        marker=dict(size=10)
    ))

    fig.update_layout(
        title='Monthly Revenue Trend',
        xaxis_title='Month',
        yaxis_title='Revenue (₹)',
        height=400,
        yaxis_tickformat=',',
        hovermode='x unified'
    )

    return fig


def create_product_chart(transactions_df):
    product_counts = transactions_df['product'].value_counts()

    fig = px.pie(
        values=product_counts.values,
        names=product_counts.index,
        title='Product Purchase Distribution',
        color_discrete_sequence=px.colors.qualitative.Set3
    )

    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(height=400)

    return fig


def main():
    st.markdown('<div class="main-header">💬 Transaction Chatbot</div>', unsafe_allow_html=True)
    st.markdown("Ask questions about customer transactions using natural language!")

    chatbot = load_chatbot()

    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'show_stats' not in st.session_state:
        st.session_state.show_stats = True

    # Sidebar
    with st.sidebar:
        st.header("📊 Dashboard")
        stats = chatbot.get_statistics()

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Transactions", stats['total_transactions'])
            st.metric("Unique Customers", len(stats['customers']))
        with col2:
            st.metric("Total Revenue", format_currency(stats['total_revenue']))
            st.metric("Avg Transaction", format_currency(stats['avg_transaction']))

        st.markdown("---")

        st.subheader("💡 Try These Questions")
        for q in [
            "Show me Riya's purchase history",
            "What is Amit's total spending?",
            "What was purchased in January?",
            "Which product was purchased most often?"
        ]:
            if st.button(q, use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": q})
                st.session_state.messages.append(
                    {"role": "assistant", "content": chatbot.chat(q)}
                )
                st.rerun()

        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            chatbot.conversation_history = []
            st.rerun()

        st.session_state.show_stats = st.checkbox("Show Analytics", value=True)

    if st.session_state.show_stats:
        transactions_df = pd.DataFrame(chatbot.transactions)
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(create_spending_chart(stats), use_container_width=True)
        with col2:
            st.plotly_chart(create_monthly_chart(stats), use_container_width=True)
        st.plotly_chart(create_product_chart(transactions_df), use_container_width=True)

    # Chat
    st.subheader("💬 Chat Interface")
    for msg in st.session_state.messages:
        css = "user-message" if msg["role"] == "user" else "bot-message"
        icon = "👤 You:" if msg["role"] == "user" else "🤖 Bot:"
        st.markdown(
            f'<div class="chat-message {css}"><b>{icon}</b> {msg["content"]}</div>',
            unsafe_allow_html=True
        )

    user_input = st.chat_input("Ask a question about transactions...")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.session_state.messages.append(
            {"role": "assistant", "content": chatbot.chat(user_input, top_k=5)}
        )
        st.rerun()


if __name__ == "__main__":
    main()
