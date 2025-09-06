"""
Streamlit Web Application for Agentic RAG System
A beautiful web interface for both Simple Chain RAG and Agentic RAG applications.
"""

import streamlit as st
import os
import time
from datetime import datetime
from streamlit_chat import message
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from simple_chain_rag import simple_rag_query, init_chat_model
from agentic_rag import create_agent_rag
from rag_common import setup_environment, setup_knowledge_base

# Page configuration
st.set_page_config(
    page_title="🤖 Agentic RAG System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    
    .status-success {
        background-color: #d4edda;
        color: #155724;
        padding: 0.75rem;
        border-radius: 0.375rem;
        border: 1px solid #c3e6cb;
        margin: 1rem 0;
    }
    
    .status-error {
        background-color: #f8d7da;
        color: #721c24;
        padding: 0.75rem;
        border-radius: 0.375rem;
        border: 1px solid #f5c6cb;
        margin: 1rem 0;
    }
    
    .status-warning {
        background-color: #fff3cd;
        color: #856404;
        padding: 0.75rem;
        border-radius: 0.375rem;
        border: 1px solid #ffeaa7;
        margin: 1rem 0;
    }
    
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
    }
    
    .chat-container {
        background-color: #ffffff;
        border-radius: 1rem;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables."""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'rag_mode' not in st.session_state:
        st.session_state.rag_mode = 'Simple Chain RAG'
    if 'system_initialized' not in st.session_state:
        st.session_state.system_initialized = False
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = None
    if 'llm' not in st.session_state:
        st.session_state.llm = None
    if 'agent_executor' not in st.session_state:
        st.session_state.agent_executor = None
    if 'conversation_config' not in st.session_state:
        st.session_state.conversation_config = None
    if 'knowledge_base_loaded' not in st.session_state:
        st.session_state.knowledge_base_loaded = False
    if 'current_document_url' not in st.session_state:
        st.session_state.current_document_url = "https://lilianweng.github.io/posts/2023-06-23-agent/"

def display_header():
    """Display the main header."""
    st.markdown('<h1 class="main-header">🤖 Agentic RAG System</h1>', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align: center; color: #666; margin-bottom: 2rem;">
        Powered by Gemini API, LangChain, LangGraph, and Ollama
    </div>
    """, unsafe_allow_html=True)

def check_system_status():
    """Check and display system status."""
    st.sidebar.markdown("## 🔍 System Status")
    
    # Check API keys first
    gemini_key = os.environ.get("GOOGLE_API_KEY")
    if gemini_key and gemini_key.strip():
        st.sidebar.markdown('<div class="status-success">✅ Gemini API key configured</div>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<div class="status-error">❌ Gemini API key missing</div>', unsafe_allow_html=True)
        st.sidebar.markdown("""
        **Please check your .env file:**
        ```
        GOOGLE_API_KEY=your_gemini_api_key_here
        ```
        """)
        return False
    
    # Check Ollama connection
    with st.spinner("Checking Ollama connection..."):
        try:
            import requests
            response = requests.get("http://localhost:11434/api/tags", timeout=5)
            ollama_status = response.status_code == 200
        except:
            ollama_status = False
    
    if ollama_status:
        st.sidebar.markdown('<div class="status-success">✅ Ollama is running and ready</div>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<div class="status-error">❌ Ollama is not running</div>', unsafe_allow_html=True)
        st.sidebar.markdown("""
        **Please:**
        1. Install Ollama from https://ollama.ai/
        2. Start Ollama: `ollama serve`
        3. Pull model: `ollama pull nomic-embed-text`
        """)
        return False
    
    # Check LangSmith
    langsmith_key = os.environ.get("LANGSMITH_API_KEY")
    if langsmith_key and langsmith_key.strip():
        st.sidebar.markdown('<div class="status-success">✅ LangSmith tracing enabled</div>', unsafe_allow_html=True)
        st.sidebar.markdown(f"""
        **Project:** `{os.environ.get("LANGSMITH_PROJECT", "agentic-rag")}`
        """)
    else:
        st.sidebar.markdown('<div class="status-warning">⚠️ LangSmith tracing disabled</div>', unsafe_allow_html=True)
        st.sidebar.markdown("""
        **To enable tracing:**
        ```
        LANGSMITH_API_KEY=your_langsmith_key
        LANGSMITH_PROJECT=agentic-rag
        ```
        """)
    
    return True

def initialize_system():
    """Initialize the RAG system."""
    if st.session_state.system_initialized and st.session_state.knowledge_base_loaded:
        return True
    
    with st.spinner("Initializing RAG system..."):
        try:
            # Setup environment
            setup_environment()
            
            # Initialize LLM
            llm = init_chat_model("gemini-2.5-flash", model_provider="google_genai")
            st.session_state.llm = llm
            
            # Setup knowledge base with current document URL
            vector_store = setup_knowledge_base(st.session_state.current_document_url)
            st.session_state.vector_store = vector_store
            
            # Create agent for agentic RAG mode
            agent_executor, memory = create_agent_rag(vector_store)
            st.session_state.agent_executor = agent_executor
            
            # Create conversation config
            st.session_state.conversation_config = {"configurable": {"thread_id": f"streamlit_{int(time.time())}"}}
            
            st.session_state.system_initialized = True
            st.session_state.knowledge_base_loaded = True
            return True
            
        except Exception as e:
            st.error(f"Failed to initialize system: {str(e)}")
            return False

def refresh_knowledge_base():
    """Refresh the knowledge base with updated documents."""
    with st.spinner("Refreshing knowledge base..."):
        try:
            # Clear existing knowledge base
            st.session_state.knowledge_base_loaded = False
            st.session_state.system_initialized = False
            
            # Setup environment
            setup_environment()
            
            # Initialize LLM
            llm = init_chat_model("gemini-2.5-flash", model_provider="google_genai")
            st.session_state.llm = llm
            
            # Setup knowledge base with fresh data using current URL
            vector_store = setup_knowledge_base(st.session_state.current_document_url)
            st.session_state.vector_store = vector_store
            
            # Create agent
            agent_executor, memory = create_agent_rag(vector_store)
            st.session_state.agent_executor = agent_executor
            
            # Create new conversation config
            st.session_state.conversation_config = {"configurable": {"thread_id": f"streamlit_{int(time.time())}"}}
            
            st.session_state.system_initialized = True
            st.session_state.knowledge_base_loaded = True
            
            st.success("✅ Knowledge base refreshed successfully!")
            return True
            
        except Exception as e:
            st.error(f"Failed to refresh knowledge base: {str(e)}")
            return False

def display_mode_selection():
    """Display RAG mode selection."""
    st.sidebar.markdown("## ⚙️ RAG Mode")
    
    mode = st.sidebar.selectbox(
        "Choose RAG Mode:",
        ["Simple Chain RAG", "Agentic RAG"],
        index=0
    )
    
    st.session_state.rag_mode = mode
    
    # Display mode description
    if mode == "Simple Chain RAG":
        st.sidebar.markdown("""
        **Simple Chain RAG:**
        - Direct retrieval and generation
        - No memory or tools
        - Faster responses
        - Best for simple Q&A
        """)
        
        # Simple Chain RAG specific settings
        st.sidebar.markdown("## 🔧 Simple Chain Settings")
        
        col1, col2 = st.sidebar.columns(2)
        
        with col1:
            show_context = st.checkbox(
                "Show Context", 
                value=st.session_state.get('show_context', False),
                help="Display retrieved documents"
            )
            st.session_state.show_context = show_context
        
        with col2:
            show_reasoning = st.checkbox(
                "Chain of Thoughts", 
                value=st.session_state.get('show_reasoning', False),
                help="Show reasoning process"
            )
            st.session_state.show_reasoning = show_reasoning
        
        # Show current settings
        if show_context or show_reasoning:
            st.sidebar.markdown("**Active Features:**")
            if show_context:
                st.sidebar.markdown("📚 Context Display")
            if show_reasoning:
                st.sidebar.markdown("🧠 Chain of Thoughts")
    else:
        st.sidebar.markdown("""
        **Agentic RAG:**
        - Multiple tools available
        - Conversation memory
        - Iterative reasoning
        - Best for complex queries
        """)

def display_metrics():
    """Display system metrics."""
    st.sidebar.markdown("## 📊 Metrics")
    
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        # Count conversation pairs (Q&A = 1 conversation)
        conversation_count = len([msg for msg in st.session_state.messages if msg["role"] == "user"])
        st.metric("Conversations", conversation_count)
    
    with col2:
        st.metric("Mode", st.session_state.rag_mode.split()[0])
    
    # Refresh button
    st.sidebar.markdown("## 🔄 Knowledge Base")
    if st.sidebar.button("🔄 Refresh Knowledge Base", use_container_width=True):
        refresh_knowledge_base()
        st.rerun()
    
    # Show knowledge base status
    if st.session_state.knowledge_base_loaded:
        st.sidebar.markdown('<div class="status-success">✅ Knowledge base loaded</div>', unsafe_allow_html=True)
        st.sidebar.markdown(f"**Current Document:**")
        st.sidebar.markdown(f"`{st.session_state.current_document_url}`")
    else:
        st.sidebar.markdown('<div class="status-warning">⚠️ Knowledge base not loaded</div>', unsafe_allow_html=True)

def process_message(user_input):
    """Process user message and generate response."""
    if not st.session_state.system_initialized:
        return "System not initialized. Please check the status."
    
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": user_input, "timestamp": datetime.now()})
    
    # Generate response based on selected mode
    try:
        if st.session_state.rag_mode == "Simple Chain RAG":
            response = process_simple_chain_rag(user_input)
        else:  # Agentic RAG
            response = process_agentic_rag(user_input)
        
        # Add assistant response to history
        st.session_state.messages.append({"role": "assistant", "content": response, "timestamp": datetime.now()})
        
        return response
        
    except Exception as e:
        error_msg = f"Error processing message: {str(e)}"
        st.session_state.messages.append({"role": "assistant", "content": error_msg, "timestamp": datetime.now()})
        return error_msg

def process_simple_chain_rag(user_input):
    """Process message using simple chain RAG."""
    try:
        # Get settings from session state
        show_context = st.session_state.get('show_context', False)
        show_reasoning = st.session_state.get('show_reasoning', False)
        
        response = simple_rag_query(
            st.session_state.vector_store, 
            user_input, 
            st.session_state.llm, 
            show_context, 
            show_reasoning, 
            streamlit_mode=True
        )
        return response
    except Exception as e:
        return f"Error in simple chain RAG: {str(e)}"

def process_agentic_rag(user_input):
    """Process message using agentic RAG."""
    try:
        from langchain_core.messages import HumanMessage
        
        response_parts = []
        for event in st.session_state.agent_executor.stream(
            {"messages": [HumanMessage(content=user_input)]},
            stream_mode="values",
            config=st.session_state.conversation_config,
        ):
            if event["messages"]:
                last_message = event["messages"][-1]
                if hasattr(last_message, 'content') and last_message.content:
                    response_parts.append(last_message.content)
        
        return " ".join(response_parts) if response_parts else "No response generated."
    except Exception as e:
        return f"Error in agentic RAG: {str(e)}"

def display_chat_interface():
    """Display the chat interface."""
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    # Display conversation history
    for i, msg in enumerate(st.session_state.messages):
        if msg["role"] == "user":
            message(msg["content"], is_user=True, key=f"user_{i}")
        else:
            message(msg["content"], is_user=False, key=f"assistant_{i}")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Chat input
    user_input = st.text_input(
        "Ask me anything about the knowledge base:",
        placeholder="e.g., What is Task Decomposition?",
        key="chat_input"
    )
    
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        if st.button("🚀 Send", type="primary", use_container_width=True):
            if user_input:
                with st.spinner("Thinking..."):
                    response = process_message(user_input)
                st.rerun()
    
    with col2:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    
    with col3:
        if st.button("📊 View Traces", use_container_width=True):
            if os.environ.get("LANGSMITH_API_KEY"):
                st.markdown(f"[🔗 View LangSmith Traces](https://smith.langchain.com/)")
                st.info("Click the link above to view your traces in LangSmith")
            else:
                st.warning("LangSmith tracing is not enabled. Add LANGSMITH_API_KEY to your .env file to enable tracing.")


def display_example_queries():
    """Display example queries."""
    st.sidebar.markdown("## 💡 Example Queries")
    
    example_queries = [
        "What is Task Decomposition?",
        "What are common ways of doing task decomposition?",
        "Explain the Tree of Thoughts method",
        "What are the components of an LLM-powered agent?",
        "How does Chain of Thought work?"
    ]
    
    for query in example_queries:
        if st.sidebar.button(f"💬 {query}", key=f"example_{query}", use_container_width=True):
            st.session_state.chat_input = query
            st.rerun()

def main():
    """Main application function."""
    initialize_session_state()
    display_header()
    
    # Check system status
    if not check_system_status():
        st.error("System not ready. Please check the status in the sidebar.")
        return
    
    # Initialize system
    if not initialize_system():
        st.error("Failed to initialize system.")
        return
    
    # Display mode selection and metrics
    display_mode_selection()
    display_metrics()
    display_example_queries()
    
    # Main chat interface
    st.markdown("## 💬 Chat Interface")
    display_chat_interface()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; margin-top: 2rem;">
        Built with ❤️ using Streamlit, LangChain, and LangGraph
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
