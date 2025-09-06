"""
Common functionality for RAG systems.
Contains shared utilities for document loading, vector store creation, and environment setup.
"""

import os
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
import bs4
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def setup_langsmith(project_name="agentic-rag"):
    """Setup LangSmith tracing if API key is available."""
    langsmith_key = os.environ.get("LANGSMITH_API_KEY")
    if langsmith_key and langsmith_key.strip():
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
        os.environ["LANGCHAIN_API_KEY"] = langsmith_key
        os.environ["LANGCHAIN_PROJECT"] = os.environ.get("LANGSMITH_PROJECT", project_name)
        print(f"✅ LangSmith tracing enabled for project: {project_name}")
        return True
    else:
        print("⚠️ LangSmith tracing disabled (no API key)")
        return False

def setup_environment():
    """Setup environment variables and check configurations."""
    # Setup LangSmith tracing
    setup_langsmith()
    
    # Check for required API keys
    if not os.environ.get("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY environment variable is required")
    
    # Check Ollama connection
    try:
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code != 200:
            raise ConnectionError("Ollama is not running")
    except Exception as e:
        raise ConnectionError(f"Cannot connect to Ollama: {e}")

def create_vector_store():
    """Create and return a vector store with Ollama embeddings."""
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url="http://localhost:11434"
    )
    return InMemoryVectorStore(embeddings)

def load_documents(urls=None):
    """Load documents from URLs and chunk them."""
    if urls is None:
        urls = ["https://lilianweng.github.io/posts/2023-06-23-agent/"]
    
    if isinstance(urls, str):
        urls = [urls]
    
    # Load web documents with generic parsing
    loader = WebBaseLoader(
        web_paths=urls,
        bs_kwargs=dict(
            parse_only=bs4.SoupStrainer(
                # Generic selectors that work for most websites
                ["article", "main", "div", "section", "p", "h1", "h2", "h3", "h4", "h5", "h6"]
            )
        ),
    )
    documents = loader.load()
    
    # If no documents loaded, try without CSS filtering
    if not documents or all(len(doc.page_content.strip()) < 50 for doc in documents):
        print("⚠️ No content found with CSS filtering, trying generic loading...")
        loader = WebBaseLoader(web_paths=urls)
        documents = loader.load()
    
    # Filter out very short documents
    documents = [doc for doc in documents if len(doc.page_content.strip()) > 50]
    
    if not documents:
        raise RuntimeError(f"No meaningful content found in the provided URLs: {urls}")
    
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)
    
    print(f"✅ Loaded {len(chunks)} document chunks from {len(urls)} URL(s)")
    return chunks

def setup_knowledge_base(urls=None):
    """Setup the complete knowledge base."""
    # Create vector store
    vector_store = create_vector_store()
    
    # Load and chunk documents
    documents = load_documents(urls)
    
    # Add documents to vector store
    vector_store.add_documents(documents)
    
    return vector_store
