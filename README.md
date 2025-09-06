# Agentic RAG Project

This project contains two distinct RAG (Retrieval-Augmented Generation) implementations:

## 1. Simple Chain RAG (`simple_chain_rag.py`)

A straightforward RAG system without tools or memory, but with enhanced transparency:
- **Simple retrieval**: Direct similarity search from vector store
- **Direct generation**: Single-step answer generation using retrieved context
- **Context display**: Option to show retrieved documents
- **Chain of thoughts**: Option to see reasoning process
- **No memory**: Each query is independent
- **No tools**: Pure retrieval and generation pipeline

### Features:
- Clean, minimal implementation
- Fast responses
- Context transparency (show retrieved documents)
- Chain of thoughts reasoning
- Easy to understand and modify
- Perfect for simple Q&A tasks

## 2. Agentic RAG (`agentic_rag.py`)

An advanced RAG system with memory and tools:
- **Agent-based**: Uses LangGraph ReAct agent
- **Memory**: Maintains conversation history
- **Multiple tools**: 
  - `retrieve_documents`: Search knowledge base
  - `analyze_query`: Understand query intent
  - `summarize_content`: Extract key points
- **Iterative reasoning**: Can perform multiple retrieval steps

### Features:
- Conversational memory
- Tool-based reasoning
- Complex query handling
- Multi-step problem solving

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   Create a `.env` file with:
   ```
   GOOGLE_API_KEY=your_gemini_api_key_here
   LANGSMITH_API_KEY=your_langsmith_key_here  # Optional
   LANGSMITH_PROJECT=agentic-rag              # Optional
   ```

3. **Start Ollama:**
   ```bash
   ollama serve
   ollama pull nomic-embed-text
   ```

## Usage

### Run Streamlit Web Application (Recommended):
```bash
streamlit run app.py
```

### Run Simple Chain RAG (Command Line):
```bash
python simple_chain_rag.py
```

**Commands available:**
- `context on/off` - Toggle context display
- `reasoning on/off` - Toggle chain of thoughts
- `settings` - Show current settings

### Run Agentic RAG (Command Line):
```bash
python agentic_rag.py
```

## Streamlit Web Application Features

The `app.py` provides a beautiful web interface with:

- **🎨 Beautiful UI**: Modern gradient design with custom CSS styling
- **🔄 Mode Switching**: Toggle between Simple Chain RAG and Agentic RAG
- **📚 Context Display**: Show retrieved documents in Simple Chain RAG mode
- **🧠 Chain of Thoughts**: Display reasoning process in Simple Chain RAG mode
- **📊 Real-time Metrics**: Message count and system status
- **📄 Document Management**: Load different documents by URL
- **💬 Interactive Chat**: Real-time conversation with message history
- **🔍 System Status**: Live monitoring of API keys and Ollama connection
- **💡 Example Queries**: Pre-built example questions for quick testing
- **🔄 Knowledge Base Refresh**: Reload documents without restarting

## LangSmith Integration

The application includes comprehensive LangSmith tracing for monitoring and debugging:

- **📊 Trace Monitoring**: All LLM calls, tool usage, and agent steps are traced
- **🔍 Debugging**: Detailed logs of retrieval, generation, and reasoning processes
- **📈 Performance Analytics**: Track response times and token usage
- **🎯 Project Organization**: Separate projects for Simple Chain RAG and Agentic RAG
- **🔗 Direct Access**: Click "View Traces" button to access LangSmith dashboard

### LangSmith Setup:
1. Sign up at [https://smith.langchain.com/](https://smith.langchain.com/)
2. Get your API key from settings
3. Add to `.env` file: `LANGSMITH_API_KEY=your_key`
4. Optional: Set project name with `LANGSMITH_PROJECT=agentic-rag`

## Key Differences

| Feature | Simple Chain RAG | Agentic RAG |
|---------|------------------|-------------|
| Memory | ❌ No memory | ✅ Conversation memory |
| Tools | ❌ No tools | ✅ Multiple tools |
| Complexity | Simple | Advanced |
| Use Case | Quick Q&A | Complex reasoning |
| Response Time | Fast | Slower (more processing) |

## File Structure

```
agentic-rag/
├── simple_chain_rag.py    # Simple RAG with context & reasoning
├── agentic_rag.py        # Advanced RAG with memory & tools
├── rag_common.py         # Shared functionality (no boilerplate)
├── app.py               # Streamlit web interface
├── requirements.txt     # Dependencies
└── README.md           # Documentation
```

### Key Benefits of the Structure:
- **No Code Duplication**: Common functionality in `rag_common.py`
- **Clean Separation**: Each file has a specific purpose
- **Easy Maintenance**: Changes to common functions affect both RAG systems
- **Modular Design**: Easy to extend or modify individual components