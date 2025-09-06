"""
Agentic RAG Implementation with Memory and Tools
An advanced RAG system using LangGraph agents with memory and multiple tools.
"""

import os
import time
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv

# Import common functionality
from rag_common import setup_environment, setup_knowledge_base

# Load environment variables
load_dotenv()

def create_retrieval_tool(vector_store):
    """Create a retrieval tool for the agent."""
    @tool
    def retrieve_documents(query: str) -> str:
        """
        Retrieve relevant documents from the knowledge base based on a query.
        
        Args:
            query: The search query to find relevant information
            
        Returns:
            Retrieved documents as a formatted string
        """
        retrieved_docs = vector_store.similarity_search(query, k=5)
        formatted_docs = "\n\n".join([
            f"Document {i+1}:\n{doc.page_content}" 
            for i, doc in enumerate(retrieved_docs)
        ])
        return formatted_docs
    
    return retrieve_documents

def create_analysis_tool():
    """Create an analysis tool for the agent."""
    @tool
    def analyze_query(query: str) -> str:
        """
        Analyze a query to understand what type of information is being requested.
        
        Args:
            query: The user's question or request
            
        Returns:
            Analysis of the query type and requirements
        """
        query_lower = query.lower()
        
        if any(word in query_lower for word in ['what', 'define', 'explain', 'describe']):
            return f"Query type: Definition/Explanation request for '{query}'"
        elif any(word in query_lower for word in ['how', 'process', 'steps', 'method']):
            return f"Query type: Process/Method inquiry about '{query}'"
        elif any(word in query_lower for word in ['why', 'reason', 'cause', 'because']):
            return f"Query type: Reasoning/Cause analysis for '{query}'"
        elif any(word in query_lower for word in ['compare', 'difference', 'vs', 'versus']):
            return f"Query type: Comparison request for '{query}'"
        else:
            return f"Query type: General information request about '{query}'"
    
    return analyze_query

def create_summarization_tool():
    """Create a summarization tool for the agent."""
    @tool
    def summarize_content(content: str) -> str:
        """
        Summarize the given content to extract key points.
        
        Args:
            content: The content to summarize
            
        Returns:
            A concise summary of the key points
        """
        # Simple summarization logic
        sentences = content.split('. ')
        if len(sentences) <= 3:
            return content
        
        # Take first few sentences and last sentence if available
        summary_parts = sentences[:2]
        if len(sentences) > 2:
            summary_parts.append(sentences[-1])
        
        return '. '.join(summary_parts) + '.'
    
    return summarize_content

def create_agent_rag(vector_store):
    """Create an agent-based RAG system with memory and tools."""
    # Initialize LLM with system message for better responses
    llm = init_chat_model("gemini-2.5-flash", model_provider="google_genai")
    
    # Create tools
    retrieval_tool = create_retrieval_tool(vector_store)
    analysis_tool = create_analysis_tool()
    summarization_tool = create_summarization_tool()
    
    tools = [retrieval_tool, analysis_tool, summarization_tool]
    
    # Create memory for conversation history
    memory = MemorySaver()
    
    # Create the ReAct agent with tools and memory
    agent_executor = create_react_agent(
        llm, 
        tools, 
        checkpointer=memory
    )
    
    return agent_executor, memory

def main():
    """Main function to run the agentic RAG."""
    print("🤖 Agentic RAG System with Memory and Tools")
    print("=" * 60)
    
    try:
        # Setup environment
        print("Setting up environment...")
        setup_environment()
        
        # Setup knowledge base
        print("Setting up knowledge base...")
        vector_store = setup_knowledge_base()
        print("✅ Knowledge base ready!")
        
        # Create agent
        print("Creating agent with memory and tools...")
        agent_executor, memory = create_agent_rag(vector_store)
        print("✅ Agent ready!")
        
        # Create conversation config for memory
        conversation_config = {
            "configurable": {"thread_id": f"agentic_rag_{int(time.time())}"}
        }
        
        print("\n💬 Chat with the Agentic RAG system (type 'quit' to exit):")
        print("🔧 Available tools: retrieve_documents, analyze_query, summarize_content")
        print("-" * 60)
        
        while True:
            # Get user input
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not user_input:
                continue
            
            # Process query with agent
            try:
                print("🤔 Agent is thinking and using tools...")
                
                # Stream the agent's response
                response_parts = []
                for event in agent_executor.stream(
                    {"messages": [HumanMessage(content=user_input)]},
                    stream_mode="values",
                    config=conversation_config,
                ):
                    if event["messages"]:
                        last_message = event["messages"][-1]
                        if hasattr(last_message, 'content') and last_message.content:
                            response_parts.append(last_message.content)
                
                response = " ".join(response_parts) if response_parts else "No response generated."
                print(f"\n🤖 Agent: {response}")
                
            except Exception as e:
                print(f"❌ Error: {e}")

    except Exception as e:
        print(f"❌ Setup failed: {e}")
        print("\nPlease ensure:")
        print("1. GOOGLE_API_KEY is set in your environment")
        print("2. Ollama is running (ollama serve)")
        print("3. nomic-embed-text model is available (ollama pull nomic-embed-text)")

if __name__ == "__main__":
    main()
