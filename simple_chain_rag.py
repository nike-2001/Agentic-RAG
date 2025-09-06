"""
Simple Chain-based RAG Implementation
A straightforward RAG system without tools or memory - just retrieval and generation.
"""

import os
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

# Import common functionality
from rag_common import setup_environment, setup_knowledge_base

# Load environment variables
load_dotenv()

def simple_rag_query(vector_store, query, llm, show_context=False, show_reasoning=False, streamlit_mode=False):
    """Perform a simple RAG query: retrieve relevant documents and generate answer."""
    # Retrieve relevant documents
    retrieved_docs = vector_store.similarity_search(query, k=3)
    
    # Format retrieved content
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    
    # Show context if requested (different handling for CLI vs Streamlit)
    if show_context:
        if streamlit_mode:
            # For Streamlit, we'll include context in the response
            context_display = "\n\n📚 **Retrieved Context:**\n"
            for i, doc in enumerate(retrieved_docs, 1):
                context_display += f"\n**Document {i}:**\n{doc.page_content[:300]}...\n"
            context_display += "\n" + "="*50 + "\n"
        else:
            # For CLI, print to console
            print("\n📚 Retrieved Context:")
            print("-" * 50)
            for i, doc in enumerate(retrieved_docs, 1):
                print(f"Document {i}:")
                print(f"Content: {doc.page_content[:200]}...")
                print("-" * 30)
    
    # Create system message with context and reasoning instructions
    system_content = f"""
You are a helpful assistant. Use the following context to answer the user's question.
If the context doesn't contain enough information to answer the question, say so.

Context:
{context}

"""
    
    if show_reasoning:
        system_content += """
Please provide your reasoning process in the following format:
1. First, analyze what the user is asking
2. Then, identify which parts of the context are most relevant
3. Finally, synthesize the information to provide a comprehensive answer

Format your response as:
REASONING: [Your step-by-step thinking process]
ANSWER: [Your final answer]
"""
    
    system_message = SystemMessage(content=system_content)
    
    # Create human message with the query
    human_message = HumanMessage(content=query)
    
    # Generate response
    response = llm.invoke([system_message, human_message])
    
    # Format final response
    final_response = response.content
    
    # Add context to response if in Streamlit mode and context is enabled
    if show_context and streamlit_mode:
        final_response = context_display + final_response
    
    return final_response

def main():
    """Main function to run the simple chain RAG."""
    print("🤖 Simple Chain RAG System with Context & Chain of Thoughts")
    print("=" * 60)
    
    try:
        # Setup environment
        print("Setting up environment...")
        setup_environment()
        
        # Initialize LLM
        print("Initializing LLM...")
        llm = init_chat_model("gemini-2.5-flash", model_provider="google_genai")
        
        # Setup knowledge base
        print("Setting up knowledge base...")
        vector_store = setup_knowledge_base()
        print("✅ Knowledge base ready!")
        
        print("\n💬 Chat with the RAG system (type 'quit' to exit):")
        print("🔧 Commands:")
        print("  - 'context on/off' - Toggle context display")
        print("  - 'reasoning on/off' - Toggle chain of thoughts")
        print("  - 'settings' - Show current settings")
        print("-" * 60)
        
        # Settings
        show_context = False
        show_reasoning = False
        
        while True:
            # Get user input
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() == 'context on':
                show_context = True
                print("✅ Context display enabled")
                continue
            elif user_input.lower() == 'context off':
                show_context = False
                print("❌ Context display disabled")
                continue
            elif user_input.lower() == 'reasoning on':
                show_reasoning = True
                print("✅ Chain of thoughts enabled")
                continue
            elif user_input.lower() == 'reasoning off':
                show_reasoning = False
                print("❌ Chain of thoughts disabled")
                continue
            elif user_input.lower() == 'settings':
                print(f"\n📊 Current Settings:")
                print(f"  Context Display: {'✅ ON' if show_context else '❌ OFF'}")
                print(f"  Chain of Thoughts: {'✅ ON' if show_reasoning else '❌ OFF'}")
                continue
            
            # Process query
            try:
                print("🤔 Thinking...")
                response = simple_rag_query(vector_store, user_input, llm, show_context, show_reasoning)
                print(f"\n🤖 Assistant: {response}")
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
