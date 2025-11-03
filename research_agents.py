"""
Script to research best equity analysis agents and open source solutions using Gemini API
"""
import os
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Configure Gemini API - using GOOGLE_API_KEY as per Google ADK standard
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY not found in .env file")

genai.configure(api_key=api_key)

# Initialize Gemini model - Using the most advanced research model
# gemini-2.5-pro: Latest and most capable model for complex research, reasoning, and analysis tasks
# Better for: Detailed research, complex queries, high-quality outputs, latest features
model = genai.GenerativeModel('gemini-2.5-pro')

def research_equity_agents():
    """Research best equity analysis agents and open source solutions"""
    
    questions = [
        "What are the best open source equity analysis AI agents or frameworks available? List specific GitHub repositories or projects.",
        "What are the key components and architecture of professional equity research AI systems?",
        "What are the best practices for building multi-agent financial analysis systems?",
        "What open source financial data APIs or libraries are commonly used for equity analysis? (Python libraries)",
        "What are the typical agent roles in an equity research system and what tasks does each handle?"
    ]
    
    print("=" * 80)
    print("RESEARCHING EQUITY ANALYSIS AGENTS AND BEST PRACTICES")
    print("=" * 80)
    print()
    
    results = {}
    
    for i, question in enumerate(questions, 1):
        print(f"Question {i}: {question}")
        print("-" * 80)
        
        try:
            # 
            # WHAT HAPPENS WHEN model.generate_content() IS CALLED:
            # 
            # Step 1: Your prompt/question is sent to Google's Gemini API servers
            # Step 2: The model processes your query using its pre-trained knowledge (training data)
            # Step 3: For Gemini 1.5 models, they have access to information up to their training cutoff
            # Step 4: The model generates a coherent response based on patterns it learned
            # Step 5: Returns a GenerateContentResponse object containing:
            #         - response.text: The generated answer
            #         - response.candidates: Detailed metadata about generation
            #         - Other metadata like usage stats, finish reasons, etc.
            #
            # NOTE ON GOOGLE SEARCH:
            # - Gemini 1.5 models do NOT automatically search the web by default
            # - To add web search, we can:
            #   1. Use Google's Grounding API (requires additional setup)
            #   2. Add external search APIs (Serper, Tavily, etc.) and feed results to Gemini
            #   3. Use Google ADK's built-in search tools (for the multi-agent system)
            #
            # For this research script, we're using Gemini's training data which includes
            # general knowledge about equity analysis, but may not have the latest GitHub repos.
            # We can enhance this later with external search tools in the full multi-agent system.
            
            response = model.generate_content(
                question,
                generation_config={
                    "temperature": 0.7,  # Controls randomness (0=deterministic, 1=creative)
                    "top_p": 0.95,       # Nucleus sampling threshold
                    "top_k": 40,         # Limits sampling to top K tokens
                    "max_output_tokens": 4096,  # Increased for Pro model - allows longer, more detailed responses
                }
            )
            
            # Extract the text response
            answer = response.text
            
            # Display generation metadata if available
            if hasattr(response, 'usage_metadata'):
                print(f"\n[Tokens used: {response.usage_metadata.total_token_count}]")
            results[f"Q{i}"] = {
                "question": question,
                "answer": answer
            }
            
            print(answer)
            print()
            print("=" * 80)
            print()
            
        except Exception as e:
            print(f"Error: {e}")
            print()
    
    return results

if __name__ == "__main__":
    try:
        results = research_equity_agents()
        
        # Save results to file
        with open("research_results.txt", "w", encoding="utf-8") as f:
            f.write("EQUITY ANALYSIS AGENTS RESEARCH RESULTS\n")
            f.write("=" * 80 + "\n\n")
            for key, value in results.items():
                f.write(f"{key}: {value['question']}\n")
                f.write("-" * 80 + "\n")
                f.write(f"{value['answer']}\n\n")
                f.write("=" * 80 + "\n\n")
        
        print("Research complete! Results saved to research_results.txt")
        
    except Exception as e:
        print(f"Failed to run research: {e}")
        import traceback
        traceback.print_exception(e)

