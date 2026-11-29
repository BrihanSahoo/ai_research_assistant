AI Research Assistant | Agentic Hybrid RAG

An AI-powered research assistant built using Python, FastAPI, Gemini LLM, and LangGraph. It combines web search, Retrieval-Augmented Generation (RAG), and hybrid information retrieval to generate relevant, context-aware research responses through an iterative reasoning and refinement workflow.

Features
Agentic Workflow: Multi-node research orchestration using LangGraph.
Hybrid RAG: Combines semantic search and BM25 keyword retrieval.
Reciprocal Rank Fusion (RRF): Merges multiple retrieval results to improve relevance.
Document Reranking: Prioritizes the most relevant retrieved documents.
Web Search: Integrates DuckDuckGo to gather external information.
Vector Storage: Uses ChromaDB for persistent embedding storage and semantic retrieval.
LLM Integration: Uses Gemini for research, answer generation, and evaluation.
Iterative Refinement: Evaluates generated answers and repeats the research process until quality criteria are met or the iteration limit is reached.
State Management: Maintains workflow state and conversational context across research iterations.
Tech Stack
Language: Python
Backend: FastAPI
LLM: Google Gemini
Orchestration: LangChain, LangGraph
Embeddings: Hugging Face
Vector Database: ChromaDB
Retrieval: Semantic Search, BM25, RRF, Reranking
Web Search: DuckDuckGo
Architecture
User submits a research query.
LangGraph analyzes the query and plans the research workflow.
DuckDuckGo fetches relevant information from the web.
ChromaDB retrieves relevant context using semantic search.
BM25 performs keyword-based retrieval.
RRF combines the retrieval results, followed by reranking.
Retrieved context is passed to Gemini for answer generation.
An evaluation node assesses the generated response.
If improvement is needed, the workflow loops back for additional research and refinement.
The final response is returned with workflow state maintained.
Installation
bash
git clone https://github.com/BrihanSahoo/ai_research_assistant.git

cd ai_research_assistant

python -m venv venv


Activate the virtual environment:

bash
# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate


Install dependencies:

bash
pip install -r requirements.txt


Configure your .env file:

env
GEMINI_API_KEY=your_api_key


Run the application (adjust the entry point if necessary):

bash
uvicorn main:app --reload

Future Improvements
Streaming research responses
Source citations and verification
Persistent conversation history
Retrieval performance optimization
Research quality evaluation metrics
Author

Brihan Sahoo

GitHub: https://github.com/BrihanSahoo
LinkedIn: https://linkedin.com/in/brihansahoo
Portfolio: https://brihansahoo.netlify.app
