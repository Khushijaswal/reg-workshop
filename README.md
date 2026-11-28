#### AI Career & Job Recommendation Agent (RAG Workshop)

An AI-powered career assistant built using **LangChain** and **RAG (Retrieval-Augmented Generation)** that analyzes a user's resume and recommends relevant job openings in India. 

#### Features

* **Resume Parsing & RAG (reg.py):** Extracts text from resume.pdf and stores embeddings in a Chroma vector database using HuggingFace (all-MiniLM-L6-v2).
* **Custom Agent Tools (shared_tools.py):** 

  * Live web search powered by DuckDuckGo.
  * Job recommendation tool tailored for Indian job listings and salary ranges (INR).
* **AI Agent (Agent.py, llm.py, system_prompts.py):** Combines resume context and search tools to provide personalized career guidance.

#### Project Structure

* Agent.py – Main AI agent execution script
* reg.py – PDF loader and vector database setup
* shared_tools.py – Custom LangChain tools for search and job recommendations
* llm.py – LLM configuration
* system_prompts.py – System instructions for the agent
