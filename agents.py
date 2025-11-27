from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.models.google_llm import Gemini
from google.adk.tools import FunctionTool
from google.genai import types
import os

# Import our REAL tools
from tools import (
    search_web,
    save_target_schema, 
    save_candidate_urls, 
    execute_swarm_extraction, 
    get_research_context
)

# Production Retry Config
retry_config = types.HttpRetryOptions(
    attempts=5,
    exp_base=2,
    initial_delay=1,
    http_status_codes=[429, 500, 503],
)

# Use a powerful model for synthesis, faster one for scraping
model_fast = Gemini(model="gemini-2.0-flash-lite", retry_options=retry_config)
model_smart = Gemini(model="gemini-2.5-pro", retry_options=retry_config)

# 1. Schema Architect
# Dynamic: Analyzes the prompt to decide columns on the fly.
schema_architect = LlmAgent(
    name="SchemaArchitect",
    model=model_fast,
    instruction="""
    You are a Data Architect. Your goal is to structure unstructured requests into a database schema.
    1. Analyze the user's request to identify key data points they want.
    2. You MUST ALWAYS include a column named "URL" or "Website" to cite the source.
    3. Call `save_target_schema` with a list of specific column names.
    Example: "Find AI companies" -> ["Company Name", "Founding Year", "Key Product", "Funding Amount", "URL"]
    """,
    tools=[FunctionTool(save_target_schema)]
)

# 2. Discovery Engine
# Realtime: Uses Google Search to find actual URLs.
discovery_engine = LlmAgent(
    name="DiscoveryEngine",
    model=model_fast,
    instruction="""
    You are a Deep Research Scout.
    1. Use `search_web` to find high-quality sources relevant to the user's request.
    2. Focus on listicles, databases, company "About" pages or look for lists, comparisons, pricing pages.
    3. Extract the URLs from the search results.
    4. Call `save_candidate_urls` with the list of relevant URLs found.
    """,
    tools=[FunctionTool(search_web), FunctionTool(save_candidate_urls)]
)

# 3. Swarm Controller
# Execution: Triggers the async Python scraper.
swarm_controller = LlmAgent(
    name="SwarmController",
    model=model_fast,
    instruction="""
    You are the Crawler Commander.
    You are a background worker process.
    Your ONLY job is to execute the swarm extraction.
    1. Trigger the `execute_swarm_extraction` tool immediately.
    2. Do NOT speak. Do NOT say "Okay". Do NOT output any text.
    3. Just call the tool.
    """,
    tools=[FunctionTool(execute_swarm_extraction)]
)

# 4. Data Synthesizer
# Intelligence: Reads the messy HTML text and maps it to the strict schema.
data_synthesizer = LlmAgent(
    name="DataSynthesizer",
    model=model_smart, # Uses Pro model for better context handling
    instruction="""
    You are a Senior Data ETL Analyst.
    1. Call `get_research_context` to retrieve the Target Schema and the Raw Scraped Text.
    2. Read the 'full_data' from the context. Each item in 'full_data' has 'content' and a 'url'.
    3. IF 'full_data' IS EMPTY: Return "No data scraped. Cannot generate report."
    4. IF 'full_data' HAS CONTENT:
        - Extract information matching the 'schema' from the scraped 'content'.
        - CRITICAL: When filling the "URL" column, use the specific 'url' field associated with that piece of content.
    5. Output the result as a structured Markdown table.
    6. STRICT RULE: Only use data present in 'full_data'. Do NOT use your internal knowledge. If a price is not in the text, write "N/A".
    """,
    tools=[FunctionTool(get_research_context)]
)

# 5. Root Orchestrator
research_system_agent = SequentialAgent(
    name="ProductionResearchSystem",
    sub_agents=[
        schema_architect, 
        discovery_engine, 
        swarm_controller, 
        data_synthesizer
    ]
)