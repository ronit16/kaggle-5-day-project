import os
import asyncio
import uuid
from dotenv import load_dotenv
from google.genai import types

# 1. Load environment variables
load_dotenv()

from google.adk.apps.app import App, ResumabilityConfig
from google.adk.sessions import DatabaseSessionService
from google.adk.runners import Runner
from google.adk.plugins.logging_plugin import LoggingPlugin
from agents import research_system_agent

# --- Configuration ---
PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")

# --- Persistence Layer ---
db_url = "sqlite+aiosqlite:///production_research.db"
session_service = DatabaseSessionService(db_url=db_url)

# --- App Definition ---
research_app = App(
    name="DeepResearchApp",
    root_agent=research_system_agent,
    resumability_config=ResumabilityConfig(is_resumable=True),
    plugins=[LoggingPlugin()]
)

async def main():
    print("🚀 Initializing Production Research System (DEV MODE)...")

    # Initialize Runner
    runner = Runner(
        app=research_app,
        session_service=session_service
    )

    # Test Query
    query_text = "Find the top 5 gaming laptops released in 2025 under $1500 and list their GPU, RAM, and Display specs."
    
    print(f"\n📋 Request: {query_text}\n")

    query_content = types.Content(
        role="user", 
        parts=[types.Part(text=query_text)]
    )

    session_id = str(uuid.uuid4())
    print(f"🆔 Session ID: {session_id}")
    
    session = await session_service.create_session(
        app_name="DeepResearchApp",
        user_id="dev_user",
        session_id=session_id
    )

    async for event in runner.run_async(
        user_id="dev_user",
        session_id=session.id,
        new_message=query_content
    ):
        # FIX: Safely check if content AND parts exist before accessing index [0]
        if event.is_final_response() and event.content and event.content.parts:
            print(f"\n🤖 Final Report:\n{event.content.parts[0].text}")
            
        # FIX: Also check parts for intermediate events
        elif event.content and event.content.parts:
             text = event.content.parts[0].text or ""
             # Only print if there is actual text (ignore empty updates)
             if text.strip():
                 print(f"⚙️ Processing... {text[:100]}...")

if __name__ == "__main__":
    asyncio.run(main())