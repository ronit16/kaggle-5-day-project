import os
import asyncio
import aiohttp
import json
import logging
from typing import List, Dict, Any
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_fixed
from google.adk.tools.tool_context import ToolContext

logger = logging.getLogger(__name__)

# --- Serper Headers Helper ---
def _get_serper_headers():
    api_key = os.environ.get("SERPER_API_KEY")
    if not api_key:
        raise ValueError("Missing SERPER_API_KEY in .env")
    return {
        'X-API-KEY': api_key,
        'Content-Type': 'application/json'
    }

# --- Tool 1: Search (Always uses Serper for Discovery) ---

async def search_web(query: str) -> List[Dict[str, str]]:
    """
    Performs a Google Search using Serper.dev.
    """
    url = "https://google.serper.dev/search"
    payload = json.dumps({"q": query, "num": 10})
    
    print(f"🔎 [Search] Searching for: {query}")

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, headers=_get_serper_headers(), data=payload) as response:
                if response.status != 200:
                    print(f"❌ Serper Search Error: {response.status}")
                    return []
                
                data = await response.json()
                results = []
                if "organic" in data:
                    for item in data["organic"]:
                        results.append({
                            "title": item.get("title", "No Title"),
                            "href": item.get("link", ""),
                            "body": item.get("snippet", "")
                        })
                return results
    except Exception as e:
        logger.error(f"Search failed: {e}")
        return []

# --- Tool 2A: Scraper - BeautifulSoup (Local/Dev Mode) ---

@retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
async def _bs4_scrape_url(session: aiohttp.ClientSession, url: str) -> Dict:
    """
    Local Scraper using BeautifulSoup4.
    Best for development (Free, fast, but might be blocked by some sites).
    """
    try:
        # Use a standard browser header to avoid basic blocking
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        }
        async with session.get(url, headers=headers, timeout=10) as response:
            if response.status != 200:
                return {"url": url, "error": f"HTTP {response.status}", "content": ""}
            
            html = await response.text()
            soup = BeautifulSoup(html, 'lxml')
            
            # CLEANING: Remove noise tags
            for element in soup(["script", "style", "nav", "footer", "header", "aside", "iframe", "svg", "noscript", "form"]):
                element.decompose()
                
            # CLEANING: Get text and collapse whitespace
            text = soup.get_text(separator=' ', strip=True)
            clean_text = " ".join(text.split())
            
            # Limit content size
            return {"url": url, "content": clean_text[:15000], "status": "success"}
            
    except Exception as e:
        return {"url": url, "error": str(e), "content": ""}

# --- Tool 2B: Scraper - Serper (Production Mode) ---

@retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
async def _serper_scrape_url(session: aiohttp.ClientSession, url: str) -> Dict:
    """
    Cloud Scraper using Serper.dev.
    Best for production (Handles proxies, rendering, and blocks).
    """
    api_url = "https://scrape.serper.dev"
    payload = json.dumps({"url": url})
    
    try:
        async with session.post(api_url, headers=_get_serper_headers(), data=payload) as response:
            if response.status != 200:
                return {"url": url, "error": f"HTTP {response.status}", "content": ""}
            
            data = await response.json()
            content = data.get("text", "") or str(data)[:5000]
            
            return {"url": url, "content": content[:15000], "status": "success"}
    except Exception as e:
        return {"url": url, "error": str(e), "content": ""}

# --- ADK State Tools ---

def save_target_schema(tool_context: ToolContext, columns: List[str]) -> str:
    """Saves the target schema."""
    tool_context.state['research_schema'] = columns
    return f"Schema saved: {columns}"

def save_candidate_urls(tool_context: ToolContext, urls: List[str]) -> str:
    """Saves discovered URLs."""
    unique_urls = list(set(urls))
    tool_context.state['candidate_urls'] = unique_urls
    return f"Saved {len(unique_urls)} URLs."

async def execute_swarm_extraction(tool_context: ToolContext) -> Dict[str, Any]:
    """
    The Swarm Engine.
    Selects the scraper based on env config and executes in parallel.
    """
    urls = tool_context.state.get('candidate_urls', [])
    
    if not urls:
        return {"status": "error", "message": "No URLs to process."}
    
    # Determine Scraper Mode
    scraper_type = os.environ.get("SCRAPER_TYPE", "BS4").upper()
    scrape_func = _serper_scrape_url if scraper_type == "SERPER" else _bs4_scrape_url
    
    print(f"🚀 [Swarm] Extracting {len(urls)} pages using {scraper_type} Scraper...")
    
    async with aiohttp.ClientSession() as session:
        # Dynamic dispatch to the chosen scraping function
        tasks = [scrape_func(session, url) for url in urls]
        results = await asyncio.gather(*tasks)
    
    # Filter valid results
    valid_results = [r for r in results if r.get('content') and len(r['content']) > 100]
    
    # Save to state
    tool_context.state['raw_research_data'] = valid_results
    
    return {
        "status": "success", 
        "mode": scraper_type,
        "processed": len(valid_results),
        "message": f"Extraction complete using {scraper_type}. {len(valid_results)} pages processed."
    }

def get_research_context(tool_context: ToolContext) -> Dict:
    """Retrieves data for the synthesizer."""
    return {
        "schema": tool_context.state.get('research_schema'),
        "data_preview": [d['content'][:500] + "..." for d in tool_context.state.get('raw_research_data', [])],
        "full_data": tool_context.state.get('raw_research_data', [])
    }