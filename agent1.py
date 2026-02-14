import os
import platform  # <--- THIS IS THE MISSING LINE
import ctypes
from importlib.util import find_spec

# Fix PyTorch 2.9+ DLL loading issue on Windows
if platform.system() == "Windows":
    try:
        if (spec := find_spec("torch")) and spec.origin:
            lib_path = os.path.join(os.path.dirname(spec.origin), "lib", "c10.dll")
            if os.path.exists(lib_path):
                ctypes.CDLL(os.path.normpath(lib_path))
    except Exception:
        pass
import asyncio
import random
import numpy as np
from playwright.async_api import async_playwright
from sentence_transformers import SentenceTransformer
import hdbscan

# --- PART 1: THE SCRAPER ---
async def scrape_twitter_agent(tweet_url):
    async with async_playwright() as p:
        # Launching with a real user-agent to avoid detection
        browser = await p.chromium.launch(headless=False) 
        page = await browser.new_page(user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) ...")
        
        await page.goto(tweet_url)
        await page.wait_for_selector('article[data-testid="tweet"]')

        scraped_comments = []

        # Scroll logic to capture deep replies and sub-replies
        for _ in range(8): 
            # Capture all tweet containers (X uses cellInnerDiv for feed items)
            containers = await page.query_selector_all('div[data-testid="cellInnerDiv"]')
            
            for container in containers:
                try:
                    text_el = await container.query_selector('div[data-testid="tweetText"]')
                    like_el = await container.query_selector('div[data-testid="like"]')
                    
                    if text_el:
                        text = await text_el.inner_text()
                        # Extract likes from aria-label (e.g. "42 likes")
                        label = await like_el.get_attribute("aria-label") if like_el else "0"
                        likes = int(''.join(filter(str.isdigit, label))) if any(c.isdigit() for c in label) else 0
                        
                        # Avoid duplicates
                        if text not in [c['text'] for c in scraped_comments]:
                            scraped_comments.append({"text": text, "likes": likes})
                except:
                    continue
            
            await page.mouse.wheel(0, 1200)
            await asyncio.sleep(random.uniform(2, 4))

        await browser.close()
        return scraped_comments

# --- PART 2: THE AUTO-CLUSTERER ---
def run_blind_clustering(data):
    texts = [item['text'] for item in data]
    
    # 1. Convert text to "Semantic Vectors" (understanding meaning)
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(texts)
    
    # 2. HDBSCAN finds clusters automatically based on density
    # min_cluster_size=3 means it needs 3 similar comments to call it a 'narrative'
    clusterer = hdbscan.HDBSCAN(min_cluster_size=3, gen_min_span_tree=True)
    cluster_labels = clusterer.fit_predict(embeddings)
    
    # 3. Organise the results
    results = {}
    for i, label in enumerate(cluster_labels):
        if label not in results:
            results[label] = {"comments": [], "total_likes": 0}
        
        results[label]["comments"].append(data[i]["text"])
        results[label]["total_likes"] += data[i]["likes"]
        
    return results

# --- EXECUTION ---
async def main():
    target_url = "https://x.com/username/status/123456789" # Replace with real URL
    print("Step 1: Scraping Data...")
    raw_data = await scrape_twitter_agent(target_url)
    
    print(f"Step 2: Analyzing {len(raw_data)} comments...")
    clusters = run_blind_clustering(raw_data)
    
    print("\n--- AUTO-GENERATED NARRATIVE REPORT ---")
    for cluster_id, content in clusters.items():
        tag = "OUTLIERS/NOISE" if cluster_id == -1 else f"NARRATIVE {cluster_id}"
        print(f"\n[{tag}] - Based on {len(content['comments'])} replies")
        print(f"Engagement Score (Total Likes): {content['total_likes']}")
        print(f"Sample Comment: {content['comments'][0][:100]}...")

if __name__ == "__main__":
    asyncio.run(main())