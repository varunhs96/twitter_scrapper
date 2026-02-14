import asyncio
import random # <--- ADD THIS
import re
import nest_asyncio
from playwright.async_api import async_playwright
from playwright_stealth import Stealth

# Inside your async function:

from sentence_transformers import SentenceTransformer
import hdbscan

nest_asyncio.apply()

async def scrape_twitter_with_replies(tweet_url):
    tweet_id = re.search(r'status/(\d+)', tweet_url).group(1)
    search_url = f"https://x.com/search?q=conversation_id%3A{tweet_id}&f=live"

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True, args=["--no-sandbox"])
        context = await browser.new_context(user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/122.0.0.0 Safari/537.36")
        page = await context.new_page()
        
        stealth = Stealth()
        await stealth.apply_stealth_async(page)
        
        print(f"Searching for replies via: {search_url}")
        await page.goto(search_url, wait_until="domcontentloaded")
        await asyncio.sleep(5) # Wait for results

        scraped_comments = []
        for i in range(5):
            # Target elements containing tweet text
            elements = await page.query_selector_all('div[data-testid="tweetText"]')
            for el in elements:
                text = await el.inner_text()
                if text not in [c['text'] for c in scraped_comments]:
                    scraped_comments.append({"text": text})
            
            await page.mouse.wheel(0, 1500)
            print(f"Scroll {i+1}: Found {len(scraped_comments)} items...")
            await asyncio.sleep(random.uniform(3, 6)) # Now 'random' is defined!

        await browser.close()
        return scraped_comments

# --- Clustering remains the same ---
def run_blind_clustering(data):
    if not data or len(data) < 2:
        return {-1: {"comments": [d['text'] for d in data] if data else ["No data"], "total_likes": 0}}

    texts = [item['text'] for item in data]
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(texts)

    # Use a very small min_cluster_size to force results on small datasets
    clusterer = hdbscan.HDBSCAN(min_cluster_size=2, min_samples=1)
    cluster_labels = clusterer.fit_predict(embeddings)
    
    results = {}
    for i, label in enumerate(cluster_labels):
        if label not in results:
            results[label] = {"comments": [], "total_likes": 0}
        results[label]["comments"].append(data[i]["text"])
    return results

async def main():
    url = "https://x.com/OpenAI/status/2003190103729144224"
    replies = await scrape_twitter_with_replies(url)
    
    if replies:
        print(f"Clustering {len(replies)} replies...")
        clusters = run_blind_clustering(replies)
        for cid, content in clusters.items():
            print(f"\nCluster {cid}: {len(content['comments'])} items")
            print(f"Example: {content['comments'][0][:100]}")
    else:
        print("X blocked guest access to replies. Try a different URL or a logged-in session.")

await main()