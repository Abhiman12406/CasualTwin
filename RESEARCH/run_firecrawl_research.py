import os
import json
import time
from firecrawl import FirecrawlApp

# Load API Key from .env
api_key = None
if os.path.exists('.env'):
    with open('.env', 'r', encoding='utf-8') as f:
        for line in f:
            if line.startswith('FIRECRAWL_API_KEY='):
                api_key = line.strip().split('=', 1)[1]
                break

if not api_key:
    raise ValueError("FIRECRAWL_API_KEY not found in .env")

app = FirecrawlApp(api_key=api_key)

QUERIES = [
    {
        "angle": "Foundational Causal Digital Twins & CPS Security",
        "query": "Causal Digital Twins cyber physical systems anomaly detection root cause analysis arXiv"
    },
    {
        "angle": "AIOps & Microservices Causal RCA",
        "query": "causal root cause analysis microservices cloud distributed systems SCM"
    },
    {
        "angle": "Dynamic Causal Discovery for Heterogeneous Time Series",
        "query": "dynamic causal discovery time series event logs PCMCI Dynotears VAR-LiNGAM"
    },
    {
        "angle": "Correlation vs Intervention & Do-Calculus in Dynamic Systems",
        "query": "separating correlation from intervention causality Pearl do-calculus structural causal models"
    },
    {
        "angle": "Counterfactual Simulation & What-If Interventions",
        "query": "counterfactual what-if simulation failure mitigation intervention dynamic causal graph"
    },
    {
        "angle": "Minimal Prescriptive Intervention & Recourse",
        "query": "actionable recourse minimal intervention causal graph optimization failure prevention"
    },
    {
        "angle": "Commercial & Open Source Causal AI Platforms",
        "query": "causal AI platforms causaLens decisionOS geminos DoWhy Dynatrace causal"
    },
    {
        "angle": "Hybrid Continuous-Discrete Causal Frameworks",
        "query": "hybrid continuous discrete causal models Hawkes process time series event failure"
    }
]

os.makedirs("research_data", exist_ok=True)
all_results = []
scraped_articles = []

print(f"Starting Firecrawl Deep Research across {len(QUERIES)} angles...")

for i, q_item in enumerate(QUERIES, 1):
    angle = q_item["angle"]
    query = q_item["query"]
    print(f"\n[{i}/{len(QUERIES)}] Querying: '{query}' (Angle: {angle})")
    try:
        search_res = app.search(query, limit=5)
        web_results = getattr(search_res, 'web', []) or []
        items = []
        for res in web_results:
            item = {
                "url": getattr(res, 'url', None),
                "title": getattr(res, 'title', None),
                "description": getattr(res, 'description', None),
                "angle": angle,
                "query": query
            }
            items.append(item)
            all_results.append(item)
            print(f"   - Found: {item['title']} | {item['url']}")
        
        # Scrape top 2 unique URLs for this query if valid
        for res in items[:2]:
            url = res['url']
            if not url or any(s['url'] == url for s in scraped_articles):
                continue
            print(f"   -> Scraping detailed content from: {url}")
            try:
                scrape_res = app.scrape(url, formats=['markdown'], only_main_content=True, timeout=30000)
                md_content = getattr(scrape_res, 'markdown', '') or ''
                scraped_articles.append({
                    "url": url,
                    "title": res['title'],
                    "angle": angle,
                    "content_length": len(md_content),
                    "markdown": md_content[:15000] # store substantive chunk
                })
                print(f"      Scraped {len(md_content)} characters.")
            except Exception as se:
                print(f"      Scrape error for {url}: {se}")
            time.sleep(1) # courteous rate limit
    except Exception as e:
        print(f"Search error for '{query}': {e}")
    time.sleep(1)

# Save research data
with open("research_data/search_results.json", "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2)

with open("research_data/scraped_sources.json", "w", encoding="utf-8") as f:
    json.dump(scraped_articles, f, indent=2)

print(f"\nResearch collection completed!")
print(f"Total search results collected: {len(all_results)}")
print(f"Total deep scraped sources: {len(scraped_articles)}")
