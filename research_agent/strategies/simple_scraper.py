"""Simple web scraper as a last-resort fallback for content retrieval."""

import httpx
from typing import List
from bs4 import BeautifulSoup

from research_agent.utils.models import SearchResult
from research_agent.utils.logger import get_logger
from research_agent.utils.content_processor import clean_title, generate_favicon_url


logger = get_logger(__name__)


async def simple_scrape_urls(urls: List[str], timeout: float = 10.0) -> List[SearchResult]:
    """
    Simple scraper as a fallback for content retrieval.
    
    Uses httpx + BeautifulSoup to extract basic content from URLs.
    This is a last-resort fallback when other strategies fail.
    
    Args:
        urls: List of URLs to scrape
        timeout: Request timeout in seconds
        
    Returns:
        List of SearchResult objects with extracted content
    """
    if not urls:
        return []
    
    logger.info(
        f"Simple scraper: attempting to retrieve {len(urls)} URLs",
        extra={"context": {"url_count": len(urls)}}
    )
    
    results = []
    
    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=True,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
    ) as client:
        for url in urls:
            try:
                response = await client.get(url)
                response.raise_for_status()
                
                # Parse HTML
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # Remove script and style elements
                for script in soup(["script", "style", "nav", "footer", "header"]):
                    script.decompose()
                
                # Extract title
                title = ""
                if soup.title:
                    title = soup.title.string
                elif soup.find("h1"):
                    title = soup.find("h1").get_text()
                
                # Extract main content
                content = ""
                
                # Try to find main content area
                main_content = (
                    soup.find("main") or
                    soup.find("article") or
                    soup.find("div", class_=lambda x: x and ("content" in x.lower() or "article" in x.lower())) or
                    soup.find("body")
                )
                
                if main_content:
                    # Get text and clean it
                    content = main_content.get_text(separator="\n", strip=True)
                    # Remove excessive whitespace
                    content = "\n".join(line.strip() for line in content.split("\n") if line.strip())
                
                # Skip if no meaningful content
                if not content or len(content) < 100:
                    logger.debug(
                        f"Skipping URL with insufficient content: {url}",
                        extra={"context": {"url": url, "content_length": len(content)}}
                    )
                    continue
                
                # Limit content
                content = content[:3000]
                
                result = SearchResult(
                    title=clean_title(title) if title else _extract_title_from_url(url),
                    url=url,
                    content=content,
                    favicon=generate_favicon_url(url)
                )
                results.append(result)
                
                logger.debug(
                    f"Successfully scraped: {url}",
                    extra={"context": {"url": url, "content_length": len(content)}}
                )
                
            except httpx.HTTPStatusError as e:
                logger.warning(
                    f"HTTP error scraping {url}: {e.response.status_code}",
                    extra={"context": {"url": url, "status_code": e.response.status_code}}
                )
            except Exception as e:
                logger.warning(
                    f"Failed to scrape {url}: {str(e)}",
                    extra={"context": {"url": url, "error": str(e)}}
                )
    
    logger.info(
        f"Simple scraper completed: {len(results)}/{len(urls)} successful",
        extra={"context": {
            "requested": len(urls),
            "successful": len(results)
        }}
    )
    
    return results


def _extract_title_from_url(url: str) -> str:
    """Extract a title from a URL."""
    try:
        from urllib.parse import urlparse
        parsed = urlparse(url)
        if parsed.path and parsed.path != '/':
            title = parsed.path.strip('/').replace('-', ' ').replace('_', ' ')
            return title.title()
        else:
            return parsed.netloc
    except Exception:
        return url
