"""Tool for analyzing source credibility and categorizing evidence."""

from typing import List
from langchain_core.tools import tool
from urllib.parse import urlparse

from research_agent.utils.models import SearchResult, SourceCredibility, EvidenceType
from research_agent.utils.logger import get_logger


logger = get_logger(__name__)


# Domain credibility mappings
HIGH_CREDIBILITY_DOMAINS = {
    # Academic and research
    "arxiv.org", "scholar.google.com", "pubmed.ncbi.nlm.nih.gov", "nature.com",
    "science.org", "sciencedirect.com", "springer.com", "wiley.com", "ieee.org",
    # Government and official
    "gov", "edu", "who.int", "cdc.gov", "nih.gov", "nasa.gov", "europa.eu",
    # Fact-checking
    "snopes.com", "factcheck.org", "politifact.com", "reuters.com", "apnews.com",
    "fullfact.org", "factcheck.afp.com",
    # Established news (with editorial standards)
    "bbc.com", "bbc.co.uk", "reuters.com", "apnews.com", "npr.org",
    "pbs.org", "theguardian.com", "nytimes.com", "wsj.com", "ft.com"
}

MEDIUM_CREDIBILITY_DOMAINS = {
    # General news
    "cnn.com", "foxnews.com", "nbcnews.com", "cbsnews.com", "abcnews.go.com",
    "usatoday.com", "washingtonpost.com", "latimes.com", "chicagotribune.com",
    # Tech news
    "techcrunch.com", "theverge.com", "wired.com", "arstechnica.com",
    # Business
    "bloomberg.com", "forbes.com", "businessinsider.com", "cnbc.com"
}

LOW_CREDIBILITY_INDICATORS = [
    "blog", "wordpress", "medium.com", "substack.com", "twitter.com",
    "facebook.com", "reddit.com", "quora.com", "youtube.com"
]


def assess_source_credibility(url: str) -> SourceCredibility:
    """
    Assess the credibility of a source based on its URL.
    
    Args:
        url: The URL to assess
        
    Returns:
        SourceCredibility level (HIGH, MEDIUM, LOW, or UNKNOWN)
    """
    try:
        parsed = urlparse(url.lower())
        domain = parsed.netloc.replace("www.", "")
        
        # Check for high credibility
        if any(hc_domain in domain for hc_domain in HIGH_CREDIBILITY_DOMAINS):
            return SourceCredibility.HIGH
        
        # Check for .gov or .edu TLDs
        if domain.endswith(".gov") or domain.endswith(".edu"):
            return SourceCredibility.HIGH
        
        # Check for medium credibility
        if any(mc_domain in domain for mc_domain in MEDIUM_CREDIBILITY_DOMAINS):
            return SourceCredibility.MEDIUM
        
        # Check for low credibility indicators
        if any(lc_indicator in domain or lc_indicator in url.lower() 
               for lc_indicator in LOW_CREDIBILITY_INDICATORS):
            return SourceCredibility.LOW
        
        return SourceCredibility.UNKNOWN
        
    except Exception as e:
        logger.warning(f"Failed to assess credibility for {url}: {e}")
        return SourceCredibility.UNKNOWN


@tool
async def analyze_source_credibility(
    sources: List[SearchResult]
) -> List[SearchResult]:
    """
    Analyze and assign credibility levels to a list of search results.
    
    This tool evaluates sources based on domain reputation, type of publication,
    and editorial standards. It assigns credibility levels (HIGH, MEDIUM, LOW, UNKNOWN)
    to help assess the reliability of information.
    
    Args:
        sources: List of SearchResult objects to analyze
        
    Returns:
        The same list of SearchResult objects with credibility field populated
        
    Credibility Levels:
        - HIGH: Academic journals, government sites, established fact-checkers
        - MEDIUM: Mainstream news outlets with editorial standards
        - LOW: Social media, personal blogs, unverified sources
        - UNKNOWN: Unable to determine credibility
        
    Examples:
        >>> results = await web_search("climate change")
        >>> analyzed = await analyze_source_credibility(results)
        >>> high_cred = [r for r in analyzed if r.credibility == "high"]
    """
    logger.info(
        f"Analyzing credibility for {len(sources)} sources",
        extra={"context": {"source_count": len(sources)}}
    )
    
    try:
        for source in sources:
            if source.credibility is None:
                source.credibility = assess_source_credibility(source.url)
        
        # Log credibility distribution
        credibility_counts = {}
        for source in sources:
            cred = source.credibility.value if source.credibility else "unknown"
            credibility_counts[cred] = credibility_counts.get(cred, 0) + 1
        
        logger.info(
            f"Credibility analysis completed",
            extra={"context": {
                "source_count": len(sources),
                "credibility_distribution": credibility_counts
            }}
        )
        
        return sources
        
    except Exception as e:
        logger.error(
            f"Credibility analysis failed: {str(e)}",
            exc_info=True,
            extra={"context": {"error": str(e)}}
        )
        return sources
