"""Fact-check tool for verifying claims using multiple fact-checking sources."""

from typing import List, Optional
from langchain_core.tools import tool

from research_agent.utils.models import SearchResult, SourceCredibility
from research_agent.utils.logger import get_logger
from research_agent.strategies.factory import create_search_strategy
from research_agent.utils.config import get_config


logger = get_logger(__name__)


# Known fact-checking domains with high credibility
FACT_CHECK_DOMAINS = [
    "snopes.com",
    "factcheck.org",
    "politifact.com",
    "reuters.com/fact-check",
    "apnews.com/ap-fact-check",
    "fullfact.org",
    "factcheck.afp.com",
    "leadstories.com",
    "truthorfiction.com",
    "checkyourfact.com"
]


@tool
async def fact_check_search(
    claim: str,
    max_results: int = 10
) -> List[SearchResult]:
    """
    Search fact-checking websites for verification of a specific claim.
    
    This tool specifically searches authoritative fact-checking sources like
    Snopes, PolitiFact, FactCheck.org, Reuters Fact Check, and AP Fact Check
    to find existing fact-checks related to the claim.
    
    Args:
        claim: The claim or statement to fact-check (be specific and concise)
        max_results: Maximum number of fact-check results to return (default 10)
        
    Returns:
        List of SearchResult objects from fact-checking sources with high credibility.
        Each result includes the fact-check article content and metadata.
        
    Examples:
        >>> results = await fact_check_search("vaccines cause autism")
        >>> results = await fact_check_search("climate change is a hoax")
        >>> results = await fact_check_search("election fraud in 2020")
    
    Note:
        This tool focuses on established fact-checking organizations.
        For broader research, use web_search tool.
    """
    logger.info(
        f"Starting fact-check search",
        extra={"context": {
            "claim": claim,
            "max_results": max_results
        }}
    )
    
    try:
        # Get configuration
        config = get_config()
        
        # Limit max_results to configured maximum
        max_results = min(max_results, config.max_search_results)
        
        # Get search strategy
        strategy = create_search_strategy()
        
        # Enhance query with fact-check keywords
        fact_check_query = f"{claim} fact check verification"
        
        logger.info(
            f"Executing fact-check search",
            extra={"context": {
                "claim": claim,
                "query": fact_check_query
            }}
        )
        
        # Search with fact-checking domain filter
        results = await strategy.search(
            query=fact_check_query,
            include_domains=FACT_CHECK_DOMAINS,
            max_results=max_results
        )
        
        # Mark all results as high credibility fact-check sources
        for result in results:
            result.credibility = SourceCredibility.HIGH
        
        logger.info(
            f"Fact-check search completed",
            extra={"context": {
                "claim": claim,
                "results_count": len(results)
            }}
        )
        
        if not results:
            logger.warning(
                f"No fact-check results found",
                extra={"context": {"claim": claim}}
            )
            # Try a broader search without domain restriction
            logger.info("Attempting broader fact-check search")
            results = await strategy.search(
                query=fact_check_query,
                max_results=max_results
            )
            
            # Filter results to only include fact-check domains
            results = [
                r for r in results
                if any(domain in r.url.lower() for domain in FACT_CHECK_DOMAINS)
            ]
            
            for result in results:
                result.credibility = SourceCredibility.HIGH
        
        logger.info(
            f"Fact-check search completed successfully",
            extra={"context": {
                "claim": claim,
                "final_results": len(results)
            }}
        )
        
        return results
        
    except Exception as e:
        logger.error(
            f"Fact-check search failed for claim '{claim}': {str(e)}",
            exc_info=True,
            extra={"context": {
                "claim": claim,
                "error": str(e)
            }}
        )
        return []
