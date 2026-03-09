import os
from bs4 import BeautifulSoup
from typing import Tuple, List

from ..utils import get_relevant_images, extract_title


class Crawl4AIScraper:

    def __init__(self, link, session=None):
        self.link = link
        self.session = session
    
    def _is_pdf_link(self) -> bool:
        """
        Detect if the target link is a PDF (including common arXiv PDF patterns).
        """
        low = (self.link or "").lower()
        return low.endswith(".pdf") or "arxiv.org/pdf" in low or "/pdf/" in low

    async def _fetch_markdown_api(self) -> str:
        """
        Use the AsyncWebCrawler API backend to fetch page content as markdown.
        """
        try:
            from crawl4ai import AsyncWebCrawler, BrowserConfig
        except Exception as e:
            raise ImportError("crawl4ai is not installed. Please install with `pip install crawl4ai`.") from e

        async with AsyncWebCrawler(config=BrowserConfig(headless=True)) as client:
            result = await client.arun(url=self.link)
            markdown = getattr(result, "markdown", "") or ""
            return markdown.strip()

    async def _authenticate_with_retry(self, client, email: str, retries: int = 3, backoff: float = 1.0):
        """
        Authenticate to Crawl4ai Docker backend with basic retry.
        """
        for attempt in range(retries):
            try:
                await client.authenticate(email)
                return
            except Exception:
                if attempt == retries - 1:
                    raise
                import asyncio
                await asyncio.sleep(backoff * (2 ** attempt))

    async def _fetch_markdown_docker(self) -> str:
        """
        Use the Crawl4ai Docker backend to fetch page content as markdown.
        """
        try:
            from crawl4ai.docker_client import Crawl4aiDockerClient
        except Exception as e:
            raise ImportError("crawl4ai is not installed. Please install with `pip install crawl4ai`.") from e

        async with Crawl4aiDockerClient(
            base_url="http://localhost:11235",
            verbose=False,
        ) as client:
            # comment out if JWT is disabled in your Docker server config.yml
            await self._authenticate_with_retry(client, "me@example.com")
            result = await client.crawl(urls=[self.link])
            markdown = getattr(result, "markdown", "") or ""
            return markdown.strip()

    async def scrape_async(self) -> Tuple[str, List[dict], str]:
        """
        Asynchronously scrape the page using crawl4ai to get markdown content,
        then use BeautifulSoup to extract title and images.
        """
        if self._is_pdf_link():
            # Use the same MarkdownConverter approach used in eval_citations.py
            try:
                from baselines.deep_research_hf.scripts import MarkdownConverter
                md_converter = MarkdownConverter()
                output = md_converter.convert_url(self.link)
                content = (getattr(output, "text_content", None) or "").strip()
            except Exception:
                content = ""
        else:
            backend = os.getenv("CRAWL4AI_BACKEND", "api").lower()
            if backend not in ("api", "docker"):
                backend = "api"

            if backend == "docker":
                content = await self._fetch_markdown_docker()
            else:
                content = await self._fetch_markdown_api()

        # Fallback: if crawl4ai yields empty content, return empty tuple
        if not content:
            return "", [], ""

        # Use session to fetch HTML for image/title extraction
        title = ""
        image_urls: List[dict] = []
        try:
            response = self.session.get(self.link, timeout=60)
            soup = BeautifulSoup(response.content, "lxml", from_encoding=response.encoding)
            image_urls = get_relevant_images(soup, self.link)
            title = extract_title(soup)
        except Exception:
            # Non-fatal: keep markdown content, leave images/title minimal
            image_urls = []
            title = ""

        return content, image_urls, title


