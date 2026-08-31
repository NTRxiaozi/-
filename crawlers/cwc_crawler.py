# crawlers/cwc_crawler.py
# python
import re
import time
import random
from typing import Dict, Generator, List, Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup


class FinancialRegulationCrawler:
    """
    定向爬取 https://cwc.tit.edu.cn/ 站点中的“财务制度/规章制度”栏目及文章。
    - 自动发现栏目入口
    - 遍历分页
    - 抽取  标题/发布时间/正文文本/原始HTML/来源链接
    """
    def __init__(self, base_url: str = "https://cwc.tit.edu.cn/", max_pages: int = 80, delay_range=(0.4, 1.1)):
        self.base_url = base_url.rstrip("/") + "/"
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/120.0.0.0 Safari/537.36"
        })
        self.max_pages = max_pages
        self.delay_range = delay_range
        self._visited_pages = set()
        self._visited_articles = set()

    def _sleep(self):
        time.sleep(random.uniform(*self.delay_range))

    def _get(self, url: str) -> Optional[requests.Response]:
        try:
            resp = self.session.get(url, timeout=15)
            resp.encoding = resp.apparent_encoding or "utf-8"
            ctype = resp.headers.get("Content-Type", "")
            if resp.status_code == 200 and ("text/html" in ctype or "charset=" in ctype):
                return resp
            return None
        except Exception:
            return None

    def discover_regulation_sections(self) -> List[str]:
        """
        从首页发现“财务制度/规章制度/制度/预算/决算/财务公开/财政/办法/规定”等栏目链接。
        """
        resp = self._get(self.base_url)
        if not resp:
            return []
        soup = BeautifulSoup(resp.text, "html.parser")

        # 扩充关键词：覆盖制度类 + 预算决算/财务公开类栏目
        keywords = (
            "财务制度", "规章制度", "管理制度", "制度", "规定", "办法",
            "财务公开", "预算公开", "决算公开", "预算", "决算",
            "财务报告", "财政", "年报", "年度"
        )
        # 不把这些后缀的链接当作"栏目"
        discard_suffixes = (".pdf", ".doc", ".docx", ".xls", ".xlsx", ".rar", ".zip")

        def _is_candidate(url: str, text: str) -> bool:
            if not url or not text:
                return False
            low = url.lower()
            if any(low.endswith(s) for s in discard_suffixes):
                return False
            if not any(k in text for k in keywords):
                return False
            return True

        cand_urls = set()
        for a in soup.find_all("a", href=True):
            txt = (a.get_text(strip=True) or "").replace("\xa0", "")
            href = a["href"].strip()
            if _is_candidate(urljoin(self.base_url, href), txt):
                cand_urls.add(urljoin(self.base_url, href))

        # 站群常见列表页里还会嵌套栏目导航，再二跳发现
        more = set()
        for u in list(cand_urls)[:10]:
            r = self._get(u)
            if not r:
                continue
            s2 = BeautifulSoup(r.text, "html.parser")
            for a in s2.find_all("a", href=True):
                txt = (a.get_text(strip=True) or "").replace("\xa0", "")
                href = a["href"].strip()
                full = urljoin(u, href)
                if _is_candidate(full, txt):
                    more.add(full)
        cand_urls |= more

        return list(cand_urls)

    def _find_next_page(self, soup: BeautifulSoup, current_url: str) -> Optional[str]:
        for a in soup.find_all("a", href=True):
            text = (a.get_text(strip=True) or "").replace("\xa0", "")
            if text in ("下一页", "下页", ">", "»", ">>", "下一页»", "尾页"):
                return urljoin(current_url, a["href"])
        return None

    def _extract_article_links(self, soup: BeautifulSoup, list_url: str) -> List[str]:
        links = set()
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if not href or href.startswith("#") or href.lower().startswith("javascript"):
                continue
            # 常见文章详情特征
            if re.search(r"/info/|\.htm", href, flags=re.I):
                if len((a.get_text(strip=True) or "")) >= 4:
                    links.add(urljoin(list_url, href))
        return list(links)

    def _extract_title(self, soup: BeautifulSoup) -> Optional[str]:
        for selector in ["h1", ".title", ".bt", ".article-title", ".detail_title", ".detail-tit"]:
            node = soup.select_one(selector)
            if node:
                t = node.get_text(strip=True)
                if t:
                    return t
        return soup.title.get_text(strip=True) if soup.title and soup.title.string else None

    def _extract_pub_date(self, soup: BeautifulSoup, html_text: str) -> Optional[str]:
        candidates = []
        for selector in [".time", ".pubtime", ".publish-time", ".info", ".meta", ".date", ".tit-xinxi"]:
            node = soup.select_one(selector)
            if node:
                candidates.append(node.get_text(" ", strip=True))
        blob = " ".join(candidates + [html_text])
        m = re.search(r"(\d{4}[年/\-.]\d{1,2}[月/\-.]\d{1,2})", blob)
        return m.group(1) if m else None

    def _extract_content(self, soup: BeautifulSoup) -> Dict[str, str]:
        candidates = [
            "#vsb_content", ".vsb_content", ".v_news_content", "#content", ".content",
            ".article", ".article-content", ".detail_con", ".newscontent", ".news_content", "#text"
        ]
        for sel in candidates:
            node = soup.select_one(sel)
            if node:
                text = node.get_text("\n", strip=True)
                html = str(node)
                if text and len(text) > 20:
                    return {"text": text, "html": html}
        body = soup.body.get_text("\n", strip=True) if soup.body else soup.get_text("\n", strip=True)
        return {"text": body, "html": soup.prettify()}

    def _fetch_article(self, url: str) -> Optional[Dict]:
        if url in self._visited_articles:
            return None
        self._visited_articles.add(url)

        resp = self._get(url)
        if not resp:
            return None
        soup = BeautifulSoup(resp.text, "html.parser")

        title = self._extract_title(soup) or "未命名"
        content = self._extract_content(soup)
        pub_date = self._extract_pub_date(soup, resp.text)

        return {
            "title": title,
            "pub_date": pub_date,
            "content_text": content["text"],
            "content_html": content["html"],
            "source_url": url
        }

    def crawl(self) -> Generator[Dict, None, None]:
        section_urls = self.discover_regulation_sections()
        for section_url in section_urls:
            page_url = section_url
            pages = 0
            while page_url and pages < self.max_pages:
                if page_url in self._visited_pages:
                    break
                self._visited_pages.add(page_url)

                resp = self._get(page_url)
                if not resp:
                    break
                soup = BeautifulSoup(resp.text, "html.parser")

                for a_url in self._extract_article_links(soup, page_url):
                    art = self._fetch_article(a_url)
                    if art:
                        yield art
                        self._sleep()

                page_url = self._find_next_page(soup, page_url)
                pages += 1
                self._sleep()
