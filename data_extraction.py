# python
import os
import re
import io
import sqlite3
import logging
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin

from config import config

# 可选依赖
try:
    import requests
except ImportError:
    requests = None

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    from docx import Document
except ImportError:
    Document = None

try:
    import openpyxl
except ImportError:
    openpyxl = None

try:
    from crawlers.cwc_crawler import FinancialRegulationCrawler
except Exception:
    FinancialRegulationCrawler = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EnhancedDataExtractor:
    """
    改进点：
    1. 抓取文章详情页 HTML 主体文本
    2. 自动发现附件（pdf/docx/xlsx），下载并抽取正文
    3. 主体与附件分别入库（同一标题，可多条记录，对应不同 file_format）
    4. 对每段正文调用结构化抽取（条款/金额）
    """

    def __init__(self, db_path: str = None):
        self.db_path = db_path or config.DB_PATH
        self.init_database()

    def init_database(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute('''
            CREATE TABLE IF NOT EXISTS financial_documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                year INTEGER,
                document_type TEXT,
                title TEXT,
                content TEXT,
                page_number INTEGER,
                file_path TEXT,
                file_format TEXT,
                category TEXT,
                created_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        cur.execute('''
            CREATE TABLE IF NOT EXISTS financial_structured_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                year INTEGER,
                data_type TEXT,
                category TEXT,
                item_name TEXT,
                amount REAL,
                unit TEXT,
                source_file TEXT,
                created_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        conn.commit()
        conn.close()

    def save_to_database(self, text_data: List[Dict], year: Optional[int], doc_type: str,
                         title: str, file_path: str, file_format: str, category: str) -> bool:
        """
        保存到数据库。已根据 file_path（文章 URL + 附件 URL）做去重：
        - 若该 file_path 已存在，则跳过插入，避免重复抓取产生重复记录。
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            for item in text_data:
                # 按 file_path 去重
                cur.execute("SELECT id FROM financial_documents WHERE file_path = ? LIMIT 1", (file_path,))
                if cur.fetchone() is not None:
                    logger.debug(f"跳过重复记录: {file_path}")
                    continue
                cur.execute('''
                    INSERT INTO financial_documents
                    (year, document_type, title, content, page_number, file_path, file_format, category)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (year, doc_type, title, item['text'], item.get('page_number', 1),
                      file_path, file_format, category))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            logger.error(f"保存到数据库失败: {e}")
            return False

    def get_document_count(self) -> int:
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM financial_documents")
            n = cur.fetchone()[0]
            conn.close()
            return n
        except Exception as e:
            logger.error(f"获取文档数量失败: {e}")
            return 0

    def _extract_year_from_text(self, text: str) -> Optional[int]:
        patterns = [r'(\d{4})[年/\-.]\d{1,2}[月/\-.]\d{1,2}', r'(20\d{2})', r'(\d{4})年']
        for p in patterns:
            m = re.search(p, text or "")
            if m:
                try:
                    return int(m.group(1))
                except Exception:
                    pass
        return None

    def extract_regulation_data(self, content: str, file_path: str):
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            year = self._extract_year_from_text(content)

            policy_patterns = [
                (r'第[一二三四五六七八九十]+条[：:]\s*([^。；;\n]+)', 'policy_clause'),
                (r'第\d+条[：:]\s*([^。；;\n]+)', 'policy_clause'),
                (r'[一二三四五六七八九十]、\s*([^。；;\n]+)', 'policy_item'),
                (r'\d+、\s*([^。；;\n]+)', 'policy_item'),
            ]
            for pattern, dtype in policy_patterns:
                for m in re.finditer(pattern, content or ""):
                    clause = m.group(1).strip()
                    if len(clause) > 5:
                        cur.execute('''
                            INSERT INTO financial_structured_data
                            (year, data_type, category, item_name, amount, unit, source_file)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                        ''', (year, 'regulation', dtype, clause, 0, '条款', file_path))

            amount_patterns = [
                (r'不得超过\s*(\d+(?:\.\d+)?)\s*元', 'amount_limit'),
                (r'标准为\s*(\d+(?:\.\d+)?)\s*元', 'amount_standard'),
                (r'限额\s*(\d+(?:\.\d+)?)\s*元', 'amount_limit'),
                (r'不超过\s*(\d+(?:\.\d+)?)\s*元', 'amount_limit'),
            ]
            for pattern, dtype in amount_patterns:
                for m in re.finditer(pattern, content or ""):
                    amount = float(m.group(1))
                    ctx = content[max(0, m.start() - 50): m.end() + 50]
                    cur.execute('''
                        INSERT INTO financial_structured_data
                        (year, data_type, category, item_name, amount, unit, source_file)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    ''', (year, 'regulation', dtype, f"金额标准: {ctx}", amount, '元', file_path))

            conn.commit()
            conn.close()
        except Exception as e:
            logger.warning(f"结构化抽取失败: {e}")

    # ------------------ 抓取正文 & 附件 ------------------

    def _http_get(self, url: str, timeout: int = 20) -> Optional[bytes]:
        if not requests:
            logger.warning("requests 未安装，无法下载网页/附件")
            return None
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            return r.content
        except Exception as e:
            logger.debug(f"下载失败 {url}: {e}")
            return None

    def _parse_html_and_find_attachments(self, page_url: str) -> Tuple[str, List[Tuple[str, str]]]:
        """
        返回: (clean_text, attachments)
        attachments: List[(attachment_url, ext)]
        """
        html_bytes = self._http_get(page_url)
        if not html_bytes or not BeautifulSoup:
            return "", []
        soup = BeautifulSoup(html_bytes, "html.parser")

        # 取主体区域
        candidates = []
        for sel in ['.content', '#content', '.article', '#article', '.detail', '#detail', '.news', '#news', 'article']:
            node = soup.select_one(sel)
            if node and len((node.get_text() or "").strip()) > 50:
                candidates.append(node)
        node = max(candidates, key=lambda n: len(n.get_text()), default=soup.body or soup)

        text = re.sub(r'[ \t\u3000]+', ' ', (node.get_text("\n") or "")).strip()

        # 附件链接
        exts = ('.pdf', '.doc', '.docx', '.xls', '.xlsx')
        attachments = []
        for a in soup.find_all('a', href=True):
            href = a['href'].strip()
            if any(href.lower().endswith(ext) for ext in exts):
                full = urljoin(page_url, href)
                ext = os.path.splitext(full)[1].lower().lstrip('.')
                attachments.append((full, ext))
        # 去重
        seen = set()
        uniq = []
        for url, ext in attachments:
            if url not in seen:
                uniq.append((url, ext))
                seen.add(url)
        return text, uniq

    def _extract_pdf_text(self, url: str) -> str:
        if not pdfplumber:
            logger.debug("pdfplumber 未安装，跳过 PDF 抽取")
            return ""
        data = self._http_get(url)
        if not data:
            return ""
        try:
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                pages = []
                for p in pdf.pages:
                    pages.append((p.extract_text() or "").strip())
                return "\n".join(pages)
        except Exception as e:
            logger.debug(f"PDF 解析失败 {url}: {e}")
            return ""

    def _extract_docx_text(self, url: str) -> str:
        if not Document:
            logger.debug("python-docx 未安装，跳过 DOCX 抽取")
            return ""
        data = self._http_get(url)
        if not data:
            return ""
        try:
            doc = Document(io.BytesIO(data))
            return "\n".join([p.text.strip() for p in doc.paragraphs if p.text.strip()])
        except Exception as e:
            logger.debug(f"DOCX 解析失败 {url}: {e}")
            return ""

    def _extract_xlsx_text(self, url: str) -> str:
        if not openpyxl:
            logger.debug("openpyxl 未安装，跳过 XLSX 抽取")
            return ""
        data = self._http_get(url)
        if not data:
            return ""
        try:
            wb = openpyxl.load_workbook(io.BytesIO(data), data_only=True)
            lines = []
            for ws in wb.worksheets:
                for row in ws.iter_rows(values_only=True):
                    vals = [str(v).strip() for v in row if v is not None]
                    if vals:
                        lines.append("  ".join(vals))
            return "\n".join(lines)
        except Exception as e:
            logger.debug(f"XLSX 解析失败 {url}: {e}")
            return ""

    # ------------------ 主流程：抓取 + 入库 ------------------

    def process_cwc_financial_regulations(self, base_url: str = None):
        if FinancialRegulationCrawler is None:
            logger.error("爬虫模块不可用")
            return

        crawler = FinancialRegulationCrawler(base_url=base_url or config.CRAWLER_BASE_URL,
                                             max_pages=config.CRAWLER_MAX_PAGES)
        total, ok = 0, 0
        for item in crawler.crawl():
            total += 1
            title = item.get("title", "").strip()
            source_url = item.get("source_url", "").strip()
            raw_text = re.sub(r'[ \t\u3000]+', ' ', item.get("content_text", "")).strip()
            pub_date = item.get("pub_date", "") or ""

            # 年份尽可能从日期/标题/正文提取
            year = (self._extract_year_from_text(pub_date) or
                    self._extract_year_from_text(title) or
                    self._extract_year_from_text(raw_text))

            doc_type = "规章制度"
            category = "regulations"

            # 解析详情页主体 + 附件
            page_text, attachments = self._parse_html_and_find_attachments(source_url)
            main_text = page_text if len(page_text) > len(raw_text) else raw_text

            saved_any = False

            # 1) 入库：HTML 主体
            if main_text and len(main_text) > 30:
                if self.save_to_database(
                    [{"page_number": 1, "text": main_text}],
                    year, doc_type, title, source_url, "html", category
                ):
                    saved_any = True
                    self.extract_regulation_data(main_text, source_url)

            # 2) 入库：附件正文
            for att_url, ext in attachments:
                ext = ext.lower()
                content = ""
                if ext == "pdf":
                    content = self._extract_pdf_text(att_url)
                elif ext in ("doc", "docx"):
                    content = self._extract_docx_text(att_url)
                elif ext in ("xls", "xlsx"):
                    content = self._extract_xlsx_text(att_url)

                if content and len(content.strip()) > 30:
                    att_title = f"{title} - 附件"
                    if self.save_to_database(
                        [{"page_number": 1, "text": content.strip()}],
                        year, doc_type, att_title, att_url, ext, category
                    ):
                        saved_any = True
                        self.extract_regulation_data(content, att_url)

            if saved_any:
                ok += 1

        logger.info(f"抓取完成，共处理 {total} 篇，成功入库 {ok} 篇。")
