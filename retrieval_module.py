import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 根据需要替换为私有部署地址
import time
import pickle
import sqlite3
import logging
from typing import List, Dict, Optional, Set, Tuple

import numpy as np

from config import config

# 这里按手册要求替换为你实际使用的向量化模型
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """
    简单的嵌入模型封装
    可根据手册替换为项目指定的中文金融/法律/通用向量模型。
    """

    def __init__(self, model_name: str = "BAAI/bge-m3"):
        # 如果没传则从 config 里取
        self.model_name = model_name
        logger.info(f"正在加载嵌入模型: {self.model_name} ")
        # 会优先从本地 cache 加载；如果是离线环境，需要提前把模型下好放到 huggingface 缓存目录
        self.model = SentenceTransformer(self.model_name)

    def encode(self, texts: List[str], **kwargs) -> np.ndarray:
        # 返回 float32 的 numpy 数组，方便后续相似度计算
        # 支持 batch_size、show_progress_bar 等参数
        kwargs.setdefault("convert_to_numpy", True)
        kwargs.setdefault("normalize_embeddings", True)
        return self.model.encode(texts, **kwargs)


class EnhancedRetrievalModule:
    """
    RAG 检索模块（替换原 TF-IDF 池袋模型）：

    1. 使用嵌入模型对文档生成向量，持久化至磁盘
    2. 查询时对问题编码并做向量相似度检索
    3. 保留结构化/规章条款合并逻辑
    4. 磁盘持久化 + 数据库修改检测
    """

    def __init__(
        self,
        db_path: str = None,
        model_dir: str = "models",
        update_interval: int = 300,
    ):
        self.db_path = db_path or getattr(config, "DB_PATH", "financial_data.db")
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)

        # 文本嵌入向量与元数据持久化路径
        self.embeddings_path = os.path.join(self.model_dir, "doc_embeddings.npy")
        self.meta_path = os.path.join(self.model_dir, "doc_meta.pkl")

        self.update_interval = update_interval
        self.last_model_update = 0
        self.last_db_mtime = None

        self.embedding_model: EmbeddingModel | None = None
        self.doc_embeddings: Optional[np.ndarray] = None
        self.documents: List[Dict] = []
        self.model_loaded = False

        self._init_or_load()

    # ---------- 初始化 / 加载 ----------
    def _init_or_load(self):
        # 初始化嵌入模型
        try:
            self.embedding_model = EmbeddingModel()
        except Exception as e:
            logger.error(f"初始化嵌入模型失败: {e}")
            self.embedding_model = None
            return

        if self._load_from_disk():
            logger.info("已从磁盘加载 RAG 文档向量模型")
            if self._db_modified():
                logger.info("数据库已变更，触发向量重建")
                self._rebuild_model()
        else:
            logger.info("磁盘模型缺失，首次构建文档向量")
            self._rebuild_model()

    def _db_modified(self) -> bool:
        if not os.path.exists(self.db_path):
            return False
        mtime = os.path.getmtime(self.db_path)
        changed = (self.last_db_mtime is None) or (mtime != self.last_db_mtime)
        self.last_db_mtime = mtime
        return changed

    def _load_from_disk(self) -> bool:
        try:
            if not (os.path.exists(self.embeddings_path) and os.path.exists(self.meta_path)):
                return False
            self.doc_embeddings = np.load(self.embeddings_path)
            with open(self.meta_path, "rb") as f:
                self.documents = pickle.load(f)
            self.model_loaded = True
            return True
        except Exception as e:
            logger.warning(f"磁盘加载 RAG 模型失败: {e}")
            return False

    def _persist_to_disk(self):
        try:
            if self.doc_embeddings is not None:
                np.save(self.embeddings_path, self.doc_embeddings)
            with open(self.meta_path, "wb") as f:
                pickle.dump(self.documents, f)
        except Exception as e:
            logger.warning(f"持久化 RAG 模型失败: {e}")

    # ---------- 构建模型（生成文档向量） ----------
    def _rebuild_model(self):
        docs = self._load_corpus()
        if not docs:
            logger.warning("无文档可构建 RAG 向量模型")
            return

        # 过滤掉异常长的文档（> 20000 字符），否则编码时会爆内存
        # 正常的制度文件一般 3000-10000 字；超长文档通常是整个决算/预算合并文档，信息密度低
        _MAX_DOC_LEN = 20000
        skipped = [d for d in docs if len(d["content"]) > _MAX_DOC_LEN]
        if skipped:
            logger.warning(
                f"跳过 {len(skipped)} 条超长文档（> {_MAX_DOC_LEN} 字）: "
                + ", ".join(d["title"][:40] for d in skipped[:3])
                + (" ..." if len(skipped) > 3 else "")
            )
            docs = [d for d in docs if len(d["content"]) <= _MAX_DOC_LEN]

        texts = [d["content"] for d in docs]
        try:
            # 用较小的 batch_size 防止爆内存
            embeddings = self.embedding_model.encode(
                texts, batch_size=8, show_progress_bar=True,
            )
        except Exception as e:
            logger.error(f"生成文档嵌入失败: {e}")
            return

        self.doc_embeddings = embeddings.astype(np.float32)
        self.documents = docs
        self.model_loaded = True
        self.last_model_update = time.time()
        self._persist_to_disk()
        logger.info(f"RAG 文档向量重建完成: {len(docs)} 条")

    def _should_refresh(self) -> bool:
        if (time.time() - self.last_model_update) < self.update_interval:
            return False
        return self._db_modified()

    # ---------- 载入语料 ----------
    def _load_corpus(self) -> List[Dict]:
        cols = self._get_table_columns("financial_documents")
        if not cols:
            return []
        content_col = self._pick(cols, ["content", "content_text"])
        title_col = self._pick(cols, ["title"])
        year_col = self._pick(cols, ["year", "pub_date"])
        file_path_col = self._pick(cols, ["file_path", "source_url"])
        file_format_col = self._pick(cols, ["file_format"])

        if not content_col:
            return []
        sql = f"""
        SELECT id,
               {content_col} AS content,
               {title_col or "'无标题'"} AS title,
               {year_col or "''"} AS year,
               {file_path_col or "''"} AS file_path,
               {file_format_col or "'未知'"} AS file_format
        FROM financial_documents
        WHERE {content_col} IS NOT NULL AND LENGTH({content_col}) > 20
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute(sql)
            rows = cur.fetchall()
            conn.close()
            result = []
            for rid, content, title, year, fp, ff in rows:
                ys = str(year).strip()
                if len(ys) >= 4 and ys[:4].isdigit():
                    yn = ys[:4]
                else:
                    yn = "未知"
                result.append(
                    {
                        "id": rid,
                        "content": content or "",
                        "title": title or "无标题",
                        "year": yn,
                        "file_path": fp or "",
                        "file_format": ff or "未知",
                    }
                )
            return result
        except Exception as e:
            logger.error(f"载入语料失败: {e}")
            return []

    def _get_table_columns(self, table: str) -> Set[str]:
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute(f"PRAGMA table_info({table})")
            cols = {r[1] for r in cur.fetchall()}
            conn.close()
            return cols
        except Exception:
            return set()

    def _pick(self, cols: Set[str], candidates: List[str]) -> Optional[str]:
        for c in candidates:
            if c in cols:
                return c
        return None

    # ---------- 结构化检索（保留） ----------
    def _fetch_structured(self, query: str, regulation_only: bool) -> List[Dict]:
        cols = self._get_table_columns("financial_structured_data")
        if not cols:
            return []
        year_col = self._pick(cols, ["year"])
        data_type_col = self._pick(cols, ["data_type"])
        item_col = self._pick(cols, ["item_name"])
        source_col = self._pick(cols, ["source_file", "file_path"])
        amount_col = self._pick(cols, ["amount"])
        unit_col = self._pick(cols, ["unit"])
        if not (data_type_col and item_col):
            return []
        where = "(%s LIKE ? OR %s LIKE ?)" % (item_col, data_type_col)
        if regulation_only:
            where += " AND %s = 'regulation'" % data_type_col
        sql = f"""
        SELECT {year_col or "''"}, {data_type_col}, {item_col},
               {amount_col or "0"}, {unit_col or "'元'"}, {source_col or "''"}
        FROM financial_structured_data
        WHERE {where}
        LIMIT 10
        """
        params = [f"%{query}%", f"%{query}%"]
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute(sql, params)
            rows = cur.fetchall()
            conn.close()
            out = []
            for y, dt, item, amt, unit, src in rows:
                out.append(
                    {
                        "year": y,
                        "data_type": dt,
                        "item_name": item,
                        "amount": float(amt) if amt else 0.0,
                        "unit": unit,
                        "source_file": src,
                        "score": 0.8 if regulation_only else 0.7,
                        "type": "regulation_data" if regulation_only else "structured_data",
                    }
                )
            return out
        except Exception as e:
            logger.warning(f"结构化检索失败: {e}")
            return []

    # ---------- 文本向量检索 ----------
    def _search_text(self, query: str, top_k: int, target_year: Optional[str]) -> List[Dict]:
        if not (self.model_loaded and self.embedding_model and self.doc_embeddings is not None and self.documents):
            return []

        try:
            # 截断过长的查询文本，防止爆内存
            q_text = query[:2000] if query else query
            q_emb = self.embedding_model.encode([q_text])[0]  # shape: (dim,)
        except Exception as e:
            logger.error(f"问题向量化失败: {e}")
            return []

        # 余弦相似度（向量已归一化，直接点积即可）
        sims = np.dot(self.doc_embeddings, q_emb)  # shape: (num_docs,)

        # 年份加权（乘法，保持归一化余弦相似度的可比性）
        if target_year:
            for i, doc in enumerate(self.documents):
                dy = doc["year"]
                if dy == target_year:
                    sims[i] *= 1.05  # 命中年份小幅提升
                elif dy.isdigit() and target_year.isdigit() and abs(int(dy) - int(target_year)) <= 1:
                    sims[i] *= 1.02

        if len(sims) <= top_k:
            idxs = np.argsort(sims)[::-1]
        else:
            part = np.argpartition(sims, -top_k)[-top_k:]
            idxs = part[np.argsort(sims[part])][::-1]

        results = []
        # snippet 长度调大到 1500 字，让 LLM 能看到更多正文中的条款细节。
        # 过短（300）会让 LLM 判定"上下文信息不足"而拒答，过长又会挤占 token 预算。
        _snippet_len = int(getattr(config, "RETRIEVAL_SNIPPET_LEN", 1500))
        for i in idxs:
            d = self.documents[i]
            content = d["content"] or ""
            snippet = (content[:_snippet_len] + "...") if len(content) > _snippet_len else content
            results.append(
                {
                    "id": d["id"],
                    "title": d["title"],
                    "year": d["year"],
                    "file_path": d["file_path"],
                    "file_format": d["file_format"],
                    "snippet": snippet,
                    "score": float(sims[i]),
                    "type": "text_document",
                }
            )
        return results

    # ---------- 对外主接口 ----------
    def retrieve(self, query: str, top_k: int = 10, target_year: Optional[str] = None) -> List[Dict]:
        if not query.strip():
            return []
        if self._should_refresh():
            logger.info("满足刷新条件，重建文档向量")
            self._rebuild_model()

        text_hits = self._search_text(query, top_k, target_year)
        structured_hits = self._fetch_structured(query, regulation_only=False)
        regulation_hits = self._fetch_structured(query, regulation_only=True)
        merged = text_hits + structured_hits + regulation_hits
        merged.sort(key=lambda x: x.get("score", 0), reverse=True)
        return merged[:top_k]

    def status(self) -> Dict:
        return {
            "model_loaded": self.model_loaded,
            "docs": len(self.documents),
            "last_model_update": self.last_model_update,
            "embeddings_shape": None if self.doc_embeddings is None else self.doc_embeddings.shape,
        }
