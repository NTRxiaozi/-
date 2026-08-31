import logging
from typing import Dict

from config import config
from retrieval_module import EnhancedRetrievalModule

logger = logging.getLogger(__name__)

# 可选依赖：智谱 AI 生成模块
try:
    from zhipu_ai import ZhipuAIEngine
except Exception as e:
    logger.warning(f"zhipu_ai 模块加载失败，将退化为检索片段拼接模式: {e}")
    ZhipuAIEngine = None


class EnhancedQAEngine:
    """
    增强版问答引擎（RAG + 智谱 AI 生成）：
    - 内部持有 RAG 检索模块 EnhancedRetrievalModule
    - 检索到上下文后调用智谱 AI 生成最终回答（真正的 RAG + LLM）
    - 智谱 AI 不可用时退化为检索片段拼接
    - 对外提供 generate_answer 和 get_engine_status
    """

    # 与 config.py 保持一致的占位符
    _PLACEHOLDER_KEY = "REPLACE_WITH_REAL_KEY"

    def __init__(self, db_path: str):
        self.db_path = db_path
        # 最低检索相似度阈值：所有命中 sim 均低于此值时拒答，防止 LLM 幻觉编造。
        # 说明：bge-m3 对中文关键词查询的余弦相似度普遍分布在 0.40-0.70 区间。
        # 阈值过低会让弱相关片段通过 -> LLM 在空壳文档上用常识编造；
        # 阈值过高会让真答案也被拒。0.52 为经验折中值，可让"差旅费/专项资金/培训费"
        # 等真查询通过，同时拦截"25年度财政报告""量子力学"等库里没有的查询。
        self.min_similarity = float(getattr(config, "RETRIEVAL_MIN_SIMILARITY", 0.52))
        # 初始化检索模块（RAG 检索）
        try:
            self.retriever = EnhancedRetrievalModule(db_path=self.db_path)
            self.retriever_loaded = True
        except Exception as e:
            logger.error(f"初始化检索模块失败: {e}")
            self.retriever = None
            self.retriever_loaded = False

        # 初始化智谱 AI 生成引擎
        self.zhipu_engine = None
        self.zhipu_ai_enabled = False
        api_key = getattr(config, "ZHIPU_API_KEY", None)
        key_valid = bool(api_key) and api_key != self._PLACEHOLDER_KEY
        if key_valid and ZhipuAIEngine is not None:
            try:
                self.zhipu_engine = ZhipuAIEngine(api_key=api_key)
                self.zhipu_ai_enabled = bool(self.zhipu_engine.enabled)
            except Exception as e:
                logger.warning(f"初始化智谱AI引擎失败，退化为检索拼接模式: {e}")
                self.zhipu_engine = None
                self.zhipu_ai_enabled = False
        else:
            if not key_valid:
                logger.warning("未配置有效的 ZHIPU_API_KEY，智谱AI不可用，退化为检索拼接模式")
            elif ZhipuAIEngine is None:
                logger.warning("zhipu_ai 模块不可用，退化为检索拼接模式")

    # 短文档阈值：content 字数低于此值的多为导航/菜单/索引页，不是真正的知识载体。
    # 在 _build_context 里会被过滤掉，避免给 LLM 喂"空壳"。
    _MIN_SNIPPET_LEN = 200

    def _build_context(self, hits) -> str:
        """把检索命中的片段拼接成喂给大模型的上下文。
        过滤掉 snippet 长度 < 200 字的命中（它们通常是导航/菜单页，不是真正的知识载体）。
        若过滤后一个都不剩，则回退用全部命中（保证至少有些内容可答）。
        """
        kept, dropped = [], []
        for h in hits:
            sn = h.get("snippet") or ""
            if len(sn) >= self._MIN_SNIPPET_LEN:
                kept.append(h)
            else:
                dropped.append(h)
        # 若全被过滤，退回到全部命中，避免空 context
        if not kept:
            kept = hits
            logger.warning(
                f"检索命中的片段全部过短（<{self._MIN_SNIPPET_LEN}字），"
                f"回退使用全部 {len(hits)} 条命中"
            )

        parts = []
        for i, h in enumerate(kept, 1):
            if h.get("type") == "text_document":
                parts.append(
                    f"[文档{i}] 标题：{h.get('title', '')}\n"
                    f"年份：{h.get('year', '')}\n"
                    f"内容：{h.get('snippet', '')}"
                )
            elif h.get("type") in ("regulation_data", "structured_data"):
                parts.append(
                    f"[结构化数据{i}] 类型：{h.get('data_type', '')} | "
                    f"项目：{h.get('item_name', '')} | "
                    f"金额：{h.get('amount', '')}{h.get('unit', '')} | "
                    f"来源：{h.get('source_file', '')}"
                )
        return "\n\n".join(parts)

    def _fallback_answer(self, hits) -> str:
        """智谱 AI 不可用时的降级回答：直接拼接检索片段"""
        parts = []
        for h in hits:
            if h.get("type") == "text_document":
                parts.append(
                    f"【标题】{h.get('title', '')}\n"
                    f"【年份】{h.get('year', '')}\n"
                    f"【内容】{h.get('snippet', '')}\n"
                )
        return "\n\n".join(parts) if parts else "已检索到相关数据，但未能生成可读答案，请稍后再试。"

    def generate_answer(self, question: str) -> str:
        """
        问答主接口（RAG + 智谱 AI 生成）。
        流程：检索 top_k 相关片段 → 拼成上下文 → 调用智谱 AI 生成回答。
        智谱 AI 不可用或调用失败时降级为检索片段拼接。
        """
        q = (question or "").strip()
        if not q:
            return "请提供具体的问题内容。"

        if not self.retriever_loaded or not self.retriever:
            return "检索引擎未就绪，请稍后再试。"

        try:
            top_k = int(getattr(config, "RETRIEVAL_TOP_K", 5))
            hits = self.retriever.retrieve(q, top_k=top_k)
            if not hits:
                return "当前知识库中未检索到与该问题相关的财务制度或数据。"

            # 过滤短文档，记录诊断信息
            kept_hits = [h for h in hits if len(h.get("snippet") or "") >= self._MIN_SNIPPET_LEN]
            diag_info = [
                f"sim={h.get('score',0):.3f}/len={len(h.get('snippet') or '')}/title={h.get('title','')}"
                for h in hits
            ]
            logger.info(
                f"[检索诊断] query={q!r} top_k={len(hits)} "
                f"kept(>= {self._MIN_SNIPPET_LEN}字)={len(kept_hits)}/{len(hits)} "
                f"hits=" + " | ".join(diag_info)
            )

            # 拒答阈值：所有命中的最高相似度低于阈值时，视为"库里没有真答案"。
            # 说明：bge-m3 对中文关键词查询的余弦相似度分布 0.40-0.70 区间。
            # 策略：
            #   < 0.48 硬拒答（判定为完全无关，例如"量子力学"sim=0.29）
            #   0.48 ~ 0.55 软召回（交给 LLM 严格判定上下文是否真能回答）
            #   >= 0.55 强召回（直接交给 LLM 作答）
            # 这样既拦截了无关查询，又让库里真有文档的查询进入 LLM 验证环节。
            _HARD_REJECT_THRESHOLD = 0.48
            max_sim = max((h.get("score", 0) for h in hits), default=0.0)
            if max_sim < _HARD_REJECT_THRESHOLD:
                logger.info(
                    f"检索最高相似度 {max_sim:.3f} < 硬阈值 {_HARD_REJECT_THRESHOLD}，拒答。问题: {q}"
                )
                return (
                    f"当前知识库中未检索到与该问题相关的财务制度或数据"
                    f"（最高相似度仅 {max_sim:.2f}）。"
                    f"建议您：\n"
                    f"  1. 换一个更具体的说法试试（例如 '差旅费报销标准'、'专项资金管理办法'）；\n"
                    f"  2. 若需最新年度预算/决算公开信息，请直接访问太原工业学院财务处官网"
                    f"（https://cwc.tit.edu.cn/）或拨打财务处电话 0351-3566812。"
                )

            # 优先使用智谱 AI 基于上下文生成回答
            if self.zhipu_engine and self.zhipu_ai_enabled:
                context = self._build_context(hits)
                # 把召回相似度传给 LLM，让其在弱召回时严格判定
                answer = self.zhipu_engine.generate_answer(
                    q, context=context, retrieval_confidence=max_sim
                )
                if answer:
                    return answer
                logger.warning("智谱AI生成失败，降级为检索片段拼接")
                return self._fallback_answer(hits)

            # 降级：仅返回检索片段
            return self._fallback_answer(hits)
        except Exception as e:
            logger.error(f"生成答案时出错: {e}")
            return "系统在生成答案时出现错误，请稍后再试。"

    def get_engine_status(self) -> Dict:
        """
        提供给 app.py 的状态信息。
        """
        return {
            "engine_type": "EnhancedQAEngine(RAG+ZhipuAI)" if self.zhipu_ai_enabled else "EnhancedQAEngine(RAG)",
            "zhipu_ai_enabled": self.zhipu_ai_enabled,
            "retriever_loaded": self.retriever_loaded,
        }
