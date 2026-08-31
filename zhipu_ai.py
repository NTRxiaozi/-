# zhipu_ai.py - 修复版智谱AI集成
import requests
import json
import logging
from typing import Dict, Any, Optional
from config import config

logger = logging.getLogger(__name__)


class ZhipuAIEngine:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or config.ZHIPU_API_KEY
        self.base_url = config.ZHIPU_BASE_URL
        self.enabled = bool(self.api_key)
        self.timeout = 30

        if not self.enabled:
            logger.warning("智谱AI未启用，请设置ZHIPU_API_KEY环境变量")

    def generate_answer(self, query: str, context: str = "",
                       retrieval_confidence: float = 1.0) -> Optional[str]:
        """使用智谱AI生成答案，带有完整的错误处理

        Args:
            query: 用户问题
            context: RAG 检索到的上下文
            retrieval_confidence: 检索相似度（0-1），越低 LLM 越要谨慎
        """
        if not self.enabled:
            logger.warning("智谱AI未启用")
            return None

        if not query or not query.strip():
            logger.warning("查询内容为空")
            return None

        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }

            # 构建提示词
            prompt = self._build_prompt(
                query, context, retrieval_confidence=retrieval_confidence
            )

            payload = {
                "model": config.ZHIPU_MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "temperature": 0.1,  # 低随机性保证准确性
                "max_tokens": 2000
            }

            logger.debug(f"发送请求到智谱AI: {query[:100]}...")
            response = requests.post(
                self.base_url,
                headers=headers,
                json=payload,
                timeout=self.timeout
            )

            # 检查HTTP状态码
            if response.status_code != 200:
                logger.error(f"智谱AI API返回错误状态码: {response.status_code}")
                logger.error(f"响应内容: {response.text}")
                return None

            response.raise_for_status()

            result = response.json()

            # 检查API响应结构
            if 'choices' not in result or not result['choices']:
                logger.error(f"智谱AI响应格式异常: {result}")
                return None

            message = result['choices'][0].get('message', {})
            content = message.get('content', '').strip()

            if not content:
                logger.warning("智谱AI返回空内容")
                return None

            logger.debug("智谱AI调用成功")
            return content

        except requests.exceptions.Timeout:
            logger.error("智谱AI请求超时")
            return None
        except requests.exceptions.ConnectionError:
            logger.error("智谱AI连接错误")
            return None
        except requests.exceptions.HTTPError as e:
            logger.error(f"智谱AI HTTP错误: {str(e)}")
            return None
        except KeyError as e:
            logger.error(f"智谱AI响应格式错误，缺少字段: {str(e)}")
            return None
        except json.JSONDecodeError as e:
            logger.error(f"智谱AI响应JSON解析错误: {str(e)}")
            return None
        except Exception as e:
            logger.error(f"智谱AI调用失败: {str(e)}")
            return None

    def _build_prompt(self, query: str, context: str,
                      retrieval_confidence: float = 1.0) -> str:
        """
        构建提示词 —— 严格 RAG 模式。
        核心原则：仅根据提供的上下文回答，禁止使用任何"常识"/"推测"/"背景知识"
                 在上下文不足时必须直接说明"未找到"，不得编造。

        retrieval_confidence: 检索最高相似度，值越低表示"弱召回"——
            此时即便有命中的片段，也必须严格验证内容是否真的回答了问题。
        """
        # 把相似度做成可读的等级描述
        if retrieval_confidence >= 0.55:
            conf_desc = f"高（检索相似度 {retrieval_confidence:.2f}）"
        elif retrieval_confidence >= 0.48:
            conf_desc = f"中低（检索相似度 {retrieval_confidence:.2f}）"
        else:
            conf_desc = f"低（检索相似度 {retrieval_confidence:.2f}）—— 理论上不应进入此处"

        prompt = f"""你是太原工业学院财务处的**严格依据知识问答助手**。你必须**只**依据下面提供的"上下文信息"回答用户问题，其他任何知识（包括财务常识、通用知识、你自己的训练知识）都不得使用。

【检索置信度】{conf_desc}  —— 这是系统给你的检索质量提示。

【上下文信息】
{context if context else '（未检索到任何相关上下文）'}

【用户问题】{query}

【严格规则 —— 必须逐条遵守】
1. **只允许使用【上下文信息】中明确出现的内容作答**，不得补充任何上下文之外的事实、数字、规定、流程、术语。
2. 如果【上下文信息】中没有能直接回答该问题的内容，**必须直接回答**："当前知识库中未找到该问题的相关规定或数据。" —— 不得尝试用常识补全，不得基于"可能""通常""一般"等措辞做推测性回答。
3. 如果【检索置信度】为"中低"，这意味着检索质量较差，你必须特别严格地核对：上下文里是否真的有文档正文（而不是只有目录、标题、导航条目），并且正文里是否真的**明确回答了**用户的具体问题。若做不到，按规则 2 拒答。
4. 禁止出现"基于财务常识""根据一般规定""通常情况下"等明显超出上下文的表述。
5. 回答中如引用上下文里的具体数字、年份、文件名、条款号，必须保证这些信息**原文出现在上下文中**，若不在则不得提及。
6. 最后统一附上太原工业学院财务处联系电话：{config.FINANCE_CONTACT}。

【现在请严格按照上述规则回答】"""
        return prompt

    def test_connection(self) -> bool:
        """测试API连接"""
        if not self.enabled:
            return False

        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }

            # 发送一个简单的测试请求
            payload = {
                "model": config.ZHIPU_MODEL,
                "messages": [{"role": "user", "content": "测试连接"}],
                "max_tokens": 10
            }

            response = requests.post(
                self.base_url,
                headers=headers,
                json=payload,
                timeout=10
            )

            return response.status_code == 200
        except Exception as e:
            logger.error(f"智谱AI连接测试失败: {str(e)}")
            return False