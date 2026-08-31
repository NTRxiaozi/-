# config.py - 统一配置文件
import os
from typing import Dict, Any

class Config:
    # 基础路径（项目根/当前文件所在目录）
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # 数据库绝对路径
    DB_PATH = os.getenv("DB_PATH", os.path.join(BASE_DIR, "financial_data.db"))

    # 智谱AI配置
    ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "REPLACE_WITH_REAL_KEY")
    # glm-4-flash 为免费模型；账户充值后可改回 "glm-4" 或用环境变量 ZHIPU_MODEL 覆盖
    ZHIPU_MODEL = os.getenv("ZHIPU_MODEL", "glm-4-flash")
    ZHIPU_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

    # 爬虫配置
    CRAWLER_BASE_URL = "https://cwc.tit.edu.cn/"
    CRAWLER_MAX_PAGES = 80
    CRAWLER_DELAY_RANGE = (0.4, 1.1)

    # Web服务配置
    FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
    FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))
    FLASK_DEBUG = os.getenv("FLASK_DEBUG", "False").lower() == "true"

    # 检索配置
    TFIDF_MAX_FEATURES = 5000
    TFIDF_MIN_DF = 2
    TFIDF_MAX_DF = 0.8
    RETRIEVAL_TOP_K = 5
    # 向量检索使用的嵌入模型名称（按实验步骤/手册.md 选择）
    EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
    # 财务处联系方式
    FINANCE_CONTACT = "0351-3566812"

    @classmethod
    def validate_config(cls) -> Dict[str, Any]:
        api_key = cls.ZHIPU_API_KEY
        # 排除占位符，避免在未配置真实 key 时误报“已启用”
        api_key_configured = bool(api_key) and api_key != "REPLACE_WITH_REAL_KEY"
        return {
            "zhipu_ai_configured": api_key_configured,
            "database_configured": os.path.exists(cls.DB_PATH),
            "crawler_configured": True
        }

config = Config()
