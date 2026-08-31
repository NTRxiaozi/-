# app.py - 统一主应用文件
import sys
import os
import logging
import threading
from datetime import datetime
# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 检查依赖
try:
    from flask import Flask, request, jsonify, render_template

    app = Flask(__name__)
except ImportError as e:
    print("缺少依赖：flask。请在项目虚拟环境中安装：")
    print("  pip install flask")
    print("详细错误：", e)
    sys.exit(1)

# 导入配置和模块
from config import config

try:
    from data_extraction import EnhancedDataExtractor
    from qa_engine import EnhancedQAEngine
except ImportError as e:
    print(f"无法导入本地模块: {e}")
    print("请确保所有模块文件都在正确的位置")
    sys.exit(1)

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# 使用锁确保模型在多线程环境下的安全访问
model_lock = threading.Lock()
qa_engine = None
data_extractor = None


def initialize_services():
    """初始化所有服务"""
    global qa_engine, data_extractor

    try:
        # 初始化数据提取器
        data_extractor = EnhancedDataExtractor(config.DB_PATH)
        logger.info("数据提取器初始化完成")

        # 初始化QA引擎
        qa_engine = EnhancedQAEngine(config.DB_PATH)
        logger.info("QA引擎初始化完成")

        # 显示引擎状态
        if qa_engine:
            status = qa_engine.get_engine_status()
            logger.info(f"引擎状态: {status}")

    except Exception as e:
        logger.error(f"服务初始化失败: {str(e)}")
        qa_engine = None
        data_extractor = None


def ensure_data_ready():
    """确保数据准备就绪"""
    if not data_extractor:
        logger.error("数据提取器未初始化")
        return False

    try:
        document_count = data_extractor.get_document_count()
        if document_count == 0:
            logger.info("数据库为空，开始从官网抓取财务制度...")
            data_extractor.process_cwc_financial_regulations(config.CRAWLER_BASE_URL)
            document_count = data_extractor.get_document_count()
            logger.info(f"数据抓取完成，共 {document_count} 个文档")
        else:
            logger.info(f"数据库已有 {document_count} 个文档")
        return True
    except Exception as e:
        logger.error(f"数据准备失败: {str(e)}")
        return False


# 在应用启动时初始化服务
initialize_services()


@app.route('/')
def index():
    """首页"""
    config_status = config.validate_config()
    engine_status = qa_engine.get_engine_status() if qa_engine else {}

    return render_template('index.html',
                           config_status=config_status,
                           engine_status=engine_status,
                           finance_contact=config.FINANCE_CONTACT)


@app.route('/ask', methods=['POST'])
def ask_question():
    """问答接口"""
    if not qa_engine:
        return jsonify({
            "error": "系统正在初始化，请稍后重试",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }), 503

    user_question = request.form.get('question', '').strip()
    if not user_question:
        return jsonify({
            "error": "问题不能为空",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }), 400

    try:
        # 使用锁确保线程安全
        with model_lock:
            answer = qa_engine.generate_answer(user_question)

        return jsonify({
            "question": user_question,
            "answer": answer,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
    except Exception as e:
        logger.error(f"处理问题时出错: {str(e)}")
        return jsonify({
            "error": "系统处理问题时出现错误，请稍后重试",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }), 500


@app.route('/api/ask', methods=['POST'])
def api_ask():
    """API问答接口"""
    if not qa_engine:
        return jsonify({
            "ok": False,
            "msg": "系统正在初始化",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }), 503

    data = request.get_json(silent=True) or {}
    user_question = data.get('q', '').strip()

    if not user_question:
        return jsonify({
            "ok": False,
            "msg": "缺少参数q或问题为空",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }), 400

    try:
        with model_lock:
            answer = qa_engine.generate_answer(user_question)

        return jsonify({
            "ok": True,
            "question": user_question,
            "answer": answer,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
    except Exception as e:
        logger.error(f"API处理问题时出错: {str(e)}")
        return jsonify({
            "ok": False,
            "msg": "系统处理问题时出现错误",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }), 500


@app.route('/health')
def health_check():
    """健康检查端点"""
    if not qa_engine:
        return jsonify({
            "status": "initializing",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }), 503

    status = qa_engine.get_engine_status()
    return jsonify({
        "status": "healthy",
        "zhipu_ai_enabled": status["zhipu_ai_enabled"],
        "retriever_loaded": status["retriever_loaded"],
        "engine_type": status["engine_type"],
        "service": "太原工业学院财务智能问答系统（增强版）",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })


@app.route('/api/data_status', methods=['GET'])
def data_status():
    """数据状态检查接口"""
    try:
        import sqlite3
        conn = sqlite3.connect(config.DB_PATH)
        cursor = conn.cursor()

        # 获取各类文档数量
        cursor.execute("SELECT COUNT(*) FROM financial_documents")
        total_docs = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM financial_structured_data")
        total_structured = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(DISTINCT file_format) FROM financial_documents")
        format_types = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(DISTINCT category) FROM financial_documents")
        categories = cursor.fetchone()[0]

        conn.close()

        return jsonify({
            "total_documents": total_docs,
            "structured_data": total_structured,
            "file_formats": format_types,
            "categories": categories,
            "status": "ok",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
    except Exception as e:
        logger.error(f"数据状态检查失败: {str(e)}")
        return jsonify({
            "error": "数据状态检查失败",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }), 500


@app.route('/api/system_status', methods=['GET'])
def system_status():
    """系统状态检查接口"""
    config_status = config.validate_config()
    engine_status = qa_engine.get_engine_status() if qa_engine else {}
    data_ready = ensure_data_ready() if data_extractor else False

    return jsonify({
        "config": config_status,
        "engine": engine_status,
        "data_ready": data_ready,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })


@app.route('/admin/update_data', methods=['POST'])
def admin_update_data():
    """管理员数据更新接口"""
    if not data_extractor:
        return jsonify({
            "ok": False,
            "msg": "数据提取器未初始化",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }), 503

    try:
        # 重新抓取数据
        data_extractor.process_cwc_financial_regulations(config.CRAWLER_BASE_URL)
        document_count = data_extractor.get_document_count()

        return jsonify({
            "ok": True,
            "msg": f"数据更新完成，当前文档数量: {document_count}",
            "document_count": document_count,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
    except Exception as e:
        logger.error(f"数据更新失败: {str(e)}")
        return jsonify({
            "ok": False,
            "msg": f"数据更新失败: {str(e)}",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }), 500
@app.route('/debug/zhipu_test', methods=['GET'])
def debug_zhipu_test():
    """调试：检查智谱AI是否能基于数据库数据生成回答"""
    import sqlite3

    try:
        # 1. 读取一条数据库记录
        conn = sqlite3.connect(config.DB_PATH)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, title, content FROM financial_documents LIMIT 1"
        )
        row = cursor.fetchone()
        conn.close()

        if not row:
            return jsonify({
                "ok": False,
                "msg": "数据库中没有任何财务制度文档",
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }), 500

        doc_id, title, content = row

        # 2. 构造一个简单问题，调用 QA 引擎（内部会使用智谱AI+RAG）
        if not qa_engine:
            return jsonify({
                "ok": False,
                "msg": "QA引擎未初始化",
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }), 503

        test_question = f"请根据太原工业学院财务制度，简要说明与《{title}》相关的主要内容。"
        with model_lock:
            answer = qa_engine.generate_answer(test_question)

        return jsonify({
            "ok": True,
            "db_sample": {
                "id": doc_id,
                "title": title,
                "content_preview": content[:200] if content else ""
            },
            "test_question": test_question,
            "zhipu_answer": answer,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })

    except Exception as e:
        logger.error(f"智谱AI调试接口出错: {str(e)}")
        return jsonify({
            "ok": False,
            "msg": f"调试失败: {str(e)}",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }), 500


# 模板文件统一由 templates/index.html 维护，此处不再在代码中覆写。


if __name__ == '__main__':
    # 检查环境变量
    config_status = config.validate_config()

    if not config_status["zhipu_ai_configured"]:
        print("⚠ 警告: 未设置ZHIPU_API_KEY环境变量，智谱AI将不可用")
        print("请设置环境变量: export ZHIPU_API_KEY=your_api_key_here")

    # 确保数据就绪
    ensure_data_ready()

    print(f"启动服务在 http://{config.FLASK_HOST}:{config.FLASK_PORT}")
    app.run(
        debug=config.FLASK_DEBUG,
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        threaded=True
    )
