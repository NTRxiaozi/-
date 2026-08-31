# verify_db.py
# 数据库结构与质量校验脚本
# 真实表结构（见 data_extraction.py 的 init_database）：
#   financial_documents(id, year, document_type, title, content, page_number,
#                       file_path, file_format, category, created_time)
#   financial_structured_data(id, year, data_type, category, item_name,
#                              amount, unit, source_file, created_time)
#   tuition_standards(id, year, major_name, tuition_fee, notes, created_time)
import os
import sqlite3
from textwrap import shorten

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "financial_data.db")


def open_conn():
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"数据库未找到: {DB_PATH}")
    return sqlite3.connect(DB_PATH)


def fetch_all(conn, sql, params=()):
    cur = conn.execute(sql, params)
    return cur.fetchall()


def table_exists(conn, name):
    r = fetch_all(conn, "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,))
    return len(r) == 1


def check_tables(conn):
    expected = ["financial_documents", "financial_structured_data", "tuition_standards"]
    return {t: table_exists(conn, t) for t in expected}


def count_rows(conn, table):
    if not table_exists(conn, table):
        return 0
    return fetch_all(conn, f"SELECT COUNT(*) FROM {table}")[0][0]


def sample_docs(conn, limit=5):
    if not table_exists(conn, "financial_documents"):
        return []
    # 字段：id, year, title, content, file_path（与真实 schema 一致）
    sql = """SELECT id, title, year, substr(content, 1, 60), file_path
             FROM financial_documents ORDER BY id DESC LIMIT ?"""
    return fetch_all(conn, sql, (limit,))


def duplicate_file_paths(conn):
    """按 file_path 查重（多条记录共享同一来源链接/文件路径）"""
    if not table_exists(conn, "financial_documents"):
        return 0, []
    sql = """SELECT file_path, COUNT(*) c FROM financial_documents
             WHERE file_path IS NOT NULL AND file_path <> ''
             GROUP BY file_path HAVING c > 1 ORDER BY c DESC"""
    rows = fetch_all(conn, sql)
    total = sum(r[1] - 1 for r in rows)
    return total, rows


def empty_or_short_content(conn, min_len=50):
    if not table_exists(conn, "financial_documents"):
        return 0
    sql = "SELECT COUNT(*) FROM financial_documents WHERE content IS NULL OR length(content) < ?"
    return fetch_all(conn, sql, (min_len,))[0][0]


def missing_year(conn):
    """缺失年份（financial_documents.year 为 INTEGER，NULL 即视为缺失）"""
    if not table_exists(conn, "financial_documents"):
        return 0
    sql = "SELECT COUNT(*) FROM financial_documents WHERE year IS NULL"
    return fetch_all(conn, sql)[0][0]


def structured_summary(conn):
    if not table_exists(conn, "financial_structured_data"):
        return {}
    total = count_rows(conn, "financial_structured_data")
    sql_types = "SELECT data_type, COUNT(*) FROM financial_structured_data GROUP BY data_type"
    sql_amount_nonzero = "SELECT COUNT(*) FROM financial_structured_data WHERE amount IS NOT NULL AND amount > 0"
    return {
        "total": total,
        "by_type": fetch_all(conn, sql_types),
        "with_amount": fetch_all(conn, sql_amount_nonzero)[0][0],
    }


def main():
    try:
        conn = open_conn()
    except Exception as e:
        print(f"[错误] 无法连接数据库: {e}")
        return

    print(f"数据库: {DB_PATH}")
    tables_ok = check_tables(conn)
    print("\n[表存在性]")
    for t, ok in tables_ok.items():
        print(f"  {t}: {'OK' if ok else '缺失'}")

    if not tables_ok.get("financial_documents"):
        conn.close()
        return

    total_docs = count_rows(conn, "financial_documents")
    total_struct = count_rows(conn, "financial_structured_data")
    print(f"\n[数量]")
    print(f"  文档总数: {total_docs}")
    print(f"  结构化条目: {total_struct}")

    miss_year_cnt = missing_year(conn)
    short_cnt = empty_or_short_content(conn)
    dup_total, dup_rows = duplicate_file_paths(conn)

    print("\n[质量检查]")
    print(f"  缺失年份: {miss_year_cnt}")
    print(f"  正文过短(<50字符): {short_cnt}")
    print(f"  重复来源链接记录数(多余的): {dup_total}")

    if dup_rows:
        print("  重复来源链接详情(最多前10):")
        for u, c in dup_rows[:10]:
            print(f"    {u} x{c}")

    print("\n[文档示例(最近5条)]")
    for doc in sample_docs(conn):
        doc_id, title, year, snippet, src = doc
        print(f"  #{doc_id} | {shorten(title or '无标题', 40)} | {year or '无年份'}")
        print(f"    摘要: {shorten(snippet or '', 60)}")
        print(f"    URL: {src}")

    struct_sum = structured_summary(conn)
    if struct_sum:
        print("\n[结构化数据概览]")
        print(f"  总数: {struct_sum['total']}")
        print(f"  有金额项: {struct_sum['with_amount']}")
        print("  按data_type统计:")
        for dt, cnt in struct_sum["by_type"]:
            print(f"    {dt}: {cnt}")

    print("\n[建议]")
    print("  1. 若重复较多，可在插入前用 file_path 查重。")
    print("  2. 缺失年份可尝试扩充正则或从标题/正文挖掘。")
    print("  3. 正文过短需检查选择器是否误匹配或页面反爬。")
    print("  4. 对结构化金额可补充单位与上下文质量校验。")

    conn.close()


if __name__ == "__main__":
    main()
