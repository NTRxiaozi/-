import os, sqlite3
from config import config

def main():
    db = config.DB_PATH
    print("DB 绝对路径:", os.path.abspath(db))
    if not os.path.exists(db):
        print("数据库文件不存在。")
        return
    conn = sqlite3.connect(db)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [r[0] for r in cur.fetchall()]
    if not tables:
        print("库中无任何表。")
        return
    print("现有表:", tables)
    for t in ["financial_documents", "financial_structured_data"]:
        if t not in tables:
            print(f"缺失表: {t}")
        else:
            cur.execute(f"SELECT COUNT(*) FROM {t}")
            cnt = cur.fetchone()[0]
            print(f"表 {t} 记录数: {cnt}")
    conn.close()

if __name__ == "__main__":
    main()

