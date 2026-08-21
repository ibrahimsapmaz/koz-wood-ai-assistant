import os
import re
import sqlite3
import json
from foundry_local_sdk import Configuration, FoundryLocalManager


PRODUCT_CODE_PATTERN = re.compile(r"### Ürün Kodu:\s*([A-Za-z0-9]+)")
PRICE_PATTERN = re.compile(r"Güncel Fiyat:\s*([\d\.,]+)\s*TL")
STOCK_PATTERN = re.compile(r"Güncel Stok:\s*(\d+)")


def parse_price(price_str):
    
    return float(price_str.replace(".", "").replace(",", "."))


def setup_database():
    conn = sqlite3.connect('kozwood_knowledge.db')
    cursor = conn.cursor()
    cursor.execute('DROP TABLE IF EXISTS documents')
    cursor.execute('''
        CREATE TABLE documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT,
            embedding TEXT,
            product_code TEXT,
            price REAL,
            stock INTEGER
        )
    ''')
    
    cursor.execute('CREATE INDEX idx_product_code ON documents(product_code)')
    conn.commit()
    return conn


def process_and_ingest(folder_path, conn):
    config = Configuration(app_name="KozWood_AI")
    FoundryLocalManager.initialize(config)
    manager = FoundryLocalManager.instance

    print("Yapay Zeka Modeli yükleniyor...")
    model = manager.catalog.get_model("qwen3-embedding-0.6b")
    model.download()
    model.load()
    print("Model hazır!")

    embedding_client = model.get_embedding_client()
    cursor = conn.cursor()

    
    CHUNK_TRIGGERS = ("### Soru:", "### Ürün Kodu:", "### Genel")

    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            file_path = os.path.join(folder_path, filename)
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()

                chunks = []
                current_chunk = ""

                for line in content.split('\n'):
                    line = line.strip()
                    if not line:
                        continue

                    if line.startswith(CHUNK_TRIGGERS):
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        current_chunk = line + "\n"
                    else:
                        current_chunk += line + "\n"

                if current_chunk:
                    chunks.append(current_chunk.strip())

                print(f"{filename} Markdown yapısıyla parçalandı... Toplam Parça: {len(chunks)}")

                for chunk in chunks:
                    if len(chunk) > 15:
                        response = embedding_client.generate_embedding(chunk)
                        vector = response.data[0].embedding
                        vector_str = json.dumps(vector)

                    
                        code_match = PRODUCT_CODE_PATTERN.match(chunk)
                        product_code = code_match.group(1).upper() if code_match else None

                        price_match = PRICE_PATTERN.search(chunk)
                        price = parse_price(price_match.group(1)) if price_match else None

                        stock_match = STOCK_PATTERN.search(chunk)
                        stock = int(stock_match.group(1)) if stock_match else None

                        cursor.execute(
                            "INSERT INTO documents (content, embedding, product_code, price, stock) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (chunk, vector_str, product_code, price, stock)
                        )

                print(f"BAŞARILI: {filename} veritabanına işlendi.\n")

    conn.commit()


if __name__ == "__main__":
    print("Koz Wood Veritabanı Yeniden Yapılandırılıyor...\n")
    db_conn = setup_database()
    process_and_ingest("docs", db_conn)
    print("HARİKA! Dosyalar Qwen formatına uygun olarak veritabanına aktarıldı.")