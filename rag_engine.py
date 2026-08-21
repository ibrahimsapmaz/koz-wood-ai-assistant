import re
import sqlite3
import json
import math
from foundry_local_sdk import Configuration, FoundryLocalManager
from foundry_local_sdk.openai.chat_client import ChatClientSettings

FALLBACK_MESSAGE = (
    "Bu konuda detaylı bilgi için lütfen kozwoodshop@gmail.com "
    "adresinden bizimle iletişime geçin."
)
KARGO_UCRETI = 200  


PRODUCT_CODE_IN_QUESTION = re.compile(r"\b([A-Za-z]{2}\d{2}[A-Za-z]{2})\b")


QUANTITY_PATTERN = re.compile(r"(\d+)\s*(tane|adet)")

PRICE_PATTERN = re.compile(r"Güncel Fiyat:\s*([\d\.,]+)\s*TL")
STOCK_PATTERN = re.compile(r"Güncel Stok:\s*(\d+)")


SORU_LINE_PATTERN = re.compile(r"^###\s*Soru:.*\n?", re.MULTILINE)
CEVAP_LABEL_PATTERN = re.compile(r"\*\*Cevap:\*\*\s*")


def strip_question_for_context(chunk_content):
    """SSS chunk'larından soru cümlesini çıkarır, sadece cevabı bırakır.
    Ürün kartı chunk'larına (### Ürün Kodu: ile başlayanlar) dokunmaz,
    çünkü oradaki başlık satırı kodun doğru referans edilmesine yardımcı olur."""
    if chunk_content.startswith("### Ürün Kodu:"):
        return chunk_content
    cleaned = SORU_LINE_PATTERN.sub("", chunk_content)
    cleaned = CEVAP_LABEL_PATTERN.sub("", cleaned)
    return cleaned.strip()


def extract_product_codes(question):
    """Sorudaki TÜM ürün kodlarını (tekrarsız, sırayla) döndürür."""
    found = PRODUCT_CODE_IN_QUESTION.findall(question)
    seen = []
    for code in found:
        code = code.upper()
        if code not in seen:
            seen.append(code)
    return seen


def extract_quantity(question):
    match = QUANTITY_PATTERN.search(question)
    return int(match.group(1)) if match else None


def parse_price(price_str):
    # "2.750" -> 2750.0 ; "700" -> 700.0  (veride ondalık virgül kullanılmıyor)
    return float(price_str.replace(".", "").replace(",", "."))


def get_product_row(code, conn):
    """Ürün kodu için KESİN eşleşme arar (embedding benzerliğine güvenmez).
    content, price ve stock'u birlikte döndürür; bulunamazsa None."""
    cursor = conn.cursor()
    cursor.execute(
        "SELECT content, price, stock FROM documents WHERE product_code = ?", (code,)
    )
    row = cursor.fetchone()
    if row is None:
        return None
    return {"content": row[0], "price": row[1], "stock": row[2]}


def compute_production_delay_days(quantity):
    """Toplu sipariş üretim süresi uzatma kuralı (SSS'ten):
    5'ten fazla -> +2 gün, 10'dan fazla -> +3 gün, aksi halde +0.
    Bu tamamen sayısal/koşullu bir iş kuralı; LLM'e bırakmak yerine
    (gerçek testte '10 adet' sorusuna model yanlışlıkla '5 gün' demişti)
    burada kesin olarak hesaplıyoruz."""
    if quantity > 10:
        return 3
    elif quantity > 5:
        return 2
    return 0


SIMILARITY_THRESHOLD = 0.45
TOP_K = 3


# 1. Matematiksel Benzerlik Fonksiyonu
def cosine_similarity(vec1, vec2):
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    magnitude1 = math.sqrt(sum(a * a for a in vec1))
    magnitude2 = math.sqrt(sum(b * b for b in vec2))
    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0
    return dot_product / (magnitude1 * magnitude2)



def get_top_chunks(query_vector, conn, top_k=TOP_K, threshold=SIMILARITY_THRESHOLD):
    cursor = conn.cursor()
    cursor.execute("SELECT content, embedding FROM documents")
    rows = cursor.fetchall()

    similarities = []
    for row in rows:
        content = row[0]
        db_vector = json.loads(row[1])
        score = cosine_similarity(query_vector, db_vector)
        similarities.append((score, content))

    similarities.sort(key=lambda x: x[0], reverse=True)

    top_candidates = similarities[:top_k]
    relevant = [(score, content) for score, content in top_candidates if score >= threshold]
    return relevant


# 3. GERÇEK LOCAL LLM (RAG) MOTORU
def main():
    print("Koz Wood Asistanı Yükleniyor...")

    config = Configuration(app_name="KozWood_AI")
    FoundryLocalManager.initialize(config)
    manager = FoundryLocalManager.instance

    print("Yapay Zeka modelleri hazırlanıyor (Lütfen bekleyin)...")

    emb_model = manager.catalog.get_model("qwen3-embedding-0.6b")
    emb_model.load()
    embedding_client = emb_model.get_embedding_client()

    print("Chat modeli aranıyor...")
    available_models = manager.catalog.list_models()
    chat_model = None
    target_keyword = "qwen2.5-1.5b-instruct"

    for model in available_models:
        m_id = getattr(model, 'id', str(model))
        if target_keyword in m_id.lower():
            if hasattr(model, 'download'):
                chat_model = model
            else:
                clean_id = m_id.split(':')[0]
                chat_model = manager.catalog.get_model(clean_id)
            break

    if chat_model is None:
        raise Exception(f"!!! HATA: Katalogda {target_keyword} modeli bulunamadı.")

    print("Chat modeli yükleniyor...")
    chat_model.download()
    chat_model.load()
    chat_client = chat_model.get_chat_client()

    
    chat_client.settings = ChatClientSettings(
        max_tokens=300,          
        temperature=0.0,         
        frequency_penalty=0.4,   
    )

    conn = sqlite3.connect('kozwood_knowledge.db')

    print("\n" + "=" * 50)
    print("SİSTEM HAZIR! Koz Wood Asistanına soru sorabilirsiniz.")
    print("Çıkmak için 'q' yazıp Enter'a basabilirsiniz.")
    print("=" * 50 + "\n")

    while True:
        user_question = input("Sen: ")
        if user_question.lower() == 'q':
            break

        print("Asistan: (Bilgiler taranıyor...)")

        codes = extract_product_codes(user_question)
        quantity = extract_quantity(user_question)

        
        if len(codes) >= 2:
            rows = {code: get_product_row(code, conn) for code in codes}
            missing = [c for c, r in rows.items() if r is None]
            if missing:
                print(f"Asistan: Şu kod(lar) kataloğumuzda bulunmuyor: {', '.join(missing)}.\n")
                continue
            parts = []
            prices = {}
            for code, row in rows.items():
                price_match = PRICE_PATTERN.search(row["content"])
                price = parse_price(price_match.group(1)) if price_match else None
                prices[code] = price
                parts.append(f"{code}: {price:.0f} TL" if price is not None else f"{code}: fiyat bilgisi yok")
            summary = ", ".join(parts)
            if len(prices) == 2 and all(v is not None for v in prices.values()):
                vals = list(prices.values())
                diff = abs(vals[0] - vals[1])
                print(f"Asistan: {summary}. Aradaki fiyat farkı {diff:.0f} TL.\n")
            else:
                print(f"Asistan: {summary}.\n")
            continue

        
        if len(codes) == 1 and quantity is not None:
            row = get_product_row(codes[0], conn)
            if row is None:
                print(f"Asistan: '{codes[0]}' kodlu bir ürünümüz bulunmamaktadır.\n")
                continue
            content = row["content"]
            price_match = PRICE_PATTERN.search(content)
            stock_match = STOCK_PATTERN.search(content)
            price = parse_price(price_match.group(1)) if price_match else None
            stock = int(stock_match.group(1)) if stock_match else None

            reply_parts = []
            if stock is not None:
                if quantity > stock:
                    reply_parts.append(
                        f"Üzgünüz, {codes[0]} için stokta şu anda sadece {stock} adet bulunuyor, "
                        f"{quantity} adet için yeterli değil."
                    )
                else:
                    reply_parts.append(f"Evet, {codes[0]} stokta {stock} adet mevcut, {quantity} adet karşılanabilir.")
            if price is not None:
                total = price * quantity + KARGO_UCRETI
                reply_parts.append(
                    f"{quantity} adet için toplam tutar {price:.0f} TL x {quantity} + {KARGO_UCRETI} TL kargo "
                    f"= {total:.0f} TL olur."
                )
            print(f"Asistan: {' '.join(reply_parts)}\n")
            continue

        
        if codes == [] and quantity is not None and re.search(
            r"üretim|gün|uzar|sipariş", user_question, re.IGNORECASE
        ):
            extra_days = compute_production_delay_days(quantity)
            if extra_days == 0:
                print(f"Asistan: {quantity} adetlik siparişte üretim süresine ek gün eklenmez.\n")
            else:
                print(f"Asistan: {quantity} adetlik siparişte üretim süresine +{extra_days} gün eklenir.\n")
            continue

        
        if len(codes) == 1:
            row = get_product_row(codes[0], conn)
            if row is None:
                print(f"Asistan: '{codes[0]}' kodlu bir ürünümüz bulunmamaktadır.\n")
                continue
            context_text = strip_question_for_context(row["content"])
        else:
            
            emb_response = embedding_client.generate_embedding(user_question)
            query_vector = emb_response.data[0].embedding
            relevant_chunks = get_top_chunks(query_vector, conn)

            
            if not relevant_chunks:
                print(f"Asistan: {FALLBACK_MESSAGE}\n")
                continue

            context_text = "\n\n".join(
                strip_question_for_context(content) for _, content in relevant_chunks
            )

        
        system_prompt = (
            "Sen Koz Wood atölyesinin müşteri temsilcisisin. Sadece aşağıdaki "
            "[BİLGİ] bölümündeki bilgilere dayanarak, kısa ve net bir Türkçe "
            "cevap ver. Kendinden bilgi, fiyat veya kural ekleme. Kullanıcının "
            "sorusunu tekrar etme, doğrudan cevabı yaz.\n\n"
            "ÇOK ÖNEMLİ: [BİLGİ] metninde bir olumsuzluk (hayır, "
            "verilmemektedir, yapılmamaktadır, kabul edilmemektedir) varsa "
            "cevabını da olumsuz ver; anlamı asla tersine çevirme.\n\n"
            "Örnek:\n"
            "Soru: Ürünlerimize logo bastırabilir misiniz?\n"
            "[BİLGİ]: Şu an için ürünlerimize lazer kazıma, isimlendirme "
            "veya özel işaretleme hizmeti verilmemektedir.\n"
            "Cevap: Hayır, şu anda ürünlere logo veya isim baskısı "
            "yapmıyoruz.\n\n"
            f"[BİLGİ]:\n{context_text}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_question}
        ]

        try:
            
            response = chat_client.complete_chat(messages=messages)
            print(f"Asistan: {response.choices[0].message.content}\n")
        except Exception as e:
            print(f"Asistan: [Sistem Uyarısı] İşlem sırasında bir hata oluştu. (Detay: {e})\n")


if __name__ == "__main__":
    main()

