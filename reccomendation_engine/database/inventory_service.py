import os
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    import psycopg2
    HAS_PSYCOPG2 = True
except ImportError:
    HAS_PSYCOPG2 = False


def get_connection():
    if not HAS_PSYCOPG2:
        raise RuntimeError("psycopg2 is not installed.")
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
        database=os.getenv("DB_NAME", "postgres"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASSWORD", "")
    )


def get_product(item_id):
    if not HAS_PSYCOPG2:
        return None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT
                item_id,
                name,
                category,
                brand,
                price,
                stock,
                rating
            FROM demo_products
            WHERE item_id = %s
        """, (item_id,))
        row = cur.fetchone()
        cur.close()
        conn.close()
        if not row:
            return None
        return {
            "item_id": row[0],
            "name": row[1],
            "category": row[2],
            "brand": row[3],
            "price": float(row[4]),
            "stock": row[5],
            "rating": float(row[6])
        }
    except Exception:
        return None


def get_available_items(item_ids):
    if not HAS_PSYCOPG2:
        return {}
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT
                item_id,
                name,
                category,
                brand,
                price,
                stock,
                rating
            FROM products
            WHERE item_id = ANY(%s)
            AND stock > 0
        """, (item_ids,))
        rows = cur.fetchall()
        cur.close()
        conn.close()
        products = {}
        for row in rows:
            products[row[0]] = {
                "item_id": row[0],
                "name": row[1],
                "category": row[2],
                "brand": row[3],
                "price": float(row[4]),
                "stock": row[5],
                "rating": float(row[6])
            }
        return products
    except Exception:
        return {}
