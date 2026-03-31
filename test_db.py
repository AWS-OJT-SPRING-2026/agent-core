import psycopg2

try:
    conn = psycopg2.connect(
        host="localhost",
        database="EDU_CARE",
        user="postgres",
        password="123456"
    )
    print("Connected successfully!")
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM chunks")
    print("Chunks count:", cur.fetchone())
except Exception as e:
    print("Error:", str(e))
