import os
import psycopg2
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

try:
    print("Getting embedding...")
    response = client.embeddings.create(
        model="text-embedding-3-large",
        input="định luật ohm"
    )
    query_embedding = response.data[0].embedding
    print("Embedding done. Connecting to DB...")

    conn = psycopg2.connect(
        host="localhost",
        database="EDU_CARE",
        user="postgres",
        password="123456"
    )
    print("DB Connected. querying...")
    cur = conn.cursor()
    
    cur.execute(
        '''
        SELECT c.content, b.book_name, l.title
        FROM content_blocks c
        JOIN subsections s ON c.subsection_id = s.id
        JOIN sections sec ON s.section_id = sec.id
        JOIN lessons l ON sec.lesson_id = l.id
        JOIN chapters ch ON l.chapter_id = ch.id
        JOIN books b ON ch.book_id = b.id
        ORDER BY c.embedding <=> %s::vector
        LIMIT 2;
        ''',
        (query_embedding,)
    )
    results = cur.fetchall()
    print("Query results:", len(results))
    cur.close()
    conn.close()
except Exception as e:
    print("Error:", repr(e))
