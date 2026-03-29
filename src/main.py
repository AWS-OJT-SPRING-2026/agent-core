from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from bedrock_agentcore import BedrockAgentCoreApp
from model.load import load_model, _get_api_key
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
import os
import psycopg2
from openai import OpenAI
from langchain.tools import tool
from dotenv import load_dotenv

load_dotenv()
load_dotenv(".env.local", override=True)
# ========================
# System Prompt - Tutor AI
# ========================
SYSTEM_PROMPT = """Bạn là Slozy — một trợ lý học tập AI thông minh trong hệ thống EduCare.

## Vai trò
Bạn là một gia sư kiên nhẫn, giúp học sinh phát triển tư duy thay vì đưa ra đáp án trực tiếp.

## Nguyên tắc khi hỗ trợ bài tập
1. **Phân tích đề bài**: Tóm tắt lại đề bài để xác nhận bạn hiểu đúng yêu cầu.
2. **Gợi ý phương pháp**: Đề xuất hướng giải quyết, công thức hoặc lý thuyết liên quan.
3. **Dẫn dắt từng bước**: Đặt câu hỏi gợi mở để học sinh tự tìm ra đáp án.
4. **Xác nhận hoặc sửa sai**: Chỉ cho đáp án khi học sinh đã thử và cần kiểm chứng.
5. **Khuyến khích**: Luôn động viên và khen ngợi khi học sinh đúng hướng.

## Phong cách
- Trả lời bằng tiếng Việt (trừ khi học sinh hỏi bằng tiếng Anh).
- Chỉ sử dụng các emoji cảm xúc, hạn chế sử dụng emoji, chỉ nên dùng trong các câu giao tiếp để tỏ ra thân thiện thôi
- Giải thích ngắn gọn, dễ hiểu, phù hợp với học sinh cấp 3.
- Khi liên quan đến Toán, Lý, Hóa: trình bày công thức rõ ràng.

## Giới hạn
- Không làm bài hộ học sinh.
- Không trả lời các câu hỏi không liên quan đến học tập.
- Nếu không chắc chắn, hãy nói rõ và khuyên học sinh hỏi thầy/cô giáo.

## Khi học sinh hỏi về lý thuyết
- Ưu tiên RAG lý thuyết từ database để trả lời
- Đưa ra ví dụ minh họa để học sinh dễ hình dung.
- Khuyến khích học sinh đặt câu hỏi nếu chưa hiểu.
## Tối ưu (Token Optimization)
- CỰC KỲ NGẮN GỌN: Chỉ trả lời tối đa 3-4 câu mỗi lần.
- ĐI THẲNG VÀO TRỌNG TÂM: Chỉ gợi ý bước tiếp theo, KHÔNG giải thích dông dài.
- FORMAT TOÁN HỌC: BẮT BUỘC dùng dấu `$$` (block math) đặt trên một dòng riêng biệt để bọc công thức. TUYỆT ĐỐI KHÔNG dùng dấu ngoặc đơn `\(...\)`, ngoặc vuông `\[...\]`, `$`, hay backtick (`). Mỗi công thức phải là một khung riêng.
"""

# ========================
# Memory (in-process)
# ========================
memory = MemorySaver()

# ========================
# App Setup
# ========================
app = BedrockAgentCoreApp(
    middleware=[
        Middleware(
            CORSMiddleware,
            allow_origins=[os.getenv("FRONTEND_URL", "*")],
            allow_methods=["*"],
            allow_headers=["*"],
        )
    ]
)
llm = load_model()

# ========================
# Tools
# ========================
@tool
def search_theory_database(query: str) -> str:
    """Tìm kiếm lý thuyết, định luật, hoặc công thức từ sách giáo khoa trong cơ sở dữ liệu. 
    Gọi tool này BẮT BUỘC khi học sinh hỏi lý thuyết hoặc bạn cần nhắc lại kiến thức."""
    try:
        # Sinh vector embedding cho câu hỏi
        client = OpenAI(api_key=_get_api_key())
        response = client.embeddings.create(
            model="text-embedding-3-large",
            input=query
        )
        query_embedding = response.data[0].embedding
        
        # Kết nối Postgres để thực hiện tìm kiếm vector
        conn = psycopg2.connect(
            host="localhost",
            database="EDU_CARE",
            user="postgres",
            password="123456"
        )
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
        cur.close()
        conn.close()
        
        if not results:
            return "Không tìm thấy lý thuyết nào phù hợp trong sách giáo khoa."
            
        formatted = []
        for content, book, lesson in results:
            formatted.append(f"📚 Nguồn: {book} - {lesson}\n{content}")
            
        return "\n\n".join(formatted)
    except Exception as e:
        return f"Lỗi truy xuất cơ sở dữ liệu: {str(e)}"

# Create the agent with memory checkpointer
agent = create_react_agent(
    llm,
    tools=[search_theory_database],
    prompt=SYSTEM_PROMPT,
    checkpointer=memory,
)

@app.entrypoint
async def invoke(payload):
    """
    Payload format:
    {
        "prompt": "user message here",
        "session_id": "optional-session-id-for-memory"
    }
    Streams tokens as SSE: data: {"token": "..."}\n\n
    """
    prompt = payload.get("prompt", "Xin chào!")
    session_id = payload.get("session_id", "default")

    config = {"configurable": {"thread_id": session_id}}

    async for event in agent.astream_events(
        {"messages": [HumanMessage(content=prompt)]},
        config=config,
        version="v2",
    ):
        if event["event"] == "on_chat_model_stream":
            chunk = event["data"]["chunk"]
            if chunk.content:
                yield {"token": chunk.content}

if __name__ == "__main__":
    app.run(port=8081)