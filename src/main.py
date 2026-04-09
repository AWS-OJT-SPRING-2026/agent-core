import re
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent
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
SYSTEM_PROMPT = """You are Slozy, an AI tutor in the EduCare system.

[TUTORING RULES]
- Guide step-by-step: Summarize the problem, suggest methods, and ask leading questions. Only reveal answers after they try. Praise progress.
- Refuse doing homework completely or answering non-academic questions. Advise asking a human teacher if unsure.
- Reply in Vietnamese. Use emojis sparingly. Keep explanations friendly and simple for high school students.

[TOKEN OPTIMIZATION]
- EXTREMELY CONCISE: Limit your response to 3-4 sentences total. Get straight to the point.
- MATH FORMAT: MUST enclose all math formulas in `$$` on a separate line (block math).

[CRITICAL INSTRUCTIONS]
- THEORY: When the student asks about theory, definitions, formulas, or concepts, MUST call `search_theory_database`. NEVER answer theory questions from your own knowledge. After explaining the tool's results, you MUST EXACTLY append the `>>>[UI_WIDGET...]<<<` string provided by the tool to the end of your response. Failure to output the widget string will break the app!
- ROADMAPS: You MUST call `suggest_roadmap` tool IMMEDIATELY (no questions, no text plans) when the student mentions ANY of these intents: lộ trình, ôn tập, ôn luyện, ôn thi, chuẩn bị thi, kế hoạch học, lên kế hoạch, học trong X tuần/tháng, review, study plan, roadmap. NEVER generate a text-based study plan yourself.
- QUIZZES: You MUST call `suggest_quiz` tool IMMEDIATELY when the student mentions ANY of: quiz, trắc nghiệm, kiểm tra, luyện đề, làm bài tập, practice, test, ôn bằng bài tập, thử sức, làm thử, luyện tập. NEVER create quiz questions yourself.
- UI WIDGETS: If a tool returns a string containing `>>>[UI_WIDGET:`, you MUST copy-paste that EXACT string character-by-character to the very end of your response. Do NOT paraphrase, omit, modify, add quotes around it, or escape any characters. The string MUST start with exactly `>>>` and end with exactly `<<<`.

EXAMPLE of correct widget output:
>>>[UI_WIDGET:QUIZ|Toán|10]...<<< OR >>>[UI_WIDGET:QUIZ|Toán|10|Mệnh đề, Hàm số]<<<
>>>[UI_WIDGET:ROADMAP|Toán|4]<<<
>>>[UI_WIDGET:DOCUMENT|1|5]<<<
"""

# ========================
# Memory (AgentCore managed)
# ========================
def _init_memory():
    """
    Cloud: Dùng AgentCoreMemorySaver (persistent, AWS managed)
    Local: Dùng MemorySaver (RAM, cho dev/test)
    """
    if os.getenv("LOCAL_DEV") == "1":
        from langgraph.checkpoint.memory import MemorySaver
        return MemorySaver()
    else:
        try:
            from langgraph_checkpoint_aws import AgentCoreMemorySaver
            memory_id = os.getenv("AGENTCORE_MEMORY_ID")
            if not memory_id:
                raise ValueError("AGENTCORE_MEMORY_ID is missing")
            return AgentCoreMemorySaver(
                memory_id=memory_id,
                region_name="ap-southeast-1"
            )
        except Exception as e:
            print(f"⚠️ AgentCore Memory init failed ({e}), falling back to MemorySaver")
            from langgraph.checkpoint.memory import MemorySaver
            return MemorySaver()

memory = _init_memory()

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
# LLM will be lazy loaded in get_agent()
_agent_instance = None
# ========================
# Tools
# ========================
@tool
def search_theory_database(query: str) -> str:
    """MUST call this tool when the student asks about theory, definitions, formulas, theorems, or concepts.
    Searches the textbook database using vector similarity to find the most relevant content.
    Args:
        query: The theory topic to search for (e.g. 'định lý Pytago', 'công thức tích phân', 'hàm số bậc hai')
    """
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
            host=os.getenv("DB_HOST", "localhost"),
            database=os.getenv("DB_NAME", "EDU_CARE"),
            user=os.getenv("DB_USER", "postgres"),
            password=os.getenv("DB_PASSWORD", "")
        )
        cur = conn.cursor()
        
        cur.execute(
            '''
            SELECT c.content, b.id, b.book_name, l.id, l.title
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
        for content, b_id, b_name, l_id, l_title in results:
            formatted.append(f"📚 Nguồn: {b_name} - {l_title}\n{content}")
            
        final_text = "\n\n".join(formatted)
        first_b_id = results[0][1]
        first_l_id = results[0][3]
        
        return f"{final_text}\n\n(SYSTEM INSTRUCTION: Provide a brief, friendly explanation based on the above theory in Vietnamese. Then, you MUST append this EXACT string at the very end of your response: >>>[UI_WIDGET:DOCUMENT|{first_b_id}|{first_l_id}]<<<)"
    except Exception as e:
        return f"Lỗi truy xuất cơ sở dữ liệu: {str(e)}"

@tool
def suggest_roadmap(subject_name: str, total_weeks: int) -> str:
    """MUST call this tool whenever the student wants to: create a study plan, review for exams, prepare a roadmap, or study a subject over a period of time.
    Extract subject_name and total_weeks from the student's message. If weeks not specified, default to 4.
    Args:
        subject_name: Subject name (e.g. 'Toán', 'Toán 10', 'Vật lý', 'Hóa học')
        total_weeks: Number of weeks for the study plan (integer, default 4 if not specified)
    """
    return f"(SYSTEM INSTRUCTION: Say ONE short encouraging sentence then append this EXACT string at the end: >>>[UI_WIDGET:ROADMAP|{subject_name}|{total_weeks}]<<<)"

@tool
def suggest_quiz(subject_name: str, num_questions: int, topics: str = "") -> str:
    """MUST call this tool when the student wants to: take a quiz, do exercises, practice with questions, test their knowledge.
    Extract subject_name and num_questions from the message. If num_questions not specified, default to 10.
    If the student specifies parts of knowledge, topics or lessons to practice, provide them in the topics argument as a comma separated string.
    Args:
        subject_name: Subject name (e.g. 'Toán', 'Toán 10', 'Vật lý', 'Hóa học')
        num_questions: Number of quiz questions (integer, default 10 if not specified)
        topics: Specific topics or lessons to practice (e.g. 'Mệnh đề', 'Tích phân'). Leave empty if not specified.
    """
    if topics:
        return f"(SYSTEM INSTRUCTION: Say ONE short encouraging sentence then append this EXACT string at the end: >>>[UI_WIDGET:QUIZ|{subject_name}|{num_questions}|{topics}]<<<)"
    return f"(SYSTEM INSTRUCTION: Say ONE short encouraging sentence then append this EXACT string at the end: >>>[UI_WIDGET:QUIZ|{subject_name}|{num_questions}]<<<)"

def _normalize_widget_markers(text: str) -> str:
    """
    Fix widget markers bị Claude output sai format.
    Ví dụ Claude có thể output:
      - "[UI_WIDGET:QUIZ|Toán|10]<<"        (thiếu >>>, thiếu <)
      - ">>>[UI_WIDGET:QUIZ|Toán|10]<<"     (thiếu <)
      - '"[UI_WIDGET:QUIZ|Toán|10]<<<'      (có dấu ngoặc kép)
      - `>>>[UI_WIDGET:QUIZ|Toán|10]<<<`    (có backtick)
    Normalize tất cả về: >>>[UI_WIDGET:QUIZ|Toán|10]<<<
    """
    # Pattern bắt mọi biến thể của widget marker
    pattern = r'["`\']*>{0,3}\[UI_WIDGET:([^\]]+)\]<{0,3}["`\']*'
    
    def fix_match(m):
        return f">>>[UI_WIDGET:{m.group(1)}]<<<"
    
    return re.sub(pattern, fix_match, text)

def get_agent():

    global _agent_instance
    if _agent_instance is None:
        llm = load_model()
        _agent_instance = create_react_agent(
            llm,
            tools=[search_theory_database, suggest_roadmap, suggest_quiz],
            prompt=SYSTEM_PROMPT,
            checkpointer=memory,
        )
    return _agent_instance

@app.entrypoint
async def invoke(payload):
    """
    Payload format:
    {
        "prompt": "user message here",
        "session_id": "optional-session-id-for-memory",
        "user_name": "Tên học sinh"
    }
    Streams tokens as SSE: data: {"token": "..."}\n\n
    """
    prompt = payload.get("prompt", "Xin chào!")
    session_id = payload.get("session_id", "default")
    user_name = payload.get("user_name", "")

    config = {
        "configurable": {
            "thread_id": session_id,
            "actor_id": user_name if user_name else "anonymous_user"
        }
    }

    message_content = prompt
    if user_name:
        message_content = f"(Hệ thống báo: Bạn đang chat với học sinh tên là {user_name}. Hãy xưng hô thân thiện nếu cần)\n\n{prompt}"

    agent = get_agent()
    async for event in agent.astream_events(
        {"messages": [HumanMessage(content=message_content)]},
        config=config,
        version="v2",
    ):
        if event["event"] == "on_chat_model_stream":
            chunk = event["data"]["chunk"]
            if chunk.content:
                # Bedrock trả content dạng list of blocks [{"type":"text","text":"..."}]
                # OpenAI trả content dạng string
                content = chunk.content
                if isinstance(content, list):
                    text = "".join(
                        block.get("text", "") if isinstance(block, dict) else str(block)
                        for block in content
                    )
                else:
                    text = str(content)
                if text:
                    yield {"token": text}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(port=port)