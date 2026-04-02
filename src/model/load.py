import os
from langchain_openai import ChatOpenAI
from bedrock_agentcore.identity.auth import requires_api_key
from dotenv import load_dotenv

@requires_api_key(provider_name=os.getenv("BEDROCK_AGENTCORE_MODEL_PROVIDER_API_KEY_NAME", ""))
def _identity_api_key_provider(api_key: str) -> str:
    """Nhận API key từ AgentCore Identity Service (dùng trên cloud)"""
    return api_key

def _get_api_key() -> str:
    """
    Lấy API key:
    - Cloud: Từ AgentCore Identity Service (bảo mật, mã hóa)
    - Local: Từ file .env.local
    """
    if os.getenv("LOCAL_DEV") == "1":
        load_dotenv(".env.local", override=True)
        return os.getenv("OPENAI_API_KEY")
    else:
        try:
            return _identity_api_key_provider()
        except Exception:
            # Fallback: đọc từ env var (inject bởi agentcore deploy)
            load_dotenv(".env.local", override=True)
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("Missing OPENAI_API_KEY: Identity Service failed and no env var found")
            return api_key

MODEL_ID = "gpt-5.1"

def load_model() -> ChatOpenAI:
    """
    Get authenticated OpenAI model client.
    Uses AgentCore Identity for API key management in deployed environments,
    and falls back to .env file for local development.
    """
    return ChatOpenAI(
        model=MODEL_ID,
        api_key=_get_api_key(),
        max_tokens=400,
        temperature=0.3
    )