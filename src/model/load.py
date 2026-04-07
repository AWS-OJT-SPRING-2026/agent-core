import os
import boto3
from langchain_aws import ChatBedrockConverse
from dotenv import load_dotenv

# Giữ lại hàm này cho phần embedding (RAG search) vẫn dùng OpenAI
def _get_api_key() -> str:
    """
    Lấy OpenAI API key (chỉ dùng cho embedding, KHÔNG dùng cho LLM nữa):
    - Local: Từ file .env / .env.local
    - Cloud: Từ env var được inject bởi AgentCore
    """
    load_dotenv(".env.local", override=True)
    load_dotenv(".env", override=True)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY for embedding service")
    return api_key


# ========================
# Bedrock LLM Configuration
# ========================
MODEL_ID = "apac.anthropic.claude-sonnet-4-20250514-v1:0"


def _get_bedrock_client():
    """
    Get Bedrock Runtime client:
    - Cloud: Dùng IAM role từ AgentCore execution role (tự động)
    - Local: Dùng AWS credentials từ .env
    """
    if os.getenv("LOCAL_DEV") == "1":
        load_dotenv(".env.local", override=True)
        load_dotenv(".env", override=True)
        return boto3.client(
            "bedrock-runtime",
            region_name=os.getenv("AWS_REGION", "ap-southeast-1"),
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY"),
            aws_secret_access_key=os.getenv("AWS_SECRET_KEY"),
        )
    else:
        # Trên cloud, IAM role tự cung cấp credentials
        return boto3.client(
            "bedrock-runtime",
            region_name=os.getenv("AWS_REGION", "ap-southeast-1"),
        )


def load_model() -> ChatBedrockConverse:
    """
    Get authenticated Bedrock Claude model client.
    Sử dụng Claude Sonnet 4 trên AWS Bedrock thay cho OpenAI GPT.
    """
    return ChatBedrockConverse(
        client=_get_bedrock_client(),
        model_id=MODEL_ID,
        max_tokens=400,
        temperature=0.3,
    )