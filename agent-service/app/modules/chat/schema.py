from uuid import UUID
from typing import Any

from pydantic import Field, BaseModel

class ChatRequest(BaseModel):
    """基础对话请求"""

    thread_id: UUID
    message: str | None = Field(default=None, min_length=1)
    decision: dict[str, Any] | None = None