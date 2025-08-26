from typing import Optional
from pydantic import BaseModel, Field

class VideoStreamRequest(BaseModel):
    video_path: str = Field(..., description="Path to the input video file")
