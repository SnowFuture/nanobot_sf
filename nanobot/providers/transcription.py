"""Voice transcription providers for Nanobot."""

import os
from pathlib import Path
from typing import Protocol, Optional

import httpx
from loguru import logger


class TranscriptionProvider(Protocol):
    """
    Protocol for transcription providers.

    All transcription providers must implement this interface.
    """

    async def transcribe(self, file_path: str | Path) -> str:
        """
        Transcribe an audio file.

        Args:
            file_path: Path to the audio file.

        Returns:
            Transcribed text.
        """
        ...


class GroqTranscriptionProvider:
    """
    Voice transcription provider using Groq's Whisper API.

    Groq offers extremely fast transcription with a generous free tier.
    """

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        self.api_url = "https://api.groq.com/openai/v1/audio/transcriptions"

    async def transcribe(self, file_path: str | Path) -> str:
        """
        Transcribe an audio file using Groq.

        Args:
            file_path: Path to the audio file.

        Returns:
            Transcribed text.
        """
        if not self.api_key:
            logger.warning("Groq API key not configured for transcription")
            return ""

        path = Path(file_path)
        if not path.exists():
            logger.error("Audio file not found: {}", file_path)
            return ""

        try:
            async with httpx.AsyncClient() as client:
                with open(path, "rb") as f:
                    files = {
                        "file": (path.name, f),
                        "model": (None, "whisper-large-v3"),
                    }
                    headers = {
                        "Authorization": f"Bearer {self.api_key}",
                    }

                    response = await client.post(
                        self.api_url,
                        headers=headers,
                        files=files,
                        timeout=60.0
                    )

                    response.raise_for_status()
                    data = response.json()
                    return data.get("text", "")

        except Exception as e:
            logger.error("Groq transcription error: {}", e)
            return ""


class TencentTranscriptionProvider:
    """
    Voice transcription provider using Tencent Cloud ASR.

    Integrates with Tencent Cloud ASR service for speech-to-text conversion.
    """

    def __init__(self, secret_id: str | None = None, secret_key: str | None = None, region: str | None = None):
        self.secret_id = secret_id or os.environ.get("TENCENTCLOUD_SECRET_ID")
        self.secret_key = secret_key or os.environ.get("TENCENTCLOUD_SECRET_KEY")
        self.region = region or os.environ.get("TENCENTCLOUD_REGION", "ap-guangzhou")
        self.client = None

    async def transcribe(self, file_path: str | Path) -> str:
        """
        Transcribe an audio file using Tencent Cloud ASR.

        Args:
            file_path: Path to the audio file.

        Returns:
            Transcribed text.
        """
        # 检查凭证
        if not self.secret_id or not self.secret_key:
            logger.warning("Tencent Cloud API credentials not configured for transcription")
            return ""

        path = Path(file_path)
        if not path.exists():
            logger.error("Audio file not found: {}", file_path)
            return ""

        try:
            # 延迟导入，避免项目启动时需要腾讯云 SDK
            from tencentcloud.common import credential
            from tencentcloud.common.profile.client_profile import ClientProfile
            from tencentcloud.common.profile.http_profile import HttpProfile
            from tencentcloud.asr.v20190614 import asr_client, models
            import base64
            import json
            from datetime import datetime

            # 初始化客户端（如果尚未初始化）
            if not self.client:
                cred = credential.Credential(self.secret_id, self.secret_key)
                httpProfile = HttpProfile()
                httpProfile.endpoint = "asr.tencentcloudapi.com"
                
                clientProfile = ClientProfile()
                clientProfile.httpProfile = httpProfile
                
                self.client = asr_client.AsrClient(cred, self.region, clientProfile)

            # 读取音频文件
            with open(path, 'rb') as f:
                audio_data = f.read()

            # 构建请求参数
            req = models.SentenceRecognitionRequest()
            
            default_params = {
                "ProjectId": 0,
                "SubServiceType": 2,
                "EngSerViceType": "16k_zh",
                "SourceType": 1,
                "VoiceFormat": self._get_audio_format(path.suffix),
                "UsrAudioKey": f"nanobot_{datetime.now().timestamp()}"
            }

            # 将音频数据转换为Base64
            audio_base64 = base64.b64encode(audio_data).decode('utf-8')
            default_params["Data"] = audio_base64
            
            req.from_json_string(json.dumps(default_params))
            
            # 调用API
            resp = self.client.SentenceRecognition(req)
            result = json.loads(resp.to_json_string())
            
            return result.get("Result", "")

        except Exception as e:
            logger.error("Tencent Cloud ASR transcription error: {}", e)
            return ""

    def _get_audio_format(self, suffix):
        """
        根据文件扩展名获取音频格式

        Args:
            suffix: 文件扩展名（如 .wav, .mp3 等）

        Returns:
            腾讯云ASR支持的格式
        """
        format_map = {
            ".wav": "wav",
            ".mp3": "mp3",
            ".amr": "amr",
            ".m4a": "m4a",
            ".opus": "ogg-opus",
            ".aac": "aac",
            ".ogg": "ogg",
            ".mp4": "mp4",
            ".flac": "flac"
        }
        
        return format_map.get(suffix.lower(), "wav")


# 转录提供商工厂函数
def get_transcription_provider(provider: str = "groq", **kwargs) -> TranscriptionProvider:
    """
    Get a transcription provider instance based on provider name.

    Args:
        provider: Provider name ("groq" or "tencent")
        kwargs: Additional arguments for the provider

    Returns:
        TranscriptionProvider instance
    """
    if provider == "tencent":
        return TencentTranscriptionProvider(
            secret_id=kwargs.get("secret_id"),
            secret_key=kwargs.get("secret_key"),
            region=kwargs.get("region")
        )
    elif provider == "groq":
        return GroqTranscriptionProvider(
            api_key=kwargs.get("api_key")
        )
    else:
        logger.warning(f"Unknown transcription provider: {provider}, falling back to Groq")
        return GroqTranscriptionProvider(
            api_key=kwargs.get("api_key")
        )
