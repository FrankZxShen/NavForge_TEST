import os

# about habitat scene
from pyexpat import model
from re import M

INVALID_SCENE_ID = []

# about chatgpt api
openai_api_key = os.environ.get("NAVFORGE_VLM_API_KEY", "EMPTY")
openai_api_base = os.environ.get("NAVFORGE_VLM_BASE", "http://localhost:31512/v1")
MODEL_NAME = os.environ.get("NAVFORGE_VLM_MODEL", "qwen3vl2b")
