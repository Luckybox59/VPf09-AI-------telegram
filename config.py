"""
Конфигурация бота и настройки OpenAI через GPTunnel.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Загружаем переменные окружения из .env файла
load_dotenv()

# Путь к корневой директории проекта
BASE_DIR = Path(__file__).parent

# Настройки Telegram бота
BOT_TOKEN = os.getenv("BOT_TOKEN", "")
if not BOT_TOKEN:
    raise ValueError("BOT_TOKEN не установлен! Создайте файл .env и добавьте BOT_TOKEN=ваш_токен")

# Настройки GPTunnel (OpenAI API)
GPTUNNEL_API_KEY = os.getenv("GPTUNNEL_API_KEY", "")
GPTUNNEL_BASE_URL = "https://gptunnel.ru/v1/"

if not GPTUNNEL_API_KEY:
    raise ValueError("GPTUNNEL_API_KEY не установлен! Создайте файл .env и добавьте GPTUNNEL_API_KEY=ваш_ключ")

# Модель OpenAI
OPENAI_MODEL = "gpt-5-mini"  # Модель через GPTunnel (можно изменить на gpt-4o-mini, если gpt-5-mini недоступна)

# Параметры OpenAI
OPENAI_TEMPERATURE = 0.7
OPENAI_MAX_TOKENS = 2000

# Цены на токены для разных моделей (рублей за 1k токенов)
# Формат: {модель: {"input": цена_за_1k_токенов_ввода, "output": цена_за_1k_токенов_вывода}}
TOKEN_PRICES = {
    "gpt-4o-mini": {
        "input": 0.15,   # руб/1k tokens
        "output": 0.60   # руб/1k tokens
    },
    "gpt-5-mini": {
        "input": 0.07,   # руб/1k tokens (примерная цена, уточните на gptunnel.ru)
        "output": 0.60   # руб/1k tokens
    },
    "gpt-4o": {
        "input": 2.50,   # руб/1k tokens
        "output": 10.00  # руб/1k tokens
    },
    "gpt-4-turbo": {
        "input": 10.00,  # руб/1k tokens
        "output": 30.00  # руб/1k tokens
    },
    "gpt-3.5-turbo": {
        "input": 0.10,   # руб/1k tokens
        "output": 0.30   # руб/1k tokens
    }
}

# Настройки памяти диалога
MEMORY_FILE = BASE_DIR / "memory.json"
MAX_MESSAGES_IN_CONTEXT = 10  # Количество последних сообщений для контекста

# Файл с промптами
PROMPTS_FILE = BASE_DIR / "prompts.json"
