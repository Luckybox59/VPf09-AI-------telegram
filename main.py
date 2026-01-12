"""
Telegram-бот с поддержкой OpenAI через GPTunnel.
Основной файл с обработчиками команд и сообщений.
"""
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import Message, CallbackQuery, InlineKeyboardMarkup, InlineKeyboardButton
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from openai import AsyncOpenAI

from config import (
    BOT_TOKEN,
    GPTUNNEL_API_KEY,
    GPTUNNEL_BASE_URL,
    OPENAI_MODEL,
    OPENAI_TEMPERATURE,
    OPENAI_MAX_TOKENS,
    PROMPTS_FILE,
    TOKEN_PRICES
)
from memory import MemoryManager

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Инициализация бота и диспетчера
bot = Bot(token=BOT_TOKEN)
dp = Dispatcher(storage=MemoryStorage())

# Инициализация менеджера памяти
memory_manager = MemoryManager()

# Инициализация OpenAI клиента
openai_client = AsyncOpenAI(
    api_key=GPTUNNEL_API_KEY,
    base_url=GPTUNNEL_BASE_URL
)

# Загрузка промптов
prompts_data: Dict = {}


def load_prompts() -> None:
    """Загружает промпты из JSON-файла."""
    global prompts_data
    try:
        if PROMPTS_FILE.exists():
            with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
                prompts_data = json.load(f)
            logger.info(f"Загружено {len(prompts_data.get('prompts', {}))} промптов")
        else:
            logger.error(f"Файл {PROMPTS_FILE} не найден!")
            prompts_data = {
                "default_prompt": "assistant",
                "prompts": {}
            }
    except (json.JSONDecodeError, IOError) as e:
        logger.error(f"Ошибка при загрузке промптов: {e}")
        prompts_data = {
            "default_prompt": "assistant",
            "prompts": {}
        }


def get_system_prompt(chat_id: int) -> str:
    """
    Получает системный промпт для пользователя.
    
    Args:
        chat_id: ID чата пользователя
        
    Returns:
        Системный промпт
    """
    mode = memory_manager.get_mode(chat_id)
    if not mode:
        mode = prompts_data.get("default_prompt", "assistant")
        memory_manager.set_mode(chat_id, mode)
    
    prompts = prompts_data.get("prompts", {})
    if mode in prompts:
        return prompts[mode].get("system_prompt", "")
    
    # Если режим не найден, используем дефолтный
    default_mode = prompts_data.get("default_prompt", "assistant")
    if default_mode in prompts:
        return prompts[default_mode].get("system_prompt", "")
    
    return "Ты — полезный помощник."


async def call_openai(messages: list) -> Optional[Tuple[str, Dict]]:
    """
    Вызывает OpenAI API через GPTunnel.
    
    Args:
        messages: Список сообщений в формате OpenAI
        
    Returns:
        Кортеж (текст_ответа, информация_о_токенах) или None в случае ошибки.
        Информация о токенах: {"prompt_tokens": int, "completion_tokens": int, "total_tokens": int}
    """
    try:
        response = await openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages,
            temperature=OPENAI_TEMPERATURE,
            max_tokens=OPENAI_MAX_TOKENS
        )
        
        # Получаем информацию о токенах
        usage = response.usage
        token_info = {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens
        }
        
        return (response.choices[0].message.content, token_info)
    except Exception as e:
        logger.error(f"Ошибка при вызове OpenAI: {e}")
        return None


def calculate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> Dict[str, float]:
    """
    Вычисляет стоимость запроса в рублях.
    
    Args:
        model: Название модели
        prompt_tokens: Количество токенов в запросе
        completion_tokens: Количество токенов в ответе
        
    Returns:
        Словарь с информацией о стоимости: {"input_cost", "output_cost", "total_cost"}
    """
    # Получаем цены для модели, если не найдена - используем дефолтные
    prices = TOKEN_PRICES.get(model, TOKEN_PRICES.get("gpt-4o-mini", {"input": 0.15, "output": 0.60}))
    
    input_price_per_1k = prices["input"]
    output_price_per_1k = prices["output"]
    
    # Вычисляем стоимость
    input_cost = (prompt_tokens / 1000) * input_price_per_1k
    output_cost = (completion_tokens / 1000) * output_price_per_1k
    total_cost = input_cost + output_cost
    
    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": total_cost,
        "input_price_per_1k": input_price_per_1k,
        "output_price_per_1k": output_price_per_1k
    }


def format_cost_info(model: str, token_info: Dict, cost_info: Dict) -> str:
    """
    Форматирует детальную справку о стоимости токенов.
    
    Args:
        model: Название модели
        token_info: Информация о токенах
        cost_info: Информация о стоимости
        
    Returns:
        Отформатированная строка со справкой
    """
    prompt_tokens = token_info["prompt_tokens"]
    completion_tokens = token_info["completion_tokens"]
    total_tokens = token_info["total_tokens"]
    
    input_cost = cost_info["input_cost"]
    output_cost = cost_info["output_cost"]
    total_cost = cost_info["total_cost"]
    input_price = cost_info["input_price_per_1k"]
    output_price = cost_info["output_price_per_1k"]
    
    info = (
        f"💰 <b>Стоимость запроса</b>\n\n"
        f"📊 <b>Токены:</b>\n"
        f"  • Ввод (prompt): {prompt_tokens:,} токенов\n"
        f"  • Вывод (completion): {completion_tokens:,} токенов\n"
        f"  • Всего: {total_tokens:,} токенов\n\n"
        f"💵 <b>Стоимость (модель: {model}):</b>\n"
        f"  • Ввод: {input_cost:.4f} ₽ ({input_price:.2f} ₽/1k токенов)\n"
        f"  • Вывод: {output_cost:.4f} ₽ ({output_price:.2f} ₽/1k токенов)\n"
        f"  • <b>Итого: {total_cost:.4f} ₽</b>"
    )
    
    return info


# ==================== ОБРАБОТЧИКИ КОМАНД ====================

@dp.message(Command("start"))
async def cmd_start(message: Message):
    """Обработчик команды /start."""
    await message.answer(
        "👋 Привет! Я AI-бот с поддержкой OpenAI.\n\n"
        "Доступные команды:\n"
        "/mode - выбрать режим работы\n"
        "/reset - очистить память диалога\n"
        "/help - показать справку\n\n"
        "Просто напиши мне сообщение, и я отвечу!"
    )


@dp.message(Command("help"))
async def cmd_help(message: Message):
    """Обработчик команды /help."""
    await message.answer(
        "📖 Справка по командам:\n\n"
        "/mode - переключить режим работы бота\n"
        "   Позволяет выбрать один из доступных режимов (промптов)\n\n"
        "/reset - очистить историю диалога\n"
        "   Удаляет все сохраненные сообщения, но сохраняет выбранный режим\n\n"
        "/help - показать эту справку\n\n"
        "💡 Просто отправь мне любое сообщение, и я отвечу с учетом контекста диалога!"
    )


@dp.message(Command("mode"))
async def cmd_mode(message: Message):
    """Обработчик команды /mode - показывает список доступных режимов."""
    prompts = prompts_data.get("prompts", {})
    
    if not prompts:
        await message.answer("❌ Режимы не загружены. Проверьте файл prompts.json")
        return
    
    # Создаем клавиатуру с режимами
    keyboard_buttons = []
    current_mode = memory_manager.get_mode(message.chat.id)
    
    for mode_id, mode_data in prompts.items():
        name = mode_data.get("name", mode_id)
        description = mode_data.get("description", "")
        is_current = "✅ " if mode_id == current_mode else ""
        
        button_text = f"{is_current}{name}"
        keyboard_buttons.append([
            InlineKeyboardButton(
                text=button_text,
                callback_data=f"mode_{mode_id}"
            )
        ])
    
    keyboard = InlineKeyboardMarkup(inline_keyboard=keyboard_buttons)
    
    current_mode_name = "не выбран"
    if current_mode and current_mode in prompts:
        current_mode_name = prompts[current_mode].get("name", current_mode)
    
    await message.answer(
        f"🎯 Выберите режим работы:\n\n"
        f"Текущий режим: <b>{current_mode_name}</b>\n\n"
        f"Доступные режимы:",
        reply_markup=keyboard,
        parse_mode="HTML"
    )


@dp.callback_query(F.data.startswith("mode_"))
async def process_mode_selection(callback: CallbackQuery):
    """Обработчик выбора режима через inline-кнопку."""
    mode_id = callback.data.replace("mode_", "")
    prompts = prompts_data.get("prompts", {})
    
    if mode_id not in prompts:
        await callback.answer("❌ Режим не найден!", show_alert=True)
        return
    
    # Устанавливаем режим
    memory_manager.set_mode(callback.message.chat.id, mode_id)
    
    mode_data = prompts[mode_id]
    mode_name = mode_data.get("name", mode_id)
    mode_description = mode_data.get("description", "")
    
    await callback.message.edit_text(
        f"✅ Режим изменен на: <b>{mode_name}</b>\n\n"
        f"📝 {mode_description}\n\n"
        f"Теперь бот будет работать в этом режиме.",
        parse_mode="HTML"
    )
    await callback.answer(f"Режим изменен на: {mode_name}")


@dp.message(Command("reset"))
async def cmd_reset(message: Message):
    """Обработчик команды /reset - очищает память диалога."""
    memory_manager.reset_memory(message.chat.id)
    await message.answer(
        "🗑️ Память диалога очищена!\n\n"
        "История сообщений удалена, но выбранный режим сохранен."
    )


# ==================== ОБРАБОТЧИК ОБЫЧНЫХ СООБЩЕНИЙ ====================

@dp.message()
async def handle_message(message: Message):
    """Обработчик обычных текстовых сообщений."""
    chat_id = message.chat.id
    user_text = message.text
    
    if not user_text:
        await message.answer("Пожалуйста, отправьте текстовое сообщение.")
        return
    
    # Показываем индикатор печати
    await bot.send_chat_action(chat_id, "typing")
    
    # Добавляем сообщение пользователя в память
    memory_manager.add_message(chat_id, "user", user_text)
    
    # Получаем системный промпт
    system_prompt = get_system_prompt(chat_id)
    
    # Формируем список сообщений для OpenAI
    messages = [{"role": "system", "content": system_prompt}]
    
    # Добавляем контекст из памяти
    context_messages = memory_manager.get_context_messages(chat_id)
    messages.extend(context_messages)
    
    # Вызываем OpenAI
    response_result = await call_openai(messages)
    
    if response_result:
        response_text, token_info = response_result
        
        # Добавляем ответ ассистента в память
        memory_manager.add_message(chat_id, "assistant", response_text)
        
        # Отправляем ответ пользователю
        await message.answer(response_text)
        
        # Вычисляем стоимость
        cost_info = calculate_cost(OPENAI_MODEL, token_info["prompt_tokens"], token_info["completion_tokens"])
        
        # Форматируем и отправляем справку о стоимости
        cost_message = format_cost_info(OPENAI_MODEL, token_info, cost_info)
        await message.answer(cost_message, parse_mode="HTML")
    else:
        await message.answer(
            "❌ Произошла ошибка при обращении к OpenAI API.\n"
            "Пожалуйста, попробуйте позже или проверьте настройки."
        )


# ==================== ЗАПУСК БОТА ====================

async def main():
    """Основная функция запуска бота."""
    # Загружаем промпты
    load_prompts()
    
    logger.info("Бот запускается...")
    
    # Запускаем polling
    await dp.start_polling(bot)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
