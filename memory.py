"""
Управление памятью диалогов пользователей.
Хранит историю сообщений и выбранные режимы для каждого чата.
"""
import json
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
from config import MEMORY_FILE, MAX_MESSAGES_IN_CONTEXT


class MemoryManager:
    """Класс для управления памятью диалогов."""
    
    def __init__(self, memory_file: Path = MEMORY_FILE):
        """
        Инициализация менеджера памяти.
        
        Args:
            memory_file: Путь к JSON-файлу для хранения памяти
        """
        self.memory_file = memory_file
        self.memory: Dict[str, Dict] = {}
        self.load_memory()
    
    def load_memory(self) -> None:
        """Загружает память из JSON-файла."""
        if self.memory_file.exists():
            try:
                with open(self.memory_file, "r", encoding="utf-8") as f:
                    self.memory = json.load(f)
            except (json.JSONDecodeError, IOError) as e:
                print(f"Ошибка при загрузке памяти: {e}")
                self.memory = {}
        else:
            self.memory = {}
    
    def save_memory(self) -> None:
        """Сохраняет память в JSON-файл."""
        try:
            with open(self.memory_file, "w", encoding="utf-8") as f:
                json.dump(self.memory, f, ensure_ascii=False, indent=2)
        except IOError as e:
            print(f"Ошибка при сохранении памяти: {e}")
    
    def get_chat_id_str(self, chat_id: int) -> str:
        """Преобразует chat_id в строку для использования как ключ."""
        return str(chat_id)
    
    def get_user_memory(self, chat_id: int) -> Dict:
        """
        Получает память пользователя по chat_id.
        
        Args:
            chat_id: ID чата пользователя
            
        Returns:
            Словарь с данными пользователя (mode, messages)
        """
        chat_id_str = self.get_chat_id_str(chat_id)
        if chat_id_str not in self.memory:
            self.memory[chat_id_str] = {
                "mode": None,
                "messages": []
            }
        return self.memory[chat_id_str]
    
    def add_message(self, chat_id: int, role: str, content: str) -> None:
        """
        Добавляет сообщение в историю диалога.
        
        Args:
            chat_id: ID чата пользователя
            role: Роль отправителя ("user" или "assistant")
            content: Текст сообщения
        """
        user_memory = self.get_user_memory(chat_id)
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        }
        user_memory["messages"].append(message)
        
        # Ограничиваем количество сообщений в памяти
        if len(user_memory["messages"]) > MAX_MESSAGES_IN_CONTEXT * 2:
            # Оставляем только последние N*2 сообщений (N пар user-assistant)
            user_memory["messages"] = user_memory["messages"][-MAX_MESSAGES_IN_CONTEXT * 2:]
        
        self.save_memory()
    
    def get_context_messages(self, chat_id: int) -> List[Dict[str, str]]:
        """
        Получает последние N сообщений для контекста.
        
        Args:
            chat_id: ID чата пользователя
            
        Returns:
            Список сообщений в формате для OpenAI API
        """
        user_memory = self.get_user_memory(chat_id)
        messages = user_memory["messages"]
        
        # Берем последние N*2 сообщений (N пар user-assistant)
        recent_messages = messages[-MAX_MESSAGES_IN_CONTEXT * 2:]
        
        # Преобразуем в формат для OpenAI (только role и content)
        context = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in recent_messages
        ]
        
        return context
    
    def set_mode(self, chat_id: int, mode: str) -> None:
        """
        Устанавливает режим (промпт) для пользователя.
        
        Args:
            chat_id: ID чата пользователя
            mode: Имя режима из prompts.json
        """
        user_memory = self.get_user_memory(chat_id)
        user_memory["mode"] = mode
        self.save_memory()
    
    def get_mode(self, chat_id: int) -> Optional[str]:
        """
        Получает текущий режим пользователя.
        
        Args:
            chat_id: ID чата пользователя
            
        Returns:
            Имя режима или None
        """
        user_memory = self.get_user_memory(chat_id)
        return user_memory.get("mode")
    
    def reset_memory(self, chat_id: int) -> None:
        """
        Очищает память диалога для пользователя.
        
        Args:
            chat_id: ID чата пользователя
        """
        chat_id_str = self.get_chat_id_str(chat_id)
        if chat_id_str in self.memory:
            # Сохраняем режим, но очищаем сообщения
            self.memory[chat_id_str]["messages"] = []
            self.save_memory()
