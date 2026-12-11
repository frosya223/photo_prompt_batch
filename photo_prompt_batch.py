import base64
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# Загружаем настройки из .env рядом со скриптом.
SCRIPT_DIR = Path(__file__).resolve().parent
load_dotenv(SCRIPT_DIR / ".env")

# ================= НАСТРОЙКИ =================
IMAGE_DIR = Path(os.getenv("IMAGE_DIR", str(SCRIPT_DIR / "images"))).expanduser()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b").strip()
GROQ_BASE_URL = os.getenv(
    "GROQ_BASE_URL",
    "https://api.groq.com/openai/v1",
).strip()

# Ищет изображения также во вложенных папках, если RECURSIVE=true.
RECURSIVE = os.getenv("RECURSIVE", "true").strip().lower() in {
    "1", "true", "yes", "y"
}

MAX_TOKENS = 8192
TEMPERATURE = 0.7

# Повторы при пустом или обрезанном ответе.
EMPTY_RESPONSE_RETRIES = 2
EMPTY_RESPONSE_DELAY_SEC = 5
TRUNCATED_RETRIES = 1
TRUNCATED_DELAY_SEC = 5

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}

# MIME-типы заданы явно: mimetypes.guess_type() не знает .webp
# на Python 3.10-3.12 и может вернуть пустую строку на Windows.
MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
}

# Лимит Groq: запрос с изображением до 20 МБ, Base64 добавляет ~33% размера.
MAX_IMAGE_BYTES = 14 * 1024 * 1024
# =============================================

PROMPT_TEXT = """Ты — эксперт по промпт-инжинирингу для нейросетей. Твоя задача — проанализировать прикрепленное изображение и составить на его основе идеальный промпт для редактирования в Gemini (Nano Banana).
Главное условие: в промпте для Gemini обязательно укажи, что человека (модель) нужно загрузить из референсного фото, чтобы сохранить его внешность (лицо, фигуру, одежду) без изменений. Модель не должна генерироваться с нуля.
Проанализируй фото:
Субъект: кто/что на фото, примерный возраст, стиль одежды и поза (не делай необоснованных выводов).
Окружение: фон, освещение, время суток, атмосфера.
Стиль: фотография, рисунок, 3D, винтаж и т.д.
Что можно улучшить или изменить, сохранив реалистичность и целостность изображения.
Формат ответа:
Выдай только готовый промпт для Gemini на английском языке. Он должен быть подробным, но лаконичным. Начни с четкого указания: "Use the person from the reference image...". Опиши сцену, стиль, освещение и детали. В конце добавь параметры соотношения сторон (например, --ar 16:9 или --ar 1:1), если это уместно.
Не пиши пояснений — только готовый промпт."""


def encode_image(image_path: Path) -> str:
    """Читает изображение и возвращает его содержимое в Base64."""
    with image_path.open("rb") as image_file:
        return base64.b64encode(image_file.read()).decode("ascii")


def get_image_mime_type(image_path: Path) -> str:
    """Определяет MIME-тип изображения по расширению."""
    return MIME_TYPES[image_path.suffix.lower()]


def extract_text(message) -> str:
    """Берёт только финальный ответ модели. reasoning — ход мыслей, не промпт."""
    content = getattr(message, "content", None)
    return content.strip() if isinstance(content, str) else ""


def clean_result(text: str) -> str:
    """Убирает Markdown-обёртки из ответа модели."""
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def request_once(client: OpenAI, image_path: Path) -> tuple[str, str | None]:
    """Отправляет одно изображение в Groq и возвращает текст и finish_reason."""
    size_bytes = image_path.stat().st_size
    if size_bytes > MAX_IMAGE_BYTES:
        raise ValueError(
            f"файл слишком большой ({size_bytes / 1024 / 1024:.1f} МБ). "
            f"Лимит запроса Groq — 20 МБ с учётом Base64, уменьшите изображение."
        )

    mime_type = get_image_mime_type(image_path)
    encoded_image = encode_image(image_path)

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT_TEXT},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{encoded_image}"
                        },
                    },
                ],
            }
        ],
        max_completion_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        reasoning_effort="none",
        reasoning_format="hidden",
    )

    if not response.choices:
        raise ValueError("API вернул пустой список вариантов ответа.")

    choice = response.choices[0]
    return clean_result(extract_text(choice.message)), choice.finish_reason


def request_one(client: OpenAI, image_path: Path) -> str:
    """Запрашивает промпт с повторами при пустом или обрезанном ответе."""
    empty_attempts = 0
    truncated_attempts = 0

    while True:
        text, finish_reason = request_once(client, image_path)

        if not text:
            if finish_reason == "length":
                raise ValueError(
                    f"Ответ не содержит текста: модель достигла лимита "
                    f"{MAX_TOKENS} токенов. Увеличьте MAX_TOKENS (до 16384)."
                )
            if empty_attempts >= EMPTY_RESPONSE_RETRIES:
                raise ValueError(
                    f"Модель вернула пустой ответ после "
                    f"{EMPTY_RESPONSE_RETRIES + 1} попыток "
                    f"(finish_reason={finish_reason})."
                )
            empty_attempts += 1
            wait_seconds = EMPTY_RESPONSE_DELAY_SEC * empty_attempts
            print(
                f"[ИНФО] {image_path.name}: пустой ответ. "
                f"Повтор {empty_attempts}/{EMPTY_RESPONSE_RETRIES} "
                f"через {wait_seconds} сек."
            )
            time.sleep(wait_seconds)
            continue

        if finish_reason == "length":
            if truncated_attempts >= TRUNCATED_RETRIES:
                print(
                    f"[ВНИМАНИЕ] {image_path.name}: ответ обрезан даже после "
                    f"повтора. Сохраняем фрагмент с пометкой в начале файла."
                )
                warning = (
                    "[ВНИМАНИЕ: ответ модели обрезан из-за лимита токенов; "
                    "текст может быть неполным]\n\n"
                )
                return warning + text
            truncated_attempts += 1
            print(
                f"[ИНФО] {image_path.name}: ответ обрезан. "
                f"Повтор {truncated_attempts}/{TRUNCATED_RETRIES} "
                f"через {TRUNCATED_DELAY_SEC} сек."
            )
            time.sleep(TRUNCATED_DELAY_SEC)
            continue

        return text


def find_images(image_dir: Path) -> list[Path]:
    """Находит изображения в выбранной папке и, опционально, во вложенных."""
    iterator = image_dir.rglob("*") if RECURSIVE else image_dir.iterdir()
    return sorted(
        (
            path
            for path in iterator
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=lambda path: (str(path).casefold(), str(path)),
    )


def main() -> None:
    if not GROQ_API_KEY:
        print("[ОШИБКА] Не задан GROQ_API_KEY. Добавьте ключ в файл .env.")
        return

    if not GROQ_MODEL:
        print(
            "[ОШИБКА] Не задан GROQ_MODEL. Укажите название доступной "
            "модели с поддержкой изображений в файле .env."
        )
        return

    if not IMAGE_DIR.is_dir():
        print(f"[ОШИБКА] Папка с изображениями не найдена: {IMAGE_DIR}")
        print("Создайте её или задайте правильный путь в IMAGE_DIR в файле .env.")
        return

    images = find_images(IMAGE_DIR)
    if not images:
        print(f"[ИНФО] В папке не найдено изображений: {IMAGE_DIR}")
        return

    print(f"[ИНФО] Найдено изображений: {len(images)}")
    print(f"[ИНФО] Модель: {GROQ_MODEL}")
    print(f"[ИНФО] Рекурсивный поиск: {'включён' if RECURSIVE else 'выключен'}")

    client = OpenAI(
        api_key=GROQ_API_KEY,
        base_url=GROQ_BASE_URL,
        timeout=120.0,
        max_retries=2,
    )

    success_count = 0
    error_count = 0

    for number, image_path in enumerate(images, start=1):
        # Текстовый файл получает то же имя, что и исходное изображение.
        output_path = image_path.with_suffix(".txt")
        print(f"\n[{number}/{len(images)}] Обработка: {image_path}")
        try:
            result = request_one(client, image_path)
            output_path.write_text(result + "\n", encoding="utf-8")
            success_count += 1
            print(f"[УСПЕХ] Сохранено: {output_path}")
        except Exception as error:
            error_count += 1
            print(f"[ОШИБКА] {image_path.name}: {error}")

    print("\n[ИНФО] Обработка завершена.")
    print(f"[ИТОГ] Успешно: {success_count}; ошибок: {error_count}.")


if __name__ == "__main__":
    main()
