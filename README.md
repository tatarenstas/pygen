# pygen

Невеликий рушій для пайплайнів генерації зображень. Пайплайн — це граф: ноди і зв'язки між їхніми портами, у тому форматі, який зберігає візуальний редактор нод. Є нода-форма для користувача, покращення промпта через LLM, img2img, inpainting за маскою, retry з backoff, таймаути та лог кожного запуску з вартістю.

![img2img: вхід → дві варіації](examples/preview_img2img.png)

*img2img: вхід → дві варіації (офлайн-провайдер, без ключів).*

![inpainting: вхід → маска → результат](examples/preview_inpaint.png)

*inpainting: вхід → маска → результат.*

## Навіщо цей проєкт

На роботі (ML Engineer, 7Devs) я розвиваю production-рушій генерації зображень, у якому пайплайни збираються з нод у візуальному редакторі. Той код комерційний, тому тут моя **власна спрощена реалізація тих самих ідей, написана з нуля**. Коду, промптів і даних компанії в репозиторії немає.

Що з робочого досвіду перенесено як ідеї:

- **граф замість скрипта** — новий сценарій це новий JSON з редактора, а не новий код;
- **зв'язки між портами** — один вихід може йти в кілька нод (зображення йде і в модель, і в LLM як референс), а деякі входи збирають кілька зв'язків у список;
- **нода-форма** — описує поля для користувача (тип, значення за замовчуванням, межі) і перевіряє введене до того, як почнуться платні виклики;
- **покращення промпта через LLM** — коротке або порожнє побажання користувача перетворюється на промпт у потрібному стилі; без тексту LLM описує референс-зображення;
- **кілька провайдерів за одним інтерфейсом** — модель можна замінити, не чіпаючи граф;
- **підготовка до моделі** — моделі приймають лише кілька роздільностей, тому вхід обрізається або розширюється назовні, а результат повертається в розмір оригіналу;
- **надійність** — retry лише для тимчасових помилок (rate limit, 5xx, таймаут); помилки в даних не повторюються, щоб не платити за марні виклики;
- **лог і вартість** — по кожній ноді видно час, кількість повторів і ціну.

## Формат графа

```json
{
  "nodes": [
    {"id": "input",   "type": "input",          "params": {"fields": {"image": {"type": "image", "required": true}, "prompt": {"type": "string"}}}},
    {"id": "enhance", "type": "enhance_prompt", "params": {"provider": "openai", "system_prompt": "... {{prompt}}"}},
    {"id": "model",   "type": "img2img",        "params": {"provider": "openai"}, "retries": 3, "timeout": 180},
    {"id": "out",     "type": "output",         "params": {"keep_same_size": true}}
  ],
  "edges": [
    {"source": "input",   "sourceHandle": "image",  "target": "model",   "targetHandle": "image"},
    {"source": "input",   "sourceHandle": "image",  "target": "enhance", "targetHandle": "reference_images"},
    {"source": "input",   "sourceHandle": "prompt", "target": "enhance", "targetHandle": "prompt"},
    {"source": "enhance", "sourceHandle": "prompt", "target": "model",   "targetHandle": "prompt"},
    {"source": "model",   "sourceHandle": "images", "target": "out",     "targetHandle": "outputs"}
  ]
}
```

Перед запуском граф перевіряється: чи існують ноди й порти, чи немає циклів, чи підключені обов'язкові входи, чи не отримує вхід кілька зв'язків там, де очікується один. Поля редактора на кшталт `position` ігноруються.

## Як розглядати (5–10 хвилин)

1. [`graphs/img2img_demo.json`](graphs/img2img_demo.json) — як виглядає пайплайн.
2. [`pygen/graph.py`](pygen/graph.py) — формат, перевірки, топологічне сортування.
3. [`pygen/executor.py`](pygen/executor.py) — передача значень по зв'язках, зупинка на першій помилці.
4. [`pygen/nodes/__init__.py`](pygen/nodes/__init__.py) — реєстр нод і опис портів.
5. [`pygen/nodes/prompt.py`](pygen/nodes/prompt.py) і [`pygen/providers/llm.py`](pygen/providers/llm.py) — покращення промпта.
6. [`pygen/reliability.py`](pygen/reliability.py) — retry з backoff і jitter, таймаути.
7. [`tests/`](tests) — 45 тестів: формат графа, порти, ноди, retry, наскрізні запуски.

## Запуск

```bash
pip install -e ".[dev]"
python -m pygen run graphs/img2img_demo.json --set prompt="a brick wall with a red ball"
python -m pygen run graphs/inpaint_demo.json
pytest
```

`--set` заповнює поля ноди `input`, як користувач заповнює форму. Приклад виводу:

```
out: out/img2img_1.png, out/img2img_2.png
input    input              ok          12 ms
fit      resize_to_allowed  ok           2 ms
enhance  enhance_prompt     ok           0 ms
model    img2img            ok         497 ms
out      output             ok          85 ms
total 595 ms · cost $0.000
```

З моделями OpenAI (LLM для промпта і модель редагування зображень):

```bash
pip install -e ".[openai]"
export OPENAI_API_KEY=...
python -m pygen run graphs/img2img_openai.json --set prompt="a cozy cafe"
```

## Ноди

| Нода | Входи → виходи | Що робить |
|---|---|---|
| `input` | → поля форми | перевіряє значення користувача: тип, межі, обов'язковість, значення за замовчуванням |
| `enhance_prompt` | prompt?, reference_images* → prompt | LLM пише промпт за системним промптом з `{{prompt}}`; без тексту — за зображенням |
| `img2img` | image, prompt?, strength?, num_images?, seed? → images | варіації зображення обраним провайдером |
| `resize_to_allowed` | image → image | найближча дозволена роздільність: `crop` або `pad` (розширення назовні) |
| `make_mask` | image → mask | прямокутник, еліпс або за кольором; розширення і розмиття краю |
| `inpaint` | image, mask, prompt? → image | перемальовує маску; порожня маска — без виклику моделі |
| `composite` | base, overlay, mask → image | накладає результат тільки в межах маски |
| `output` | outputs*, reference? → paths | збирає всі зображення, за потреби повертає розмір оригіналу, зберігає PNG |

`?` — необов'язковий вхід, `*` — приймає кілька зв'язків. Нова нода — це функція з декоратором `@node("name", inputs=[...], outputs=[...])`.

## Обмеження і що далі

- **Офлайн-провайдер OpenCV — заглушка, а не генерація.** Inpainting лише розтягує сусідні пікселі (видно пляму замість цегли), img2img — стилізація фільтром. Він потрібен, щоб пайплайн запускався в тестах і без ключів. Для реальних результатів — провайдер OpenAI.
- Модель редагування OpenAI не має параметрів `strength` і `seed`; вони потрібні дифузійним моделям (наприклад, Flux img2img), і інтерфейс їх уже передає.
- Ноди виконуються послідовно. Незалежні гілки можна запускати паралельно.
- Немає кешу: повторний запуск знову викликає модель. Далі — кеш за хешем входів і параметрів ноди.
- Немає автоматичної оцінки якості. Далі — набір еталонних кейсів і метрики (наприклад, SSIM/LPIPS поза маскою, CLIP-схожість з промптом).
