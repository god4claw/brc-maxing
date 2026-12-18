[![BRS Maxing — из задания в рукописный PDF. Смотреть ролик о задаче по дискретному анализу](examples/cover.svg)](https://github.com/moti4k/brc-maxing/releases/download/v0.4.0/BRS-Maxing.mp4)

**Хочешь поднять БРС, а на домашку остался один вечер?** Пришли задание и пару строк своего почерка в Codex или Claude Code. Навык решит задачи, покажет первые листы и соберёт всю работу в PDF.

**[Скачать](https://github.com/moti4k/brc-maxing/archive/refs/heads/main.zip)**　·　[Запустить сайт](GUIDE.md#первый-запуск)　·　[Установить навык](GUIDE.md#codex-и-claude-code)　·　[Видео со звуком](https://github.com/moti4k/brc-maxing/releases/download/v0.4.0/BRS-Maxing.mp4)

**[Гоше · Установка Studio 5 и готовые сообщения для агента](GEORG.md)**

**Mac с чипом M** · [Установить навык одной командой](GUIDE.md#mac-с-чипом-m). Профили `georg-studio5`, `georg-studio4`, `georg-studio3`, `georg-studio2` и `georg` включены в репозиторий. Фотографии для запуска не нужны.

Для новой версии попроси навык «Используй georg-studio5, А4 в клетку». После установки можно проверить её из корня проекта командой

```bash
bash skills/brc-maxing/scripts/brc --device cpu render sample.pdf --style georg-studio5 --paper grid --size a4 --attempts 6 --text examples/studio5.txt --seed 123
```

Studio 5 использует веса Studio 2 и параметры штрихов из `models/georg-gestures.json`. При написании букв она учитывает соседние буквы и положение в слове. Есть несколько форм для П, я, x, y, d и плюса. На клетке движение по строке рассчитывается после переноса. Studio 4 использует веса Studio 2. При каждом повторе меняются форма букв и связок, скобки и математические знаки. На клетке меняются интервалы между словами. Studio 3 сохраняет прежнюю форму букв и размещение степеней, индексов и пределов. Для сравнения повтори команду с другим именем файла и профилем `georg-studio3`, сохранив значение `--seed`.

### Как это работает

[![ДЗ по дискретному анализу от условия до рукописного PDF. Без звука, 35 секунд](examples/brs-maxing.gif)](https://github.com/moti4k/brc-maxing/releases/download/v0.4.0/BRS-Maxing.mp4)

### Попробуй на своём тексте

Вставь текст в [локальный редактор](GUIDE.md#свой-текст-за-пять-шагов), добавь фото или [создай профиль по конспекту или с планшета](GUIDE.md#как-сохранить-свой-почерк). Цвет и бумагу можно поменять даже после генерации. Хватит обычного процессора. Без фото попробуй готовый почерк [georg](GUIDE.md#georg).

| Пример | Что открыть |
| --- | --- |
| Задача о раскраске графа | [Чёрная ручка](examples/discrete-black.pdf) · [Синяя ручка](examples/discrete-blue.pdf) · [Текст](examples/discrete.txt) |
| Три задачи с формулами | [Первые два листа](examples/notebook.preview.pdf) · [Весь PDF](examples/notebook.pdf) |

![Одна фраза по трём разным образцам почерка](examples/writers.svg)

Сходство зависит от образца. Перед печатью сверь слова и формулы. [Подробный гайд](GUIDE.md) · [Проверка почерка](training/README.md) · [Условия использования](NOTICE.md)
