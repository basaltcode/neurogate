# Как получить API-ключи провайдеров

Пошаговая инструкция для всех провайдеров из [config.yaml.example](../config.yaml.example) — где зарегистрироваться, где взять ключ, какая переменная в [.env.example](../.env.example), важные нюансы.

**Минимум для старта**: достаточно 1-2 ключей — neurogate пропустит позиции, у которых ключ пустой, и пойдёт дальше по цепочке. Стартап-репорт на консоли подскажет, какие именно env-vars не заполнены и какие провайдеры это включит. Начать проще всего с **Groq** (самый быстрый onboarding) + **Gemini** (самая жирная квота на 1 ключ).

## Free quota at a glance

Сводная таблица. Две колонки маркеров:

**Cap (квота):**
- 🟢 **effectively unlimited** — нет суточного/месячного потолка по запросам, ограничение только на RPM (или concurrency). Можно жечь хоть 24/7.
- 🟡 **RPD-capped** — есть суточный потолок (счётчик ресетится 00:00 UTC, обычно).
- 🔵 **monthly / token quota** — потолок по токенам или вызовам в месяц / в год.
- 🟣 **anonymous / no key** — без ключа.

**Privacy (что провайдер делает с твоими промптами):**
- 🔒 **private** — провайдер заявляет «не обучаем на твоих данных» (free tier).
- ⚠️ **trains on free tier** — на free-тире промпты/ответы могут уходить в обучение. Не клади чувствительное.
- 🟣 **public-by-design** — community-инфраструктура, твои промпты видны другим.

Цифры на free-тирах часто меняются — `/v1/models` и dashboard покажут реальную картину. Privacy-метки взяты из публично заявленных политик; они не аудит, а ориентир.

| Cap | Privacy | Провайдер | ENV-переменная | Лимит | Phone | Card | Особенность |
|---|---|---|---|---|---|---|---|
| 🟢 | 🔒 | **NVIDIA NIM** | `NVIDIA_API_KEY` | 40 RPM, без RPD | нет | нет | TTFB медленный — в `unlimited`/фоллбэк. |
| 🟢 | 🔒 | **Z.ai** | `ZAI_API_KEY` | concurrency-only | нет | нет | GLM-4.5-Flash permanent free. China upstream — оф. заявляет «no training», но юрисдикция КНР. |
| 🟢 | 🔒 | **Cerebras** | `CEREBRAS_API_KEY` | 5–30 RPM, без RPD | да | нет | Узкий выбор моделей, но потолка нет. Enterprise-friendly TOS. |
| 🟢 | ⚠️ | **Mistral** | `MISTRAL_API_KEY` | ~4 RPM, без RPD | да | нет | Experiment plan. На free тренируется на твоих промптах. Paid plan — opt-out. |
| 🔵 | 🔒 | **SambaNova** | `SAMBANOVA_API_KEY` | **trial credits, не free-tier** | нет | нет | ⚠️ Кредиты кончились → `402 balance_units: 0`, сами не восстановятся. Enterprise-friendly TOS. |
| 🟡 | ⚠️ | **Groq** | `GROQ_API_KEY` | 30 RPM, 1k–14.4k RPD | нет | нет | Самый быстрый onboarding. Privacy policy позволяет использовать промпты для improvements. |
| 🟡 | ⚠️ | **Gemini (AI Studio)** | `GEMINI_API_KEY` | 10 RPM, 250-1500 RPD | нет | нет | Per-project: 2-3 GCP-проекта = ×N квота. **На free tier Google использует промпты для улучшения моделей.** Paid Vertex — opt-out. |
| 🟡 | 🔒 | **Cloudflare Workers AI** | `CLOUDFLARE_API_KEY` + `CLOUDFLARE_ACCOUNT_ID` | **10 000 нейронов/сутки на ВЕСЬ аккаунт** | нет | нет | Лимит общий для всех `cloudflare:*`, не на модель. Флагманы уезжают на Workers Paid через ~6 недель. CF не тренирует. |
| ⛔ | — | ~~**GitHub Models**~~ | ~~`GITHUB_MODELS_TOKEN`~~ | **платформа закрыта 2026-07-30** | — | — | Выведена полностью. Записи удалены из config.yaml. См. §9. |
| 🟡 | ⚠️ | **OpenRouter (free)** | `OPENROUTER_API_KEY` | 20 RPM, 50 RPD (1000 с $10) | нет | нет\* | Каждая `:free`-модель имеет свою policy — у некоторых тренировка включена. Читай каточку модели. |
| 🟡 | ⚠️ | **FreeTheAi** | `FREETHEAI_API_KEY` | 10 RPM, 1 concurrent | нет (Discord) | нет | **Требует daily Discord `/checkin`**. Privacy не задекларирована — считай что промпты видят. |
| 🟡 | 🔒 | **OVHcloud** | — (anon) | 2 RPM на IP | нет | нет | EU-инфра, без ключа, не тренирует. |
| 🔵 | ⚠️ | **GigaChat (Sber)** | `GIGACHAT_AUTH_KEY` | Freemium quota / год | да (РФ) | нет | Чат слабоват, но **есть бесплатная Kandinsky image gen**. Free tier — обучаются. См. §11. |
| 🔵 | ⚠️ | **HuggingFace** | `HF_TOKEN` | ~$0.10/мес общий кредит | нет | нет | Кредит на paid sub-providers. Каждый sub-provider — своя privacy policy. |
| 🔵 | ⚠️ | **DeepSeek** | `DEEPSEEK_API_KEY` | 5M tok signup credits, дальше PAYG | да | нет | Off-peak 50–75% скидка. **CN-юрисдикция, тренируются на промптах.** |
| 🔵 | ⚠️ | **Alibaba DashScope Intl** | `DASHSCOPE_API_KEY` | 1M tok / model × 90 дней | да | да | Singapore region, 1M context на флагманах. CN-юрисдикция. |
| 🔵 | 🔒 | **Cohere** | `COHERE_API_KEY` | 20 RPM, 1000 calls/мес | нет | нет | **Non-commercial only** на free tier (ToS). Не тренируются. |
| 🟣 | 🟣 | **LibreTranslate** | — (anon) | varies | нет | нет | Public mirror. Логи могут вестись на стороне зеркала. |
| 🟣 | 🟣 | **MyMemory** | `MYMEMORY_CONTACT_EMAIL` (опц) | 5k–50k chars/IP | нет | нет | Community translation memory — твои тексты могут пополнять корпус. |
| 🟣 | 🔒 | **Edge TTS** | — (anon) | без лимита | нет | нет | MS Edge — голос синтезируется serverside, текст не сохраняется. |
| 🟣 | ⚠️ | **OpenCode Zen** | `OPENCODE_API_KEY` (опц.) | без ключа, лимиты не опубликованы | нет | нет | ⭐ Работает анонимно. Независимые бакеты к DeepSeek-V4-Flash, Nemotron-3-Ultra, Laguna. «Free models may use data for improvement». См. §19. |
| 🟢 | ⚠️ | **Mistral Codestral** | `MISTRAL_API_KEY` | 30 RPM / 2000 RPD | да | нет | Отдельный хост со **своей** квотой на том же ключе — реальный прирост ёмкости. См. §20. |
| 🔵 | ⚠️ | **ModelScope** | `MODELSCOPE_API_KEY` | 2000 RPD / ≤500 на модель | — | нет | ⚠️ Сейчас 401. Требует Alibaba-аккаунт + real-name verification. Низкий приоритет — см. §18. |
| 🔵 | ⚠️ | **SiliconFlow** | `SILICONFLOW_API_KEY` | 1000 RPM / 50K TPM | — | нет | ⚠️ Сейчас 403 — нужна identity verification. |
| 🟡 | ⚠️ | **Kilo Code** | `KILO_API_KEY` | ~200 req/hr | нет | нет | Шлюз к poolside/cohere/nemotron `:free`. Каталог ротируется (free-вариант снимают) — сверяйся с `/api/gateway/models`. `nemotron-*:free` логирует промпты для NVIDIA. |
| 🟡 | ⚠️ | **OrcaRouter** | `ORCAROUTER_API_KEY` | free-тир без публичных цифр | да (GitHub) | нет | 200+ моделей zero markup. `*-free` работают только после привязки «не нового» GitHub к workspace; иначе 429. |
| 🟢 | ⚠️ | **Poolside** | `POOLSIDE_API_KEY` | не опубликованы | нет | нет | Кодовые Laguna. У прямого API остался только `laguna-xs-2.1`. |
| 🟣 | 🟣 | **AIhorde** | — (anon) | community queue | нет | нет | Распределённый inference — твой prompt видит worker, который на нём генерирует картинку. |

\* OpenRouter не требует карту для базового free tier, но $10 однократный депозит поднимает лимиты в 20 раз.

**TL;DR (квоты).** Если нужен **24/7-бэкбон** — собирай цепочку из 🟢 (NVIDIA + Z.ai + Cerebras + Mistral): они не упираются в суточный потолок. Если нужен **широкий пул моделей** — добавляй 🟡 (Groq, Gemini, OpenRouter, GitHub) — они дают разнообразие, но ресетятся каждые 24ч. 🔵 — на конкретные ниши (Cohere для не-коммерческого RU, DeepSeek для signup-кредитов, GigaChat для Kandinsky).

**TL;DR (privacy).** Для **чувствительного трафика** (внутренние документы, персональные данные клиентов) бери только 🔒: NVIDIA, Cerebras, Cloudflare, GitHub Models, Cohere, SambaNova. Z.ai заявляет no-training, но юрисдикция КНР — для коммерческой тайны не годится. Всё что 🟣 — public-by-design, такие провайдеры можно использовать только для безличных текстов (переводы общего назначения, генерация фоновых картинок). Если в чейне смешаны провайдеры — фоллбэк может уйти на ⚠️-провайдера; для строгого режима оставь только 🔒-провайдеров либо подними отдельный `chains: private:` под чувствительный трафик.

### Quick suggestion: какие 2-3 ключа добавить первыми

- **Самый быстрый старт:** Groq (без верификаций) → мгновенный отклик и приличная квота.
- **Долгий контекст / vision:** Gemini.
- **Бэкбон без RPD-капа:** Cerebras (одно подтверждение телефона) или NVIDIA.
- **Русский:** Yandex Alice (`yandex_foundation` kind) — на наш опыт лучше GigaChat для RU.
- **Картинки бесплатно:** Cloudflare (FLUX/SDXL без RPD на image gen) или GigaChat (Kandinsky — фотореализм держит лучше FLUX).

## Провайдеры

### 1. Gemini (Google)

- **Регистрация**: любой Google-аккаунт
- **Получить ключ**: https://aistudio.google.com/apikey → *Create API key*
- **ENV**: `GEMINI_API_KEY`
- **Нюанс**: квота считается **per-project**, не per-key. Если завести 2-3 GCP-проекта на том же Google-аккаунте и сгенерить по ключу в каждом, получишь 2-3× квоту легально (TOS это разрешает — дубликаты запрещены только на уровне аккаунтов). Дополнительные ключи можно прописать как `GEMINI_API_KEY_2`, `GEMINI_API_KEY_3` и завести дубликаты провайдеров в `config.yaml` с разными `api_key_env`.

### 2. Groq

- **Регистрация**: https://console.groq.com (Google / GitHub / email)
- **Получить ключ**: *API Keys* → *Create API Key*
- **ENV**: `GROQ_API_KEY`
- **Нюанс**: самый быстрый провайдер в цепочке (300-1000+ токенов/сек). Free tier даёт 1000 RPD на `llama-3.3-70b-versatile` и 14400 RPD на `llama-3.1-8b-instant`. Дубликаты аккаунтов Groq ловит и банит оба — **не регистрируй второй аккаунт** с того же IP/телефона/карты.

### 3. Cerebras

- **Регистрация**: https://cloud.cerebras.ai (требует подтверждение телефона)
- **Получить ключ**: *API Keys* в dashboard
- **ENV**: `CEREBRAS_API_KEY`
- **Нюанс**: нет суточного лимита, но free tier сейчас узкий — реально работают только `qwen-3-235b-a22b-instruct-2507` (5 RPM) и `llama3.1-8b` (30 RPM). Более крупные модели (llama-3.3-70b, gpt-oss-120b) депрекейтнуты или paid-only.

### 4. SambaNova

- **Регистрация**: https://cloud.sambanova.ai (Google / email)
- **Получить ключ**: *API Keys* в dashboard
- **ENV**: `SAMBANOVA_API_KEY`
- **Нюанс**: 20 RPD **на каждую модель**, а не на аккаунт — 4 SambaNova-позиции в цепочке дают суммарно 80 RPD на один ключ. Лимит читается из заголовка `x-ratelimit-limit-requests-day` в ответе.

### 5. NVIDIA NIM

- **Регистрация**: https://build.nvidia.com (email, developer-программа)
- **Получить ключ**: профиль справа вверху → *Get API Key* → выдают ключ вида `nvapi-...`
- **ENV**: `NVIDIA_API_KEY`
- **Нюанс**: формально **только для research/dev/test** — production TOS требует AI Enterprise license (~$4500/GPU/год). Для личного бота не критично. Нет суточного лимита, только RPM (40 на большинстве моделей).

### 6. Z.ai (GLM)

- **Регистрация**: https://z.ai (international) или https://open.bigmodel.cn (Китай — для аккаунтов из РФ/СНГ)
- **Получить ключ**: *API Keys* в dashboard
- **ENV**: `ZAI_API_KEY`
- **Нюанс**: `glm-4.5-flash` — **permanent free**, без RPD-лимита. В конфиге стоит `extra_body: { thinking: { type: disabled } }` — это принудительно отключает reasoning-режим (по умолчанию модель тратит токены на chain-of-thought, что режет скорость). Z.ai официально заявляет «no training on API data» — ок для чувствительного трафика.

### 7. OpenRouter

- **Регистрация**: https://openrouter.ai (Google / GitHub / MetaMask)
- **Получить ключ**: https://openrouter.ai/keys → *Create Key*
- **ENV**: `OPENROUTER_API_KEY`
- **Нюанс**: `:free` модели делят глобальный пул 50 RPD на всех пользователей планеты — часто упирается в лимит к вечеру UTC. **Однократный депозит $10** поднимает RPD → 1000 на все `:free` модели (сами $10 не сгорают, лежат на балансе). Это единственное действие с 20× ROI на лимиты — см. «Платные расширения».

### 8. Cloudflare Workers AI

- **Регистрация**: https://dash.cloudflare.com (email)
- **Получить ключ**: *My Profile* (правый верх) → *API Tokens* → *Create Token* → шаблон *Workers AI* (или custom: permission `Account → Workers AI → Read` + `Edit`)
- **Получить Account ID**: на главной странице dashboard в правом сайдбаре — строка *Account ID*
- **ENV**: `CLOUDFLARE_API_KEY` (токен) + `CLOUDFLARE_ACCOUNT_ID`
- **Нюанс**: единственный провайдер, которому нужны **две** переменные. Account ID нельзя передать как env — Cloudflare вшивает его в URL запроса. 300 RPD на Llama 70B fp8-fast.

### 9. GitHub Models — ⛔ ПЛАТФОРМА ЗАКРЫТА 2026-07-30

> **Не тратить время.** GitHub Models полностью выведена из эксплуатации 30 июля 2026 —
> playground, каталог моделей, inference API и BYOK недоступны никому, включая действующих
> пользователей ([changelog](https://github.blog/changelog/2026-07-01-github-models-is-being-fully-retired-on-july-30-2026/)).
> Закрытию предшествовало прекращение регистрации новых пользователей в июне и брауноты 16 и 23 июля.
> Все 12 записей `github:*` удалены из config.yaml. Секция ниже оставлена как исторический след —
> GitHub Models до сих пор висит первым пунктом в чужих подборках «free LLM API».
> Замена: модели никуда не делись, они у своих провайдеров. gpt-4.1-mini/4o-mini — только платный
> OpenAI; llama-3.3-70b, deepseek, эмбеддинги — уже продублированы в конфиге у других провайдеров.

- **Регистрация**: любой GitHub-аккаунт
- **Получить токен**: https://github.com/settings/personal-access-tokens → *Generate new token (fine-grained)* → Account permissions → **Models: Read-only**
- Классический PAT (`settings/tokens`) тоже работает, но fine-grained безопаснее — скоуп только на Models, не трогает репы.
- **ENV**: `GITHUB_MODELS_TOKEN`
- **Нюанс**: endpoint `https://models.github.ai/inference`, жёсткий потолок 8K токенов на запрос (input+output). Лимиты 50-150 RPD по моделям, считаются на токен.

### 10. Mistral La Plateforme

- **Регистрация**: https://console.mistral.ai (email + SMS-верификация)
- **Получить ключ**: *API Keys*
- **План**: выбрать **Experiment** (бесплатный) — даёт доступ к `mistral-large-latest` и остальным флагманам
- **ENV**: `MISTRAL_API_KEY`
- **Нюанс**: **обязательно зайти** в *Admin* → *Privacy* и **выключить опцию использования данных для обучения** — по умолчанию она включена. Без этого твои запросы уходят на training. Лимит ~4 RPM (заголовок `x-ratelimit-limit-req-minute`), не 60 как в старых доках.

### 11. HuggingFace Inference Providers Router

- **Регистрация**: любой HuggingFace-аккаунт https://huggingface.co
- **Получить токен**: *Settings* → *Access Tokens* → *Create new token* → тип **Read**
- **ENV**: `HF_TOKEN`
- **Нюанс**: HF проксирует запросы к paid sub-providers (Novita, Cerebras, Together, …) через единый OpenAI-совместимый endpoint. Free tier даёт **~$0.10/мес общего кредита** на все sub-providers — этого хватает на эксперименты, не на постоянный трафик. **PRO-подписка ($9/мес)** даёт $2 кредита/мес. Модель указывается как `<repo>:<sub-provider>`, например `meta-llama/Llama-3.3-70B-Instruct:novita`.

### 12. GigaChat (SberDevices)

- **Регистрация**: https://developers.sber.ru/studio (требует подтверждённый аккаунт Сбера, телефон РФ)
- **Получить ключ**: *Личное пространство* → *Мой GigaChat API* → *Получить новый ключ* → выдают `Authorization key` (это уже base64 от `client_id:client_secret`, готовый для `Basic`-авторизации)
- **ENV**: `GIGACHAT_AUTH_KEY` (значение строки *Authorization key* как есть)
- **Scope**: `GIGACHAT_API_PERS` — **Freemium** для физлиц с годовой квотой токенов (точные цифры Сбер периодически меняет — смотри актуальное на странице тарифа). По нашему опыту, на личное использование хватает с запасом.
- **Чат vs картинки**: текстовые модели (GigaChat 2 / 2-Pro / 2-Max) на наш опыт **слабее даже отдельных Qwen / GLM** на русском, и заметно отстают от Yandex Alice. Но **бесплатная Kandinsky image gen** в этом же ключе — единственный способ получить русскоязычно-обученную text-to-image модель «из коробки», и она хорошо держит фотореализм когда в промпте есть «digital painting» / «oil painting» (где FLUX даёт «пластик»). Стоит держать в `image_gen` chain ради этого.
- **Нюанс 1**: GigaChat отдаёт сертификат, подписанный *Russian Trusted Root CA* — стандартные системные truststore (на macOS/Linux вне РФ) его не знают. В конфиге для `kind: gigachat` стоит `verify_ssl: false`. Для прода — добавить Russian Trusted Sub CA в системный truststore.
- **Нюанс 2**: авторизация двухступенчатая — провайдер обменивает `Authorization key` на короткоживущий OAuth access-token и кэширует его. Этот flow реализован внутри `kind: gigachat`, ничего вручную делать не нужно.
- **Биллинг и расход**: https://developers.sber.ru/studio (раздел *Проекты* → *Лицевой счёт*).

### 13. FreeTheAi

- **Регистрация**: только через Discord. Зайти на сервер → https://discord.gg/secrets → команда `/signup` в канале #api-keys (https://discord.com/channels/1461555807731585158/1473159205048553705) → бот пришлёт ключ вида `sta_…` в DM. Если потерял — `/resetkey`.
- **ENV**: `FREETHEAI_API_KEY`
- **Лимиты**: 10 RPM + **1 concurrent** на ключ — последовательные вызовы, никакого parallel.
- **Каталог**: ~16 252 алиасов. Префиксы: `cat/*` (gpt-5/claude/gemini frontier через прокси), `bbg/*` (DeepSeek/GLM/Kimi/MiniMax reasoning), `bbl/*` (Gemini/GPT non-reasoning), `or/*` (OpenRouter passthrough), `vhr/*` (image-gen scrap из Vheer), `img/gpt-image-2` (image gen+edit b64), `fth/*` (16k случайных HF моделей — почти всегда мусор). Не все алиасы реально работают — `glm/glm-5.1` (#1 в leaderboard) и `cat/gemini-3-1-pro` возвращают 400/timeout. Перед использованием — пробовать.
- **⚠️ Главный нюанс — DAILY /checkin**: ключ блокируется **каждые 24 часа**. Чтобы разлочить — заходишь в Discord, в тот же канал #api-keys пишешь `/checkin`, бот возвращает «ключ активен на 24h». Без этого все запросы получают `HTTP 403 daily_checkin_required`.
- **Автоматизировать /checkin НЕЛЬЗЯ**:
  1. Discord ToS запрещает self-bot'ы (использование своего user-токена для скриптов) — ловят и банят аккаунт.
  2. Обычные боты Discord не могут вызывать slash-команды других ботов (by design платформы).
  3. Browser-automation поверх web-Discord — та же категория self-bot, ban guarantied.
  4. FreeTheAi специально поставили /checkin как защиту от abuse — обходить = бан и от них тоже.
- **Когда использовать**:
  - Ad-hoc-запросы для тестов (`model: "freetheai:cat/gpt-5"`) — 24h cooldown терпим, если не забыл сделать /checkin утром.
  - Не для продовых chains (без daily-checkin сервис ляжет).
- **Bait-and-switch**: проверка identity показала, что `cat/claude-4-6-sonnet` отвечает «built by Tiny» — это НЕ Claude. `cat/gpt-5` идентифицируется как OpenAI, но без гарантий. `bbg/deepseek-v4-pro` выдаёт gibberish. Перед интеграцией каждой модели в логику — прогнать identity-test.
- **Image-gen**: `vhr/*` модели возвращают URL'ы на `access.vheer.com` — это прокси на бесплатный Vheer.com сервис, файлы хранятся у них. `img/gpt-image-2` отдаёт b64 (~650KB на запрос) — единственная модель, поддерживающая edits.

### 14. DeepSeek (direct API)

**Пошагово (получить ключ):**

1. Открой https://platform.deepseek.com → *Sign Up* (Google или email)
2. Phone verify — российские номера принимает (МТС/Мегафон/Билайн/Tele2). Если по какой-то причине не принимает твой номер — попробуй через Google-аккаунт.
3. После входа: левое меню → *API Keys* → *Create new API key* → дать любое имя → скопировать ключ (вид `sk-xxxxx...`). Ключ показывается **один раз** — потом только regenerate.
4. В `.env` локально и на проде:
   ```
   DEEPSEEK_API_KEY=sk-xxxxx...
   ```

**Что получаешь сразу (бесплатно):**

- **5M токенов signup credits** + 7-14 дней без RPM-лимитов. Этого хватит на много экспериментов.
- Модели: `deepseek-chat` (V3.2) и `deepseek-reasoner` (R1/R2).

**Когда signup credits закончатся (опционально):**

- $2 топ-ап ≈ 170 ₽ → месяцы PAYG-работы (`deepseek-chat` $0.28/$0.42 за 1M, `deepseek-reasoner` сопоставимо).
- Off-peak 16:30–00:30 UTC — скидка 50% на V3, 75% на R1.
- Prefix caching: cache hit в 4–10× дешевле miss. Структурируй промпты так, чтобы стабильный префикс (system + RAG) шёл первым, юзер-ввод — последним.
- ⚠️ **Не включай auto-recharge** — карта будет молча докидывать каждый раз когда баланс падает.
- ⚠️ Российские карты Visa/MC топ-ап **не примет**. Варианты: карта дружественной страны (Казахстан/Армения/Грузия), Wise/Revolut, виртуалка от иностранного fintech.

**Подводные камни:**

- **Privacy**: данные хранятся в Китае, политика допускает использование для обучения → **не использовать с PII**. Если через шлюз идут чувствительные данные клиентов — либо удали DeepSeek из chain, либо ставь его последним позади cohere/openrouter/sambanova.
- **Из России без VPN**: иногда нестабильные 5xx-ответы. Держи fallback в той же chain ниже — он сработает автоматически.

**kind**: `deepseek`. Provider в config.yaml — простая запись с `model: deepseek-chat` или `model: deepseek-reasoner`. Уже добавлено в `chat`/`code`/`quality`/`latency` chains в `config.yaml.example`.

### 15. Alibaba DashScope International (Qwen)

**⚠️ Самый муторный из четырёх. Делай утром, на это уйдёт 20-30 минут.**

**Пошагово (получить ключ):**

1. Открой https://accountclient.alibabacloud.com/intl → *Sign Up*
2. **Регион — обязательно Singapore.** US/HK/EU/China версии free quota НЕ дают. Если на этапе onboarding спрашивает регион — выбирай Singapore. Если уже зарегистрировался в другом регионе — придётся завести отдельный аккаунт.
3. Phone verify (российские номера принимает).
4. **Карта обязательна** — для Real-name Verification. С карты ничего не списывается, но без привязки free quota не активируется.
   - ⚠️ Российские карты Visa/MC **не пройдут**.
   - Варианты:
     - Карта дружественной страны (Казахстан / Армения / Грузия)
     - Wise / Revolut если есть
     - Виртуальная карта от иностранного fintech (Pyypl, Genome, etc.)
5. После Real-name Verification → открыть https://bailian.console.alibabacloud.com (Model Studio, регион Singapore)
6. Левое меню → *API-KEY* → *Create* → скопировать ключ (вид `sk-xxxxx...`). Ключ показывается полностью один раз.
7. В `.env` локально и на проде:
   ```
   DASHSCOPE_API_KEY=sk-xxxxx...
   ```

**Что получаешь сразу (бесплатно):**

- **1M токенов на каждую модель** × **90 дней** с момента активации. Десятки моделей в каталоге → десятки миллионов токенов суммарно.
- Флагманы: `qwen3.6-plus` (топ-3 на OpenRouter trafficу, 1M context, всегда-вкл CoT), `qwen3.6-max-preview`, `qwen3-coder-480b-a35b-instruct`, `qwen3-next-80b-a3b-instruct/thinking`, `qwen3-vl-plus`.

**После 90 дней**: paid-only. Поставь напоминание `/schedule` за неделю до истечения — посмотрим использование и решим продлять или уйти на DashScope-paid.

**Подводные камни:**

- **Регион Singapore ОБЯЗАТЕЛЬНО**. Endpoint в config.py уже забит: `https://dashscope-intl.aliyuncs.com/compatible-mode/v1`. Если у тебя аккаунт в другом регионе — ключ будет работать, но free quota = 0.
- **Privacy**: Alibaba явно заявляет «will never use your data for model training», данные в Сингапуре → **можно использовать с PII** в отличие от китайского endpoint DeepSeek.
- **Real-name Verification может зависнуть на сутки** — в первый раз. Если статус «pending» больше 24ч — открыть тикет в support.

**kind**: `dashscope`. Provider в config.yaml — простая запись с `model: qwen3.6-plus` или другой моделью. Уже добавлено в `chat`/`code`/`quality`/`latency` chains в `config.yaml.example`.

### 16. Cohere (Command-A / c4ai-aya — для русского)

- **Регистрация**: https://dashboard.cohere.com (Google / GitHub / email)
- **Получить ключ**: *API Keys* → *Generate Trial Key*
- **ENV**: `COHERE_API_KEY`
- **Free tier**: 20 RPM на модель, 1000 calls/месяц (≈33 RPD safe-floor).
- **Модели**: `c4ai-aya-expanse-32b/8b` — multilingual, **сильный русский**. `c4ai-aya-vision-32b/8b` — vision. `command-a-03-2025` — флагман общего назначения. `command-a-reasoning-08-2025` — reasoning. `command-a-translate-08-2025` — translation.
- **ToS**: free tier — **non-commercial only**. Для open-source / личных проектов ок. Если кто-то форкнет коммерчески — нарушение. Помечай в README.
- **Особенность реализации**: Cohere v2 /chat — собственный response shape (`{message: {content: [{type:'text', text:...}]}}`), не OpenAI-compat. Streaming эмулируется одним SSE chunk'ом из полного ответа (Cohere v2 SSE имеет свой формат, дешевле fake-stream чем переводить).
- **kind**: `cohere_chat` (для chat) или `cohere` (для translate-only). Эмбеддинги отдельно — `cohere_embed`.

### 17. OVHcloud AI Endpoints (anonymous, без ключа)

- **Регистрация**: НЕ ТРЕБУЕТСЯ. Endpoint анонимный.
- **ENV**: НЕТ. В config.yaml запись `kind: ovhcloud` без `api_key_env`.
- **Endpoint**: `https://oai.endpoints.kepler.ai.cloud.ovh.net/v1` — OpenAI-совместимый.
- **Лимит**: 2 RPM **на IP** на модель. Без ключа — прозрачный rate-limit, при превышении 429.
- **Каталог**: 40+ open-моделей, EU-host (Франция/Германия). Llama 3.x, Mistral, Qwen, Mixtral, gpt-oss-120b, и т.д.
- **Когда использовать**: исключительно как **deep fallback / last-resort** в конце chain — «лучше отдать что-то, чем 503». В основной chain ставить нет смысла из-за 2 RPM на IP.
- **Реализация**: `OpenAICompatProvider` пропускает `Authorization` header при пустом `api_key` (см. providers.py — изменение из этого PR).
- **kind**: `ovhcloud`.

### 18. ModelScope (Alibaba) — сейчас ЗАБЛОКИРОВАН

- **Токен**: https://modelscope.cn/my/myaccesstoken → создать Access Token.
- **ENV**: `MODELSCOPE_API_KEY`
- **Endpoint**: `https://api-inference.modelscope.cn/v1` — OpenAI-совместимый.
- **Формат ключа**: `ms-…` (39 символов). ⚠️ Не путать с Alibaba Cloud **Model Studio**, у того ключ
  `sk-…` — это другая платформа, ключи невзаимозаменяемы.
- **Лимиты**: 2000 RPD общих, ≤500 RPD на модель.
- **⚠️ Требует аккаунт Alibaba Cloud + real-name verification** (实名认证, по китайскому удостоверению).
- **Состояние на 2026-08-03**: `GET /v1/models` → **200** (каталог публичный, сервис жив),
  `POST /v1/chat/completions` → **401** «valid ModelScope token is supplied». Формат ключа в `.env`
  правильный, значит дело в самом токене либо в слетевшей верификации аккаунта — не в конфиге.
  Перевыпуск токена может не помочь, если не пройдена real-name verification.
- **Стоит ли чинить**: **уже не приоритет.** Из 55 моделей каталога всё ценное имеет свою дверь:
  GLM-5.2, GLM-5.1, GLM-5, DeepSeek-V4-Pro/Flash, MiniMax-M3, Step-3.7-Flash, Qwen3.5-27B/35B —
  всё подключено через NVIDIA NIM и opencode. Уникальны только **Kimi-K2.5** (единственная свободная
  дверь к Moonshot после того, как Cloudflare увёл обе Kimi на платный план),
  Qwen3.5-397B-A17B, Qwen3.5-122B-A10B, Tencent Hy3, Intern-S2-Preview, MiMo-V2-Flash.
- **kind**: `modelscope`.

### 19. OpenCode Zen — БЕЗ КЛЮЧА И БЕЗ РЕГИСТРАЦИИ ⭐

Самый дешёвый по усилиям провайдер в списке: работает анонимно, ничего заводить не нужно.

- **Регистрация**: НЕ ТРЕБУЕТСЯ. Проверено 2026-08-01: анонимный `POST /chat/completions` → 200.
- **ENV**: `OPENCODE_API_KEY` — **необязательный**. Ключ можно взять на https://opencode.ai/zen
  (карта и телефон не нужны), но все free-модели отвечают одинаково и с ним, и без него;
  каталог тоже одинаковый. Держим ключ на случай, что он поднимает лимиты под нагрузкой.
- **Endpoint**: `https://opencode.ai/zen/v1` — OpenAI-совместимый.
- **Free-модели** (суффикс `-free`): `deepseek-v4-flash-free`, `nemotron-3-ultra-free`,
  `laguna-s-2.1-free`, `ling-3.0-flash-free`, `north-mini-code-free`, `big-pickle`, `mimo-v2.5-free`.
  Все дали чистый русский на пробе. Платный каталог (claude-*, gpt-5.*, glm-5.2, kimi-k2.7) требует ключ и деньги.
- **Чем ценен**: даёт **независимые бакеты** к моделям, которые уже есть через NIM/OpenRouter.
  Когда NIM отдаёт `503 ResourceExhausted`, запрос уходит сюда. Плюс `north-mini-code` здесь
  **не ест** общий бакет Cohere в 1000 вызовов/мес.
- **⚠️ «Free models may use data for improvement»** — не слать чувствительное.
- **⚠️ Доступность нестабильна**: `big-pickle` и `mimo-v2.5-free` 2026-07-27 отдавали
  «No provider available», а 2026-08-01 заработали. `laguna-s-2.1-free` и `ling-3.0-flash-free`
  периодически ловят `provider_rate_limit_exceeded`. Держать в хвостах цепочек, не в голове.
- **⚠️ `ling-3.0-flash-free`**: промо Ant Group закончилось **2026-08-03**.
- **kind**: `opencode` (в `_NO_API_KEY_KINDS`, при пустом ключе `Authorization` не шлётся).

### 20. Mistral Codestral — отдельная квота на том же ключе

- **Регистрация**: ключ тот же, что у La Plateforme (см. §10), отдельно заводить не нужно.
- **ENV**: `MISTRAL_API_KEY`
- **Endpoint**: `https://codestral.mistral.ai/v1` — OpenAI-совместимый.
- **Зачем отдельная запись**: у `api.mistral.ai` **один общий бакет** ~50 RPM / 25K TPM на ключ,
  поэтому лишние `mistral:*` записи ёмкости НЕ добавляют. А этот хост даёт свой бакет —
  то есть реальный прирост пропускной способности бесплатно.
- **Лимиты**: 30 RPM / 2000 RPD по данным awesome-free-llm-apis.
  ⚠️ Вендорские доки free-статус этого эндпоинта не подтверждают — цифры из стороннего источника.
- **Проверено 2026-08-01**: HTTP 200, 0.4s, корректный русский.
- **kind**: `codestral`.

### 21. OrcaRouter — агрегатор 200+ моделей, zero markup

- **Регистрация**: https://www.orcarouter.ai/login (email). Ключ — в консоли `/console/token`.
  ⚠️ **Free-модели требуют привязки GitHub-аккаунта «со стажем»** (профиль → Link GitHub).
  Свежесозданный GitHub не подходит: все `*-free` отдают
  `429 free_rate_limited` / «workspace owner must link a GitHub account that has been
  registered for some time». Платные модели работают сразу после пополнения баланса.
- **ENV**: `ORCAROUTER_API_KEY` (ключ вида `sk-orca-…`).
- **Endpoint**: `https://api.orcarouter.ai/v1` — OpenAI-совместимый, `GET /v1/models` отдаёт цены.
- **Free-модели (цены 0/0 в каталоге, 2026-10-27)**: `z-ai/glm-5.3-flash-free`,
  `deepseek/deepseek-v4-flash-free`, `deepseek/deepseek-v4.1-flash-free`,
  `tencent/hy3-free`, `tencent/hy4-preview-free`. Служебная `orca/orcaverify-text1.0-free`
  — не чат-модель, не добавлять.
- **Лимиты free-тира**: не публикуются; в конфиге стоят консервативные 10 RPM / 200 RPD.
- **Модель биллинга**: zero markup — платишь ровно прайс вендора; подписка Hacker = $0,
  Team $499/мес — только за фичи команды, не за токены.
- **kind**: `orcarouter`.
- **Статус 2026-10-27**: ключ заведён, 5 записей в конфиге с пометкой «estimate»
  (живой пробы не было — 429 гейт), две стоят в хвостах `chat`/`code`.

## Состояние провайдеров на 2026-08-03

Живой аудит всех записей конфига (реальные вызовы, не догадки). Здесь — только то, что **не работает**,
и что с этим делать. Провайдеры, требующие действия с твоей стороны:

| Провайдер | Код | Что случилось | Что делать |
|---|---|---|---|
| **FreeTheAi** (6 записей) | 403 | `daily_checkin_required` | Discord → `/checkin`. Каждые 24ч, автоматизировать нельзя (см. §13) |
| **SiliconFlow** (5) | 403 | «complete identity verification» | Пройти верификацию на cloud.siliconflow.cn либо забить |
| **SambaNova** (5) | 401 | `invalid_api_key` — ключ отозван (было 402 balance) | См. статус на 2026-10-11. Требует перевыпуска ключа, без него записи мертвы |
| **DeepSeek direct** (2) | 402 | Insufficient Balance | Top-up от $2 — **но не нужно**: V4-Pro и V4-Flash бесплатны через NIM |
| **ModelScope** (2) | 401 | Токен отвергнут | См. §18 — низкий приоритет |
| **Z.ai direct** | 429 | «Insufficient balance or no resource package» | GLM-5.2 бесплатна через NIM — чинить не обязательно |
| **Ollama Cloud** | 403 | Лучшие модели «requires a subscription» | Бесплатно работает только `minimax-m3` |
| **Vercel AI Gateway** | 403 | `customer_verification_required` | Нужна привязка карты. Записи закомментированы в config.yaml |

**Отвалилось окончательно (удалено из конфига):**

| Что | Дата | Причина |
|---|---|---|
| **GitHub Models** — вся платформа | **2026-07-30** | Полностью закрыта: playground, каталог, inference API, BYOK. Все 12 записей `github:*` удалены. См. §9 — секция устарела |
| `groq:llama-3.3-70b`, `groq:llama-3.1-8b-instant` | **2026-08-16** | EOL по [console.groq.com/docs/deprecations](https://console.groq.com/docs/deprecations). Выведены из цепочек заранее: сейчас ещё отдают 200, то есть live-проба даёт ложный all-clear |
| `@cf/moonshotai/kimi-k2.6`, `kimi-k2.7-code`, `@cf/zai-org/glm-5.2` | ~2026-07-28 | Cloudflare увёл на **Workers Paid plan** (403). Паттерн: CF выкатывает флагман на free и закрывает через ~6 недель — не ставить свежий CF-флагман в критическую позицию |
| `poolside:laguna-m.1`, `poolside:laguna-s-2.1` | ~2026-07-31 | Убраны из **прямого** API (404). Через шлюзы kilo/openrouter/opencode/nvidia модели живы |
| `ollama:minimax-m2.5` | **2026-07-31** | retired |
| `nvidia:nemotron-ultra-253b` | — | 404, снята с NIM |
| `gemini-2.5-flash`, `2.5-flash-lite`, `2.5-pro` | **2026-10-20** | См. статус на 2026-10-11 — дата спорная (Google Cloud/OpenRouter vs Gemini API), пока работают |

**Поправки к таблице квот выше** (проверено живьём, в самой таблице ещё старые цифры):

- **Cloudflare Workers AI** — не «300 RPD на модель», а **10 000 «нейронов» в сутки НА ВЕСЬ АККАУНТ**,
  общих для всех `cloudflare:*`. Чем больше cf-записей в цепочках, тем быстрее выгорает общий бюджет;
  при исчерпании все разом отдают 429 «you have used up your daily free allocation».
- **SambaNova** — не 🟡 free-tier, а 🔵 **trial credits**. `402` это конечное состояние.
- **Cohere** — 1000 вызовов/мес это бакет на **весь ключ**, общий для chat + embed + rerank.
  Добавление новых `cohere:*` записей ёмкости не добавляет.
- **GitHub Models** — строку можно удалять, платформы больше нет.

## Состояние провайдеров на 2026-10-11

Аудит через пайплайн `scans/audit_catalog.py` → `audit_verifier.py` (catalog diff по 7 вендорам,
затем smoke + identity-пробы) плюс живые пробы остальных дверей. Апдейт с 2026-08-03.

### Добавлено в конфиг (6 записей, все с живой пробой)

| Запись | Что это | Проба 2026-10-11 |
|---|---|---|
| `nvidia:glm-5.3` | **Флагман GLM-5.3 бесплатно** — единственная дверь: z.ai direct PAYG ($1.40/$4.40), Cloudflare — Workers Paid | 3/3 OK, avg 213s (очень долгий thinker), RU отличный |
| `nvidia:muse-glimmer-30b` | Meta **Muse** — новое семейство моделей Meta | 3/3 OK, avg 10.4s, RU чистый |
| `nvidia:diffusiongemma-26b-a4b-it` | Gemma 4 на **diffusion-архитектуре** (не autoregressive) | 3/3 OK, avg 0.83s — самый быстрый NIM, RU чистый |
| `openrouter:apodex-1.1-mini:free` | Новый вендор **Apodex** (бэкенд Novita), thinking-модель | 3/3 OK, avg 5.75s, RU чистый |
| `gemini:3.1-flash-lite` | **Stable** (без `-preview`) — отдельный квотный бакет free-tier, не дубль | 3/3 OK, avg 6.4s, RU чистый |
| `zai:glm-4.7-flash` | **Бесплатный** на прямом z.ai (наследник glm-4.5-flash) | 2/3 OK (1.6s / 43s + 429), RU чистый |

Free-tier z.ai на 2026-10-07: **GLM-4.5-Flash / GLM-4.7-Flash / GLM-4.6V-Flash = $0**.
GLM-5.3-Flash — платный ($0.15/$0.50), бесплатная дверь к нему — `nvidia:glm-5.3-flash`.

### Выключено (мёртвые модели)

| Что | Дата | Причина |
|---|---|---|
| `groq:qwen3.6-27b` | **2026-09-14** | EOL по deprecations Groq. Замена `groq:qwen3.8-27b` — уже в конфиге и цепочках |
| `groq:compound`, `groq:compound-mini` | **2026-09-21** | Decommissioned, отдают 404 (проба 2026-10-11). Замены нет. Выведены из цепочек |
| `sambanova:*` (3 в цепочках) | **2026-10-11** | `SAMBANOVA_API_KEY` → 401 `invalid_api_key`, ключ отозван. Выведены из всех цепочек. Вернуть только после перевыпуска ключа в console.sambanova.ai |

### Gemini 2.5 — даты смерти спорные, ОСТАВЛЕНЫ

`gemini:2.5-flash` / `2.5-flash-lite` на 2026-10-11 отвечают 200. Но:
- **Google Cloud lifecycle + OpenRouter** (`expiration_date`) — retirement **2026-10-20**.
- **Gemini API deprecations** — «No shutdown date announced», «served until further notice»,
  но доступ **только для аккаунтов, кто уже юзал 2.5** (новые получают 404 «no longer available»).
- Наш ключ старый → работает. Решили оставить (отдельные квотные бакеты free-tier),
  router сам пропустит при 404. **Пересмотреть после 2026-10-20.**
- `gemini-2.5-flash-image` (nano-banana): по Firebase release notes shutdown 2026-10-02,
  но в каталоге Gemini API модель есть и лежит в `image_gen` хвостом — не трогали.

### Внешние индексы — сверка 2026-10-11 (freellm.sh, free-llm-api-resources, OR blog)

Разобраны три источника. Главный вывод: **списочникам доверять нельзя, всё проверялось вызовом** —
и половина «новинок» либо chat-only, либо требует баланса/подписки, либо уже мертва.

**[freellm.sh](https://freellm.sh/)** — живой индекс (163 модели, 18 провайдеров на 2026-10-11).
Полезен как навигатор, но статусы у него отстают (например, `openrouter/free` помечен
«Major outage», хотя жив; а `groq/compound` наоборот «Operational», хотя выключен 21.09).

**[cheahjs/free-llm-api-resources](https://github.com/cheahjs/free-llm-api-resources)** — 29k звёзд,
README генерится пайплайном из живых данных (править `src/README_template.md`, не README).
`curl` с нашего хоста отдаёт 404 (блокировка), браузер/поиск видят. Упоминает страницу `/cheapest/`.

**Upd 2026-12:** репозиторий удалён, 404 у всех. Живая альтернатива — [mnfst/awesome-free-llm-apis](https://github.com/mnfst/awesome-free-llm-apis) (15k звёзд).

**[OpenRouter blog «Free LLM APIs Compared»](https://openrouter.ai/blog/tutorials/free-llm-apis-compared/)**
(обновлён 2026-09-24) — 13 платформ. Уже устарел в двух местах: **GitHub Models** там живой
(закрыт 2026-07-30), **Cerebras** подан как free-tier (сейчас trial с картой, 402 у нас).
Trial-кредиты, которых у нас нет: Baseten $30, AI21 $10, Fireworks $1, Nebius $1 — разовые,
для конфига не интересны.

Что реально новое из всех трёх источников:

| Дверь | Статус 2026-10-11 | Что делать |
|---|---|---|
| **Zenmux `dots-studio/dots3-note-prev`** | ✅ **Добавлен** (`zenmux:dots3-note-prev`), проба 4.0s RU ok | Готов. Мультимодал: text+image+**video**+**audio** на входе, 393K ctx, reasoning |
| **Zenmux: ещё 6 моделей $0** (`ling-3.1-flash`, `agnes-2.5-flash`, `ling-3.0-tiny`, `atria-dawn-preview`, `ming-image-0.1-design(-layer)`) | ⚠️ 402 `reject_no_credit` | **$0, но требуют баланс > $0 как анти-абус** («no credits will be deducted»). Разовый депозит ~$1 на zenmux.ai открывает все шесть бесплатно |
| **OrcaRouter** (`orcarouter/free` + `z-ai/glm-5.3-flash-free`, `deepseek-v4-flash-free`, `tencent/hy3-free`, `hy4-preview-free`) | ⚠️ Нужен ключ `sk-orca-` (регистрация, без карты по докам) | Бесплатная дверь к **GLM-5.3-Flash** и free-роутер с difficulty-роутингом. `GET /api/free-package/public` — анонимный каталог free-id. Добавить после регистрации |
| **Free.ai** (free.ai) | ⚠️ Каталог `/v1/models` анонимный (503 модели: chat/code/TTS/STT/OCR/image/video/3d), но chat POST → 403/405 | Интересно TTS (kokoro, chatterbox, cosyvoice2) и OCR — но крошечные пулы (анон ~2.5-6K токенов/день, с email 30K). Нужен отдельный kind — не трогали |
| **OpenCode Zen free-модели** (`muse-spark-1.2/1.3-contributor-free`, `nemotron-3.5-lightning-free`, `ling-3.1-flash-free`, `mimo-v2.6-flash-free`, `step-5-preview-free`, `longcat-2.5-preview-free` …) | ❌ 403 `FreeTierError` | Free tier работает **только внутри клиента OpenCode**, внешнему HTTP отдаёт 403 (`exo-free` вообще 410 deprecated). kind `opencode` в конфиге остаётся без записей |
| **B.AI** (chat.b.ai: `glm-5.3-flash`, `deepseek-v4-flash`, `hy3`, `mimo-v2.5`, `qwen3.8-flash`) | ❌ web-chat, без API | Бесплатный GLM-5.3-Flash в браузере, для шлюза не годится |
| **Duck.ai** (claude-4.5-haiku, gpt-5.4-mini/nano, gemma-4-31b, gpt-oss-120b, mistral-small-4) | ❌ web-chat, без API | Приватный браузерный чат, some модели хостит Tinfoil.sh |
| **Arena** (`arena.ai/direct`) | ❌ web-chat, промпты раскрываются провайдерам | Не для шлюза |
| **KiosAPI** | ❌ `/v1/models` → 401 без токена | Источник сам пишет «skip until a key works» |
| **ClawLabs `free-ai-models`** | ℹ️ Discovery-фид | Живой JSON c OpenRouter `:free` + Pollinations — держать в закладках для Stage 1 |

**Отдельно про OpenRouter** (проверено каталогом и вызовами 2026-10-11): free-каталог — 19 моделей,
все либо в конфиге, либо отсеяны. Но **четыре наши `:free`-записи умерли** — исчезли из каталога и
отдают 404 «This model is unavailable for free»: `nex-n2.5-pro:free`, `nex-n2.5-mini:free`,
`ling-3.0-flash-fin:free`, `ling-3.0-flash-vl:free`. Выведены из цепочек 2026-10-11.
Ещё в каталоге есть, но не для нас: `thinkingmachines/inkling*:free` (gated на agentic-harness),
`inclusionai/ling-3.1-flash` (pricing 0/0, но 403 key-limit — фактически платная),
`nvidia/nemotron-3.5-content-safety:free` (guard), `google/lyria-*` (музыка).

### Что проверялось и НЕ добавлено (анти-галлюцинации)

- `mistral:mistral-code-latest`, `mistral-code-fim-latest` — **не новые модели**: alias'ы
  `codestral-2508`, который уже в конфиге (`codestral:codestral`). Identity-probe это подтвердил
  («Mistral Large» — Mistral вообще не называет себя честно, identity-gate на них бесполезен).
- `mistral:labs-leanstral-1-5(-1)` — Labs-модель (Lean-тюн от Mistral Small 4), 403
  `labs_not_enabled`: админ должен включить Labs в admin.mistral.ai/plateforme/privacy.
- `nvidia:deepseek-ai/deepseek-v4.1-flash` — **реально существует** (200, RU ок), но на NIM
  сейчас нестабилен: 2/3 проб упёрлись в таймаут 300s. Не класть в цепочки до стабилизации.
- `openrouter:thinkingmachines/inkling(:small):free` — 403 «only available on agentic harnesses»:
  OpenRouter пускает только клиенты из openrouter.ai/apps. Бесплатные, но не для шлюза.
- `openrouter:inclusionai/ling-3.1-flash` — 403 «Key limit exceeded»: pricing в каталоге 0/0,
  но фактически платная (за лимитом ключа). Free-detection каталога OpenRouter врёт.
- `openrouter:nvidia/nemotron-3.5-content-safety:free` — guard-модель (отвечает «User Safety: safe»).
- `nvidia:nvidia/ising-calibration-1.5-31b` — VLM для калибровки квантовых экспериментов.
- `cerebras:qwen-3.8-27b` — 402 «Payment required»: Cerebras ушёл в платный, free-тир закрыт.
- `gemini-omni-1.1-flash`, `gemini-omni-flash-preview` — существуют, но free-квота либо
  исчерпана, либо мизерная: 429 на всех пробах. Перепробовать со свежей квотой (00:03 PT).
- `zai:glm-5.3-flash` / `glm-5.3-flashx` — **платные** ($0.15/$0.50 и $0.37/$1.25).
  ⚠️ always-thinking: наш kind-дефолт `thinking: {type: disabled}` на них даёт 400 —
  если добавлять, нужно `extra_body: {"thinking": {"type": "enabled"}}` в записи.
- `zai:glm-4.6v-flash` — бесплатный vision, но 429 «temporarily overloaded» на всех пробах;
  та же модель уже есть через `zenmux:glm-4.6v-flash`.
- `nvidia:moonshotai/kimi-k2.6`, `nvidia:writer/palmyra-*` — каталог NIM устарел: 404 на вызове.
- `google/lyria-*` — генерация музыки, не chat.
- `antigravity-preview-*` (Gemini API) — «This model only supports Interactions API».

## Состояние провайдеров на 2026-10-27

Продолжение блока 2026-10-11. Триггер — `all providers failed on chain code` из-за
снятой с каталога Kilo free-модели. Полный разбор — в
[`model-refresh-2026-10-27.md`](model-refresh-2026-10-27.md); здесь коротко.

**Новый инструмент:** `uv run python scans/liveness_sweep.py [--chain code] [--kind kilo]`
— шлёт крошечный запрос каждому чат-провайдеру из конфига и раскладывает по статусам
(`ok` / `empty` с ретраем на 1200 токенов / `http_404` / `http_401` / …). Ловит ротацию
каталога пачкой, без identity-пробы.

### Вычищено (15 записей, все дали 404/410 на живом вызове)

`openrouter:nemotron-3-super-free` (→ `openrouter:nemotron-3-ultra-free`),
`openrouter:nex-n2.5-pro|mini:free`, `openrouter:ling-3.0-flash-fin|vl:free`,
`openrouter:apodex-1.1-mini:free` (снят через 16 дней после добавления),
`ovhcloud:qwen3-32b` (→ `ovhcloud:llama-3.3-70b`), `ovhcloud:qwen3-coder-30b`
(→ `kilo:north-mini-code`), `groq:qwen3.6-27b`, `groq:compound`, `groq:compound-mini`,
`nvidia:nemotron-3-super` (→ `nvidia:nemotron-3-ultra`), `nvidia:kimi-k3`,
`nvidia:deepseek-v4-flash`, `nvidia:deepseek-v4-pro`.

### Kilo: каталог ротировался, двери переставлены

- `nvidia/nemotron-3-super-120b-a12b:free` → 404 → `kilo:nemotron-3-ultra`
  (`nvidia/nemotron-3-ultra-550b-a55b:free`, identity совпала).
- `stepfun/step-3.7-flash:free` → 404 (остался платный `stepfun/step-3.7-flash`).
  В `code` вместо неё `kilo:north-mini-code`, в `reasoning_quality` — `kilo:nemotron-3.5-lightning`.
- Добавлены: `kilo:north-mini-code`, `kilo:dots-3-note`, `kilo:nemotron-3.5-lightning`,
  `kilo:nemotron-3.5-super-vl` (все проверены маркерным промптом).
- Free-модели Kilo с `429 upstream temporarily rate limited` (lfm-2.5, flint-v1.0,
  xing4.0, laguna-xs) — не берём, пока не появится ёмкость.

### OrcaRouter — ключ есть, free-модели ждут GitHub

См. §21. Пока все пять чат-моделей отвечают `429 free_rate_limited` (анти-абьюз:
нужен привязанный «не новый» GitHub-аккаунт). Записи стоят в хвостах `chat` и `code`.

### Аккаунтные двери (не ротация — ключи и квоты)

| Провайдер | Код | Причина |
|---|---|---|
| SiliconFlow | 403 | «please complete identity verification before use» |
| HuggingFace | 402 | «no remaining credits» (инференс больше не бесплатный) |
| SambaNova | 401 | ключ отозван |
| DeepSeek direct | 402 | `Insufficient Balance` |
| OpenAI | 401 | ключ невалиден/просрочен |
| Cerebras | 402 | trial только с картой |
| FreeTheAi | 530 | Cloudflare origin error, лежит весь сервис |
| Gemini | 429 | дневная free-квота (в свипе — из-за моих же проб) |

### Что проверялось и НЕ добавлено

Stage 1 дал 37 кандидатов, Stage 2 — **0 подтверждённых**: `zai:glm-4.5/4.6/4.7` на
identity-промпт отвечают «I am Gemini» (silent routing), `mistral:*-code-latest` —
алиас Mistral Large, `cerebras:*` 402, `sambanova:*` 401, `thinkingmachines/inkling*`
и `lyria-*` 403, `nvidia:step-5-preview` / `minimax-m3.1-flash` — таймаут/пусто.

## Платные расширения (опционально)

Ниже — одноразовые или recurring платные действия с непропорционально большим профитом на лимиты.

### OpenRouter — $10 депозит → 20× квоты

**Что делает**: однократный пополнение на $10 поднимает 50 RPD → **1000 RPD** на все `:free` модели (DeepSeek R1/V3.2, Llama 4 Maverick/Scout, Qwen3 235B, GLM-5 `:free`, Kimi K2 `:free`, MiniMax M2 `:free`, Qwen3-Coder 480B `:free`).

**Как**: *Settings* → *Credits* → пополнить любую сумму ≥ $10. Сами $10 остаются на балансе и тратятся только если ты явно вызовешь платную модель. Для `:free` — это просто unlock лимита.

**После депозита**: в `config.yaml` обновить `rpd: 50` → `rpd: 1000` на всех позициях с `kind: openrouter`.

### xAI Grok — $25 signup + $150/мес recurring

- **Регистрация**: https://console.x.ai (phone verify)
- **Signup**: $25 кредитов на 30 дней
- **Data-sharing program**: opt-in на sharing → $150/мес recurring (обновляется пока включено, требует минимум $5 spend за период)
- **Зачем**: Grok 4.1 Fast — уникальный **2M context window**, никто больше такого не даёт
- **В конфиг**: нужен `kind: xai` провайдер (OpenAI-compat endpoint `https://api.x.ai/v1`). **Пока не реализован** в neurogate.

### Alibaba Qwen Singapore — 1M токенов × десятки моделей на 90 дней

- **Регистрация**: https://accountclient.alibabacloud.com/intl (требует телефон и карту, +966 работает)
- **Регион критичен**: Singapore. Endpoint `https://dashscope-intl.aliyuncs.com/compatible-mode/v1`. US/HK/EU версии free quota не дают.
- **Квота**: 1M токенов **на каждую модель** на 90 дней → десятки моделей × 1M = десятки миллионов токенов суммарно. Флагманы: `qwen3-max`, `qwen-plus`, `qwen-flash`, `qwen3-coder-plus`, `qwen3.5-plus`.
- **Privacy**: официально «will never use your data for model training», данные в Сингапуре.
- **После 90 дней**: paid-only.
- **В конфиг**: `kind: dashscope` — нативно поддерживается, см. секцию #15 выше для деталей.

### DeepSeek direct — 5M signup credits + off-peak 50-75%

- **Регистрация**: https://platform.deepseek.com (phone verify)
- **Signup**: 5M токенов + 7-14 дней без rate limits
- **Off-peak**: 16:30-00:30 UTC — **50% скидка на V3, 75% на R1**. Годится для batch-задач, не для realtime-чата.
- **Privacy-блокер**: данные хранятся в Китае, политика допускает использование для обучения → **не использовать с PII**.
- **В конфиг**: `kind: deepseek` — нативно поддерживается, см. секцию #14 выше для деталей.

### Anthropic Claude direct — $5 signup

- **Регистрация**: https://console.anthropic.com (phone verify)
- **Signup**: $5 кредитов на 30 дней после phone verify
- **Зачем**: единственный способ добавить frontier Claude Sonnet/Opus в цепочку без Bedrock/Databricks
- **Нюанс**: Anthropic API не OpenAI-compat — нужен отдельный `kind: anthropic`. В neurogate **пока не реализован**.

### Claude CLI — через подписку Claude.ai без API-ключа

Если у тебя уже оплачена подписка **Claude.ai Pro/Max** и установлен **Claude Code**, neurogate может ходить в Opus/Sonnet/Haiku через локальный `claude -p` — никакого Anthropic API-ключа не нужно, расход идёт из подписочной квоты.

**Когда брать:**
- Локальная разработка: подписка уже оплачена, хочется чтобы и пет-проекты на neurogate ходили через неё.
- Не нужны streaming / tool calling / vision (v1 ограничение).
- Готов мириться с ~0.4–1с холодным стартом `claude` процесса на каждый запрос.

**Когда НЕ брать:**
- Продакшен на VPS — `claude` бинаря обычно нет, провайдер авто-скипнется.
- High-volume / latency-sensitive — каждый запрос форкает Node-процесс.
- Нужны streaming / tools / vision — провайдер их не поддерживает (router автоматически отскочит на следующего в chain).

**Setup:**

1. Установи Claude Code — https://docs.claude.com/en/docs/claude-code
2. Авторизуйся: `claude /login` (откроет браузер, залогинит через claude.ai). Токен сохранится в `~/.claude/` и переживёт ребут.
3. Smoke test:
   ```bash
   claude -p "say hi" --output-format json | jq .result
   ```
   Должен вернуть строку с приветствием.
4. (Опц.) если бинарь не в `PATH` — пропиши абсолютный путь в `NEUROGATE_CLAUDE_CLI_PATH=` в `.env`.

**Использование в neurogate:**

```bash
# Прямой выбор модели:
curl -s http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"claude_cli:opus","messages":[{"role":"user","content":"привет"}]}'

# Через chain `local` (opus → sonnet → haiku фоллбэк):
curl -s http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"привет"}]}'
```

**Ограничения v1 (намеренно):**
- **Text-only**: streaming, tool calling, vision — не поддерживаются. Router пре-флайт перенаправит запросы с `stream:true` / `tools:[...]` / image-content на следующего провайдера в chain.
- **`temperature` и `max_tokens` игнорируются** — `claude -p` их не принимает. Если тебе важна детерминированность через `temperature=0` — этот провайдер не подойдёт.
- **Каждый запрос — отдельный subprocess**: ~0.4–1с cold-start (форк Node-процесса), плюс собственно генерация. Не для high-volume.
- **Квота подписки не видна neurogate** — `rate_tracker` считает локальные RPM/RPD из YAML (по умолчанию 30/500 для Opus), реальный остаток квоты Claude.ai не виден до получения 429.
- **Multi-turn flattening**: история сообщений сериализуется в `Human:/Assistant:` транскрипт и отправляется как единый prompt. На длинных диалогах качество может проседать сильнее чем при native messages API.

**На сервере (VPS) ничего настраивать не нужно** — если `claude` не установлен, все три `claude_cli:*` записи и chain `local` пропустятся на старте с понятной записью в логе (`skipping claude_cli:opus : claude binary not found`).

#### Подключить `claude_cli` на VPS (headless, без браузера на сервере)

Если хочешь чтобы `model=local` работал и с прод-сервера тоже (квота подписки тратится одна — общая с ноутом):

**1. Установить Claude Code:**

```bash
# нужен Node 18+ — на Ubuntu 24.04 обычно уже есть
npm install -g @anthropic-ai/claude-code
claude --version   # → 2.x.x
```

**2. Сгенерировать long-lived OAuth token из подписки** (не интерактивный `/login`, а специальный headless-режим):

```bash
claude setup-token
```

CLI откроет URL вида `https://claude.ai/oauth/authorize?…`. Скопируй URL из терминала → открой в браузере **на ноуте** → залогинься в claude.ai → подтверди → CLI на сервере напечатает токен:

```
✓ Long-lived authentication token created successfully!
sk-ant-oat01-yA6U85mCJsuJN7...

Use this token by setting: export CLAUDE_CODE_OAUTH_TOKEN=<token>
```

**Токен показывается ровно один раз** — скопируй сразу. Действует 1 год, можно ротировать тем же `claude setup-token` (старый автоматически инвалидируется).

**3. Положить токен в `/opt/neurogate/.env`** (или куда у тебя `EnvironmentFile=` systemd-юнита):

```bash
echo "CLAUDE_CODE_OAUTH_TOKEN=sk-ant-oat01-…" >> /opt/neurogate/.env
chmod 600 /opt/neurogate/.env  # на всякий
```

**4. Подвох под systemd:** если у тебя стоит `ProtectHome=yes` (как в шаблоне `neurogate.service` из docs), `/root/.claude/` будет скрыт от subprocess и `claude -p` молча вернёт пустой stdout. Neurogate поймает `claude_cli:* server error: invalid JSON: b''`. Лечение — переопределить `HOME` на путь внутри `ReadWritePaths`:

```ini
# В /etc/systemd/system/neurogate.service, в секции [Service]:
Environment=HOME=/opt/neurogate
```

И `mkdir -p /opt/neurogate/.claude && chmod 700 /opt/neurogate/.claude` перед рестартом — `claude` будет писать туда session-state.

**5. Перезапустить:**

```bash
systemctl daemon-reload
systemctl restart neurogate
journalctl -u neurogate -n 30 --no-pager | grep -iE "claude_cli|chain local"
# должно показать: chain local: claude_cli:opus → claude_cli:sonnet → claude_cli:haiku
```

**6. Smoke с сервера:**

```bash
TOKEN=$(grep ^NEUROGATE_API_TOKEN= /opt/neurogate/.env | cut -d= -f2)
curl -s -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"reply with OK"}]}' \
  http://127.0.0.1:8765/v1/chat/completions | jq .choices[0].message.content
# → "OK"
```

**Цена ошибки:** квота подписки одна на всё. Если на проде идёт боевой трафик через `model=local`, он будет конкурировать с твоим локальным Claude Code за тот же лимит (Pro ~$20/мес-эквивалент токенов, Max в 5× больше). Не подключай `local` в дефолтные chains (`chat`/`code`/`quality`) на проде — оставь явный opt-in, как сейчас.

### OpenAI direct — единоразово $5 ради бесплатной модерации (text + image)

**TL;DR — зачем подключать OpenAI вообще:** ради **бесплатной модерации**. Текстовая (`text-moderation-latest`) и multimodal text+image (`omni-moderation-latest`) у OpenAI **бесплатны навсегда** и качественнее всех альтернатив. Платные модели ($0.05–$10 per 1M токенов) — опционально, если иногда понадобится высокое качество в `paid` chain. **На бесплатные chat / embed / image-gen цепочки OpenAI подключать не нужно** — у Groq / Gemini / Z.ai лимиты щедрее и без депозита.

**Регистрация:**

- https://platform.openai.com (Google / Microsoft / email)
- https://platform.openai.com/api-keys → *Create new secret key*
- **ENV**: `OPENAI_API_KEY` (для бесплатной модерации) и опционально `OPENAI_API_KEY_PAID` (для paid-моделей; можно тот же ключ — разделение нужно лишь чтобы случайно не сжечь baseline-баланс)

**Критично — почему без $5 ничего не работает:**

На Free tier (без привязанной карты) OpenAI режет **все** запросы через `429 Too Many Requests` с `type: invalid_request_error` — **включая бесплатную модерацию**. Это не rate-limit моды, это аккаунт-уровневая блокировка. В ответе нет ни одного `x-ratelimit-*` хедера — это диагностический признак, что блок именно account-level, а не лимит модели. Лечится только депозитом.

**Депозит — единоразово $5:**

1. https://platform.openai.com/settings/organization/billing/overview → *Add payment details*
2. Введи **`5`** в *Initial credit purchase* (минимум).
3. ⚠️ **Снять галочку *Automatically add credits when your balance runs low***. По умолчанию она включена. Если оставить — карта будет молча докидывать $5 каждый раз когда баланс упадёт. Это главная ловушка для тех, кто хотел «только бесплатно».
4. Подтвердить (банк может попросить 3DS).
5. За 1-5 минут Tier поднимается `Free` → `Tier 1`, лимиты на moderation вырастают с 3 RPM до ~500 RPM.

**Где следить за лимитами и расходом:**

- **Rate limits per model** (RPM/RPD/TPM): https://platform.openai.com/settings/organization/limits — таблица с текущим тиром и лимитами по каждой модели. Полезно проверить после оплаты, что Tier действительно поднялся до 1.
- **Usage (расход токенов и запросов):** https://platform.openai.com/usage — графики по дням/моделям, что именно сжигало баланс. Здесь же видно, что moderation идёт нулевой строкой.
- **Billing & balance:** https://platform.openai.com/settings/organization/billing/overview — текущий остаток депозита, история платежей, настройки auto-recharge.

**Стратегия использования $5:**

- **Основной use-case (бесплатно):** модерация — `omni-moderation-latest` (text+image, 13 категорий) и `text-moderation-latest` (legacy text-only, 7 категорий) **не списываются с баланса**. $5 просто лежат бессрочно.
- **Опционально (платно):** редкие вызовы `paid` chain через `gpt-5-mini` для случаев когда бесплатные провайдеры упёрлись или не справляются с качеством. При умеренном трафике $5 хватает на месяцы.
- **Не подключать:** chat / embed / image_gen цепочки — у бесплатных провайдеров (Groq / Gemini / Z.ai / Cohere / Voyage / Cloudflare / Pollinations) лимиты на порядки больше.

**Бесплатно после депозита:**

| Модель | Что делает | Цена |
|---|---|---|
| `omni-moderation-latest` | Text + image moderation, 13 категорий, native scores | $0 / $0 |
| `text-moderation-latest` | Legacy text-only, 7 категорий | $0 / $0 |

В neurogate реализованы как `kind: openai_moderation` в [config.py:118](../src/neurogate/config.py#L118), провайдер [`OpenAIModerationProvider`](../src/neurogate/providers.py#L3205). Обе уже в дефолтных цепочках `moderation` и `moderation_image`.

**Платные модели — опциональный subset для `paid` chain (используя `OPENAI_API_KEY_PAID`):**

| Модель | Цена in/out (per 1M) | Когда нужна |
|---|---|---|
| `gpt-5-mini` | $0.25 / $2.00 | Основной paid-fallback. Уже добавлен во вторую позицию `paid` после Claude Opus. |
| `gpt-5-nano` | $0.05 / $0.40 | Если нужен ультра-дешёвый paid-fallback. На простых запросах хватает. |
| `gpt-4.1-mini` | $0.40 / $1.60 | **1M контекст** — для длинных документов / RAG. Подключать только если упираешься в context window других моделей. |
| `whisper-1` | $0.006/мин | STT-fallback после Groq Whisper. Только если делаешь транскрипцию серьёзных объёмов. |

**Не брать:** `o3` (есть `o4-mini` в 4× дешевле), `dall-e-3` (устарел против `gpt-image-1`), `gpt-4o` / `gpt-4o-mini` (`gpt-5-mini`/`nano` дешевле и не хуже), `text-embedding-3-small/large` (Voyage даёт 200M tok permanent free на каждую модель — OpenAI embeddings подключать смысла мало), `gpt-image-1` (Kandinsky / YandexART лучше на фотореализме, см. отдельную заметку).

**В конфиге:** OpenAI-нативный endpoint `https://api.openai.com/v1` — `kind: openai` для chat (`gpt-5-mini` и др.), `kind: openai_moderation` для модерации. Конкретные провайдеры см. в [config.yaml](../config.yaml) (`openai:moderation`, `openai:text-moderation`, `openai:gpt-5-mini`).

## После получения ключей

1. Скопировать: `cp .env.example .env`
2. Вписать ключи в `.env` (пустые строки neurogate просто пропустит — провайдеры без ключа исключаются из цепочки)
3. Запустить: `uv run neurogate`
4. Проверить, какие провайдеры реально доступны: `curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8765/v1/models`

Если провайдер упирается в 429 — neurogate автоматически перейдёт к следующему. Если все упали — вернётся HTTP 502 `upstream_exhausted` (на free-тирах в сумме с 1 ключа это ~20-25k сообщений/сутки, так что до потолка надо постараться).

## Если что-то не работает — как сообщить о баге

Без следующих данных мы не можем отделить баг шлюза от проблемы провайдера / твоего соединения / клиента, и фикс затягивается на дни. Скинь всё одним сообщением:

### Чек-лист (минимум)

- [ ] **Что произошло** — одна-две фразы. Что должно было быть, что получилось вместо.
- [ ] **Скриншот или видео** — обязательно. На скрине должно быть видно: само сообщение об ошибке, время, и (если применимо) URL/endpoint.
- [ ] **Текст ошибки целиком** — копи-паст, не пересказ. Если приложение режет текст — скрин консоли / network tab из DevTools.
- [ ] **Когда произошло** — точное время с часовым поясом (например, `2026-05-09 14:32 МСК`). Это нужно чтобы найти запись в логах.
- [ ] **Что делал до ошибки** — последовательность действий. Например: «открыл Cursor → задал вопрос про код → пошёл стрим, на 3-й секунде оборвался». Или: «отправил длинный документ через Continue → сразу 502». **Воспроизводится повторно или один раз?**
- [ ] **Тип соединения**:
  - Wi-Fi (домашний роутер / офис / публичный)
  - мобильный интернет (4G/5G)
  - смешанно (когда переключался с одного на другое — отметь)
- [ ] **Провайдер/оператор**:
  - для мобильного: МТС / Мегафон / Билайн / Tele2 / Yota / другой
  - для домашнего: Ростелеком / МТС / Билайн / ТТК / Дом.ру / другой
  - если за VPN — **обязательно укажи**, какой VPN и какая страна выхода
- [ ] **Город** (грубо — Москва / СПб / регион / зарубежье). Не для слежки, а потому что некоторые провайдеры блокируют upstream-эндпоинты только в части регионов.
- [ ] **Какой клиент** и его версия:
  - Cursor / Claude Code / Codex / OpenCode / Continue / Cline / curl / собственный скрипт / браузер
  - версия (например, `Cursor 1.4.2`)
- [ ] **Какая модель / chain** была запрошена — посмотри в настройках клиента, поле `model:`. Например: `auto`, `chat`, `deepseek:reasoner`, `paid`.

### Желательно (если можешь)

- **Request ID** — если ошибка вернулась с шлюза (HTTP-ответ), там в headers должен быть `x-request-id`. Скинь его — найдём конкретный запрос в логах за миллисекунды.
- **Скрин Network tab** браузера или вывод `curl -v` — видны заголовки и точный путь.
- **Размер промпта** — короткий вопрос или длинный документ на 50K токенов? Длинный context часто выявляет баги, которых нет на коротком.
- **Stream или non-stream** — обычно стрим по умолчанию, но некоторые клиенты выключают.

### Шаблон сообщения

Скопируй и заполни:

```
Что произошло:
Скриншот/видео:  (приложить файл)
Текст ошибки:
   <вставить текст>
Когда: 2026-05-09  HH:MM МСК
Что делал до:
Воспроизводится: да / нет / иногда
Соединение: Wi-Fi / мобильный
Оператор:
VPN: нет / да (страна: ...)
Город:
Клиент: ... версия ...
Модель/chain:
Request ID:
```

### Почему мы спрашиваем про оператора

neurogate за собой держит 15+ upstream-провайдеров (Groq, Cerebras, SambaNova, Gemini, OpenRouter, DeepSeek, …). Часть из них **блокируется или режется на уровне отдельных российских операторов** — эта блокировка не от шлюза, а от твоего ISP. Признаки: connection reset / timeout / SSL handshake fail на конкретный домен. На разных операторах живут разные подмножества upstream'ов:

- МТС иногда режет HuggingFace и часть Cloudflare-эндпоинтов
- Мегафон блокирует часть Google IP-блоков → Gemini нестабильна
- Ростелеком блокирует часть международного трафика по DPI
- Из мобильного интернета бывает странный SNI-фильтр

Без информации про оператора мы будем час крутить логи в поисках бага в коде, которого нет.
