# BitSurgeon: процесс стройки Mark LXXXV

**Дата:** 2026-11-22 · **Площадка:** lab server (3× Tesla V100-PCIE-32GB) · **Статус:** инфраструктура доказана, научное ядро в замкнутом контуре доводки

---

## 0. Исходная точка

В папке проекта лежал единственный файл — «Аудит и Архитектура BitSurgeon.md» (868 КБ, ~5.2k слов, 20 встроенных PNG, 72 источника): внешний deep-research аудит концепта BitSurgeon в стиле «инженерный аудит Тони Старка». Вердикт документа: **9/10 за попадание в боль, 4/10 за физику исходной реализации**.

**Концепт:** открытый CLI-компилятор послойной смешанной точности GGUF. Сжимает дообученную/MoE модель 14B–35B под *реальный* лимит VRAM (веса + KV-кэш + compute buffer + драйвер), выдаёт 100% стоковый GGUF + `recipe.yaml` + статистически честный агентский паспорт деградации.

**Семь трещин исходного дизайна (по документу):**
1. «Однопроходный KL на Colab T4» физически невозможен: M×T = 1176–2688 полных прогонов → 56–558 часов.
2. Аддитивный рюкзак завышает совместные потери на 71–376% (неаддитивность).
3. KLD слепа в «тихой зоне» (ρ→0 вблизи бейзлайна); первым рушится whether-to-call; паспорт на 100 задачах статистически ничтожен.
4. Бюджет файла ≠ VRAM: KV-кэш 32K FP16 у 32B = 8 GiB (53% T4); тихий fallback делимости QK_K=256; асимметрия скорости ядер.
5. Модели 2026 — MoE/SSM/MTP, а не плотные трансформеры 2024.
6. Экономика «35–55% экономии» — ложь; реально 1–9%; выигрыш только в суб-4-бит и доменной калибровке.
7. Свой Rust-упаковщик GGUF и candle — оверинжиниринг; стоковые бинарники + одна C-функция.

**Чертёж Mark LXXXV:** шесть этапов, полиглот Rust + Python/PyTorch + стоковый llama.cpp, замкнутый контур автокоррекции (провал ворот → топ-5 тензоров на уровень выше → пересчёт DP).

---

## 1. Верификация первоисточников (фоновый агент, 45 вызовов инструментов)

| Источник | Статус | Что подтверждено / исправлено |
|---|---|---|
| kmix, preprints.org 202610.1935 («Ranking Is Enough») | **ЧАСТИЧНО** | fdiag 16k токенов, DP на сетке 1/16 bpw <0.5 с, −15–40% KLD, 1–9% размера, FP32 lm_head (bf16-пол ~1e-4), разброс 11–12% на 1.7B — подтверждено. **НЕ найдено:** стриминг-схема, пики 4.18/4.83 GiB, T4-тайминги 2–3.4 мин / 56–558 ч (kmix работал на 3090 Ti, модели ≤8B). Это инженерные проекции документа из битого источника №8. |
| llamap, llama.cpp discussion #31549 | **ПОДТВЕРЖДЕНО** | 1 backward pass, 128 сэмплов, `ggml_quantize_chunk` byte-identical, 26–32 GB VRAM на 8B, dense llama/qwen3, корреляции 0.998/0.93/0.95, экспорт `--tensor-type-file`. Солвер там Lagrangian+greedy, не DP. |
| log-headroom, arXiv 2607.12266 («Saturation Makes Quantization Error Additive») | **ПОДТВЕРЖДЕНО с оговоркой** | Формула f(S)=c(1−∏(1−aᵢ)), b=−ln(1−aᵢ), 85–93% дисперсии, ≤2% misordering, 71–376%, MoE-выигрыши 17–37%. **Оговорка:** режим W4A4 NVFP4 {16,8,4} бит, НЕ GGUF weight-only → перенос = экстраполяция, потолок c калибровать. Пример «+91.6% на 48 слоях» в paper отсутствует (реально median 203%). |
| llama.cpp master | **ПОДТВЕРЖДЕНО** | `--tensor-type-file` существует. Реальный fallback: Q4_K→Q5_0, Q5_K→Q5_1, Q6_K→Q8_0, Q2_K/Q3_K→Q4_0, **IQ→IQ4_NL** (не Q4_0), затем F16. |

**Независимая арифметическая сверка документа (программно):** блок Qwen3-32B = 487.6M параметров; 8192 токена → 80.0 MiB/слой × 64 = 5.00 GiB; KV 32K FP16 = 8.00 GiB; BF16 32B = 61.09 GiB; fwd+bwd @20 TFLOPS = 81 с; SE 3.46–4.74 п.п., CI ±6.8–9.3; 1.35/2.33 bpw из бюджетов 5.15/8.90 GiB; −27.3% скорости IQ4_XS. **Всё сходится до знака** — проекции физически честные, но не замеры.

---

## 2. Что построено

### Rust CLI `bitsurgeon` (src/, 31/31 unit-тестов на Windows и Linux)

| Модуль | Содержание |
|---|---|
| `gguf.rs` | zero-copy mmap парсер GGUF v3 (все 13 типов метаданных, массивы), инвентарь тензоров, защищённые тензоры (роутер MoE, shared experts, ssm_out, embeddings), MTP-детектор, per-layer SWA-паттерны |
| `quant.rs` | 22 формата, bpw всегда кратен 1/16 (ключ к целочисленному DP), блоки/делимость 256/32, зеркало тихих fallback, штрафы ядер по бэкендам (CUDA/Metal/Vulkan/CPU-AVX/ARM-Kleidi, I-кванты на Kleidi = запрет) |
| `vram.rs` | VRAM = веса + GQA/SWA KV-кэш (F16/Q8_0/Q4_0, per-layer sliding window) + compute buffer (эвристика, помечена ESTIMATE) + драйвер; тесты воспроизводят бюджеты T4 из аудита |
| `solver.rs` | log-headroom трансформация, точный целочисленный DP MCKP (ceil-веса → гарантия feasibility, гранулярность адаптивная ≤32768 состояний), greedy-repair остатка бюджета, 3 профиля (quality/speed/long-ctx). Тест: DP = brute-force на 5 бюджетах |
| `recipe.rs` | recipe.yaml (SHA-256 источника через крейт sha2, VRAM-план, флаги запуска, оговорки), tensor-type-file с экранированными точками |
| `stats.rs` | точный McNemar (binomial log-space), TOST с предупреждением о мощности, churn (drops/leapfrogs). Тест воспроизводит пример аудита: −0.6 п.п. прячет 17.6% churn |
| `main.rs` | команды `preflight`, `solve`, `export` (стоковый llama-quantize + **потэнзорная верификация**), `certify` (три раздельных паспорта) |

### Python-воркер (worker/bitsurgeon_worker/)

- `stream.py` — стриминг fdiag: Phase A (no_grad, границы на SSD, imatrix-хуки Σx²), FP32 lm_head чанками → g_L, Phase B (обратный проход по одному блоку, несёт g-вектор через слои, fdiag += grad², параллельный `ggml_quantize_chunk` + деквантизация + взвешенная ошибка S=Σ F·(ΔW)²). ThreadPoolExecutor (ctypes отпускает GIL), параллелизм ограничен 4 GiB на dq-копии.
- `ggml_ffi.py` — ctypes к libggml-base: `ggml_quantize_chunk` + потиповые `dequantize_row_*` (в ggml 1.0 убраны из публичного заголовка, но экспортируются).
- `calib.py` — окна токенов, детерминированный сплит 60/20/20 calib/search/held-out.
- `cli.py` — точка входа `bs-fdiag` / `python -m bitsurgeon_worker.cli`.

### Скрипты (scripts/)

`lab_setup.sh` (окружение user-local), `download_model.sh` (curl + safetensors-верификация), `pipeline.sh` (HF→GGUF→fdiag→imatrix→preflight→solve×3→export+verify→стоковые бейзлайны), `bench.sh` (tok/s + KLD), `equal_size.sh` (рецепт при весе стокового Q4_K_M), `floor_test.sh` (изоляция гипотезы полом меню), `passport.py` (llama-server + tools + certify + авто-бамп ≤2 итераций), `divergence.py` (Divergence@32), `make_tool_tasks.py` (160 задач), `imatrix_to_legacy.py`, `gen_synth_model.mjs`, цепочки `run_*_when_ready.sh`.

---

## 3. Лаборатория

**lab server (реальность, не память):** 3× Tesla V100-PCIE-**32GB** (в памяти было 16), 246 GiB RAM, 64 ядра (Xeon Gold 6130 @ 2.1GHz — старый Skylake, это важно для скорости квантования), 298 GB свободно, CUDA 12.4, GCC 13.4/15.2.

- Окружение user-local без sudo: `~/bitsurgeon/{.venv (Python 3.12, torch 2.6.0+cu124, transformers 5.24), llama.cpp (ggml 1.0.0, build e300919, sm70), bs-src, models, work}`; Rust 1.100 через rustup.
- **Чужие процессы не тронуты:** pid 66415 (~7 GB на каждой GPU) и aave-scanner Абзала (свой venv в ~/aave-scanner).
- **lab server-2 недоступен:** publickey denied и для lab user-2, и для lab user через jump. Не тратим время.
- **Сеть:** HF Xet-загрузчик huggingface_hub встаёт намертво (0 KiB/s) при живом CDN → замена на `curl -C - --retry` (11 MiB/s). Модели Qwen3-1.7B (3.8G) и Qwen3-8B (16G) скачаны и верифицированы через safetensors.
- Tailscale SSH check mode потребовал одной авторизации пользователя по ссылке — после этого доступ стабилен.

---

## 4. Хронология и убитые баги

1. Разведка: Tailscale check mode → авторизация пользователем → сервер открыт.
2. Rust-ядро локально: 20 тестов → 25 (stats + вырожденный случай TOST с нулевой дисперсией). DP floor-веса могли переполнить байтовый бюджет → **ceil-веса + repair**.
3. Реальный GGUF Qwen2.5-0.5B Q4_K_M: **стоковый файл содержит Q5_0 в 133 тензорах** (ne0=896, тихий fallback Q4_K→Q5_0) — префлайт зеркалит точно, ловушка аудита подтверждена на живом файле.
4. Установка окружения на сервере фоном (nohup), сборка llama.cpp под sm70 (~15 мин).
5. Воркер: `load_state_dict(assign=True)` подменял параметры **CPU-тензорами** → явный `device=` во всех 5 вызовах.
6. Node-патч не матчил Python f-строки (искал JS-шаблоны) → layer-вызовы остались без device → второй краш; исправлено Edit-ом.
7. `ggml_dequantize_row` исчез из API ggml 1.0 → потиповые экспортируемые `dequantize_row_*`.
8. Однопоточный `ggml_quantize_chunk`串行 по 9 форматам = затык Phase B → ThreadPoolExecutor; затем ограничение параллелизма памятью (8 dq-копий embeddings = до 20 GB).
9. Самописный SHA-256 (~15 MB/s) хешировал полный 4 GB GGUF **минутами на каждый solve** → крейт sha2 (весь solve 0.45 с). Локальный тест на 32 MB-заголовке это скрыл.
10. `nohup` внутри `&&` в backgrounded-compound умирал от SIGHUP при закрытии ssh → nohup снаружи.
11. transformers 5.x: rotary без device-аргумента, `dtype=` вместо `torch_dtype`, слой возвращает тензор.
12. tied/untied: head-grad терялся для tied; untied output.weight скорился весами embedding (неверный тензор); lm_head уходил в meta ДО скоринга → порядок исправлен.
13. ggml 1.0 флаги: `-fit` → `-fitt/--fit-target` (default off); llama-bench без `-c` (контекст через `-d/--n-depth`); perplexity не принимает `-lm`; JSON-поля `avg_ts/n_prompt/n_gen`.
14. **74 GB бомба:** base-logits для KLD пишет fp16 log_probs на каждый токен → полный wikitext = ~74 GB; ограничено `--chunks 20` (~1.5–3 GB).
15. `head -3` в grep срезал KLD-секцию (PPL печатается первой) → перезамер.
16. Unscored linear дефолтился в F16 из контейнера → **Q8_0 независимо от формата источника** (иначе embeddings съедают 52% equal-size бюджета).

---

## 5. Замеры и результаты (Qwen3-1.7B, V100, ctx 8192, Q8_0 KV, FA on)

### Конвейер
| Этап | Замер |
|---|---|
| fdiag forward 28 слоёв, 4599 токенов | 7 с, пик **2.33 GiB** |
| fdiag полный (Phase B ~20 с/слой, 8 воркеров) | 558 с, пик 7.16 GiB |
| solve DP (196 групп, 27950 состояний) | **24 мс** |
| export + верификация | **311/311 тензоров byte-for-byte по recipe, ноль тихих fallback** (во всех трёх успешных экспортах: quality, equal-size, floor-q3_k) |
| 8B forward 36 слоёв | 32 с, пик **4.65 GiB** (заявка «≤5 GiB» подтверждена на 8B) |
| 8B Phase B | ~75–140 с/слой (старый Xeon + IQ-кванты с imatrix), пик 16.89 GiB |

### Качество (KLD vs F16, wikitext-2 test, 20 chunks)
| Модель | Размер | Mean KLD ↓ | PPL | PPL vs base |
|---|---|---|---|---|
| F16 base | 3.79 GiB | 0 | 18.31 | — |
| BitSurgeon quality (~10.8 bpw) | 2.55 GiB | **0.0034** | 18.80 | +2.7% |
| стоковый Q4_K_M | 1.19 GiB | 0.100 | 20.77 | +13.4% |
| стоковый Q3_K_M | 1.00 GiB | 0.484 | 25.40 | +38.7% |
| **BitSurgeon equal-size (5.03 bpw)** | 1.19 GiB | **0.268** ✗ | 20.35 | +11.1% |
| BitSurgeon equal-size, пол Q3_K | 1.19 GiB | 0.200 ✗ | 19.58 | **+6.9%** |

*Провенанс: размеры — `stat` файлов; KLD/PPL — `llama-perplexity --kl-divergence` (Mean KLD, Mean PPL(Q)/Mean PPL(base), wikitext-2 test, 20 chunks); tok/s — `llama-bench -o json` (avg_ts). Все значения перепроверены программно против логов сервера 2026-11-22 ~11:52 UTC.*

### Скорость (llama-bench, depth 8192, p512/n128, r3)
| Модель | pp tok/s | tg tok/s |
|---|---|---|
| BitSurgeon quality | **5695** | 157.5 |
| стоковый Q4_K_M | 5418 | 188.8 |
| стоковый Q3_K_M | 5422 | 191.7 |

### Агентский паспорт (160 tool-задач, reasoning off, temp 0)
- whether-to-call / which-tool / JSON-valid: base 100% → quant 100%, **churn 0**, McNemar p=1.0 (ожидаемо для почти lossless recipe ~10.8 bpw; настоящий тест деградации — 8B @ 5 GiB).
- Divergence@32 (40 промптов, greedy): mean **0.19**, p90 0.81, max 1.0 — хаотическое расхождение траекторий даже при KLD 0.003; ровно почему документ требует траекторные метрики, а не только KLD.

---

## 6. Equal-size провал: диагноз и план лечения

**Факт:** при равном размере (1282417120 vs 1282439552 байт) наш DP-рецепт дал KLD **0.268 против 0.100** стокового Q4_K_M — в 2.7 раза хуже. PPL при этом лучше (20.35 vs 20.77): топ-токены сохраняются, едут хвосты распределения.

**Причина 1 — MSE-прокси слепа в тихой зоне.** DP аллоцирует по fdiag-weighted-MSE (S=Σ F·(ΔW)²) и насыпал 102/196 тензоров в Q2_K/IQ3_S/IQ2_XXS, поверив, что они «робастные». MSE недооценивает реальный вклад суб-4-битных форматов в KLD. Пол меню Q3_K улучшает KLD до 0.200 и PPL до +6.9%, но не чинит полностью. Это материализовавшаяся ловушка «тихой зоны» из аудита.

**Причина 2 — embeddings вне оптимизации.** Unscored embeddings фиксировались Q8_0 = 0.62 GiB = **52% equal-size бюджета**; сток тратит на них меньше и отдаёт слоям больше бит. Структурный баг аллокации.

**Причина 3 — шумная калибровка.** 9 окон / 4599 токенов против kmix-овских 16k и рекомендации 2000+ последовательностей.

**План (task #9):**
1. Скорить token_embd И output.weight (tied — оба одним head-grad) → embeddings входят в DP с полом Q6_K.
2. Пере-fdiag на 16k токенов.
3. **2-opt доводка против реальной совместной KLD** на search-сплите (llama-perplexity --kl-divergence) — предписанный документом замкнутый контур, без которого DP — слепок по прокси.
4. Калибровка потолка c log-headroom на своих замерах (экстраполяция с W4A4 не валидирована).

**Правило:** никаких выигрышных заявлений и публикаций, пока equal-size не пройден.

---

## 7. Раунд 3: исторические вердикты (2026-11-22; часть отозвана в §11)

- **ИСТОРИЧЕСКИЙ ВЕРДИКТ, ОТОЗВАН:** тогда 1.7B объявлялся equal-size победой bs-refix 0.0783 против stock 0.1000. Fresh imatrix-fair stock на том же held-out дал 0.063826; актуальный итог — в §11.
- **8B суб-4 — KLD win, но не clean win:** honest F_emb + split-полы + 2-opt дали held-out **0.092275**; fresh stock IQ3_S на том же held-out **0.098711**. Наш файл 3,766,563,968 B против 3,789,665,408 B, поэтому это не equal-byte. `token_embd @ IQ3_S` byte-identical; Laplace prior 11.7% массы F_emb. Исходный bs-quality проигрывал (0.1717); speed-профиль +8.3% tg / +11.3% pp ценой KLD 0.187.
- diff_recipe: embeddings+output 1117.4 MiB (наши Q8_0) против 741.9 MiB у IQ3_S; 72% наших тензоров суб-4 включая 2-битные Q2_K/IQ2_XXS (92% параметров).
- **α_t измерены (KLD_uniform/ΣS):** IQ3_S 179, Q3_K 338, Q4_K 489, **Q2_K 581** (×3.2 к IQ3_S), IQ2_XXS KLD расходится → штрафной α=3×max. Выпуклый log-headroom + α_by_format перерешают 8B @3.52 GiB.
- BFCL v4: первый прогон был сломан харнессом; после исправлений real off N=1524 дал **134 drops / 3 leapfrogs**, whether-to-call 85.1%→76.5%, live_irrelevance 78.4%→65.0%. Reasoning-on: 85 drops / 81 leap, JSON-valid 15 drops / 5 leap. AST (JSONL possible_answer + simple_python + raw schemas) и margin parser (nested top_logprobs) исправлены; surgical replay идётся.
- 30B-A3B: MTP отсутствует; fused-MoE адаптер готов. **Kill Gate 18/18 GREEN**. Layer-probe: backward blk.47 **4.92 GiB**, FP32 lm_head **9.93 GiB**, cpu_score **264 с/слой**. Полный fdiag завершён: 338 scored tensors, 144 expert tensors, 0 NaN, f16 579 tensors / 61.10 GB, imatrix 676 tensors. Safetensors удалены после валидации, диск 115 GB. `unseen_mass_frac=3.16%` — предупреждение (ниже 10–30%); token_embd защищён полом IQ3_S. Prior ratios в текущем прогоне не записывались.
- memdbg: пик 16.59 GiB = embed+lm_head 4.64 GiB жили в Phase B + грады головы 4.64 → принудительное `.data=empty(0,meta)`. **FP16 Kill Gate КРАСНЫЙ:** ρ=0.9808 (<0.998), zero_frac +0.0002 → 30B на BS_F32=1.
- Инфраструктура: PID-защита setsid/pidfile, `--probe-vram` измеряет 0.15 GiB (эвристика была 0.38), byte-identity gate 9 форматов IDENTICAL с нормализованным imatrix, 31/31 Rust-тестов, все Python-скрипты компилируются.

---

## 8. Что было в работе (~15:30 UTC 2026-11-22; исторический срез)

- 2opt8b-final: KLD-guided 2-opt поверх cured floor-рецепта; финальный held-out вердикт впереди.
- bfcl-final8b: cured bs-2opt vs stock IQ3_S, off+on, ждёт 2opt.
- pipe30b-full: полный fdiag FP32+k_l → удаление safetensors → solve @15 GiB → held-out KLD против Q3_K_M/IQ3_XXS.
- surgical-replay: failed-only по сохранённым BFCL17 items, held-out recovery без повторного полного прогона.

---

## 9. Честные оговорки

- **Суб-4 8B пока НЕ выигрывает** у стокового IQ3_S; α-калибровка — тест гипотезы, не результат.
- **FP16 Phase B не допущен** (ρ<0.998, пик 16.59 GiB); продакшен и 30B используют FP32.
- **30B Kill Gate не пройден** до 18/18 IDENTICAL; полный fdiag и удаление шардов заблокированы.
- **BFCL-паспорт ещё не выпущен**; AST-раннер работает, но прогон 1524×2 модели×2 reasoning modes длится часы.
- CoT bloat и закон маржи ждут reasoning-on результатов BFCL; smoke-набор 160 задач объявлен нерепрезентативным.
- Релиз (HF, README, анонс) не начат; публикация только после held-out выигрыша и честного позиционирования.

## 10. Следующие шаги

1. Дождаться held-out вердикта calib8b (побить ли 0.1044 IQ3_S при 3.52 GiB).
2. Дождаться BFCL off+on: реальные провалы whether-to-call → failed-only → хирургический бамп → recovery на held-out.
3. Пройти Kill Gate 30B 18/18; затем полный fdiag FP32, удаление safetensors, equal-size @15 GiB.
4. Расследовать FP16-гейт отдельным memdbg (не на критическом пути 30B).
5. Только затем: релиз с честными цифрами и воспроизводимыми recipe.yaml.

---

## 11. Финальная сверка 2026-11-26: equal bytes, AST и 30B

### Исправленные старые заявления

- Rust suite: **31/31**, не 25/25.
- Qwen3-1.7B `bs-2opt` **не equal-size**: 1,287,639,520 B против fresh stock Q4_K_M 1,282,439,648 B (+5,199,872 B). `bs-refix` — 1,282,396,640 B, на 43,008 B меньше stock.
- На одном held-out split 1.7B: `bs-refix` mean KLD **0.078767**, `bs-2opt` **0.077135**, fresh stock **0.063826**. Stock выигрывает mean; BitSurgeon выигрывает tail p99.9 (2.548594 / 2.856949 против 3.168007). Заявление о равнозначной победе 1.7B отозвано. `bs-refix-fair` пересобран с тем же `imatrix16k.dat`, что stock: размер и KLD совпали с исходным `bs-refix`.
- BFCL `AST=True` ранее печатался ложно: checker получал OpenAI-обёртки и строку вместо `Language.PYTHON`, а исключения глотались. Исправлено на raw BFCL schemas + `Language.PYTHON`; JSON-valid и AST теперь раздельные метрики. Сохранённые ответы пересчитаны без нового инференса, AST errors = 0.
- Исторические BFCL margin-файлы невалидны: trigger был `<tool_call` без `>`, logprob логарифмировался повторно. Для 30B добавлены fail-fast на пустые/цензурированные early probes и проверка владельца порта.

### Qwen3-8B: строгий equal-byte кандидат

| Артефакт | Bytes | Held-out mean KLD | p99.9 KLD |
|---|---:|---:|---:|
| bs-2opt | 3,766,563,968 | 0.092275 | 1.768681 |
| fresh stock IQ3_S, та же imatrix | 3,789,665,408 | 0.098711 | 1.943436 |
| bs-2opt-equal (attention-funded, rejected) | 3,787,437,184 | 0.092232 | 2.118255 |
| bs-2opt-equal-ffn (final) | 3,788,584,064 | **0.094604** | **1.847103** |

Финальный FFN-кандидат финансирует 22,020,096 B пятью FFN upgrades, без padding; остаётся 1,081,344 B ниже stock. BFCL v4 на одинаковых 1924 task IDs: whether-to-call **85.291%** против stock **85.603%**, McNemar p=0.307; AST **80.875%** против **80.375%**; which-tool **99.500%** против **99.250%**; JSON-valid **99.875%** против **99.625%**. Attention-funded вариант дал 84.875% и p=0.0125, поэтому отклонён.

Финальный 8B benchmark: pp512 **1690.2 tok/s**, tg128 **66.0 tok/s**, np8 aggregate **111.7 tok/s**; stock — 1688.6 / 65.8 / 111.1 tok/s. FFN-кандидат: **399/399** тензоров совпадают с recipe.

### Qwen3-30B-A3B: equal-size и rescue

| Артефакт | Bytes | Held-out mean KLD | p99.9 KLD |
|---|---:|---:|---:|
| bs-equal | 14,711,812,032 | **0.033803** | **1.634370** |
| stock Q3_K_M, та же imatrix | 14,711,846,848 | 0.039547 | 2.312099 |
| stock IQ3_XXS, та же imatrix | 11,849,326,528 | 0.093837 | — |

Разница equal-size: **−34,816 B**. Экспорт: **579/579** тензоров совпадают с recipe. Imatrix SHA-256 внутри обеих stock provenance-записей и текущего файла: `2bee052b7f7a3e53485ce852c3d68502a2ad59dab1178697658aa9652fd9f2e0`.

Все шесть cluster/rescue ходов ухудшили search KLD (start 0.033414; rescue blk.0 0.034459; остальные 0.033989–0.037338), поэтому **ни один не принят**. Финальный cluster recipe идентичен equal recipe; `bs-cluster2opt.gguf` не создан.

BFCL v4 stratified N=800, reasoning off, canonical `32768/np4`, одинаковые 800 task IDs:

| Метрика | bs-equal | stock Q3_K_M | Paired p |
|---|---:|---:|---:|
| whether-to-call | 94.375% | 94.625% | 0.815 |
| which-tool | 98.125% | 98.750% | 0.453 |
| JSON-valid | 98.542% | 99.167% | 0.453 |
| AST-valid | 78.750% | 79.792% | 0.332 |

Обе модели эквивалентны F16 base по whether-to-call с margin ±2 p.p.; JSON-valid на both-called = 100%. Margin law: 534 uncensored пары, base std 6.902, bs c=0.732/b=3.063, stock c=0.729/b=4.442; обе идентифицируемы.

Reasoning on, те же 800 task IDs:

| Метрика | bs-equal | stock Q3_K_M | Paired p |
|---|---:|---:|---:|
| whether-to-call | 93.375% | 93.375% | 1.000 |
| which-tool | 99.583% | 98.750% | 0.125 |
| JSON-valid | 99.583% | 98.958% | 0.250 |
| AST-valid | 80.208% | 80.625% | 0.832 |

CoT length ratio quant/base: bs **0.975**, stock **1.013**; truncated think — 4 у обеих. Margin law: 800/800 uncensored, base std 1.379; bs c=0.730/b=−4.850, stock c=0.631/b=−7.081.

Benchmark: bs pp512 **1788.2 tok/s**, tg128 **82.11 tok/s**, np8 **128.6 tok/s**; stock — 1712.8 / 87.79 / 126.6 tok/s. Это pp/batch win и tg tradeoff, не универсальный speed win.

### Surgical autocorrection: отрицательные результаты

На immutable 610 held-out v2 (несбалансированный) восстанавливал 21/59 решений, но был +5,439,488 B к unbumped. Budget-neutral попытки не подтвердили перенос выигрыша: embedding downgrade восстановил 6/59, второй small-tensor вариант деградировал до 140 drops. Surgical budget-neutral не допускается в релиз.

### Убитые операционные дефекты

- Отсутствующий `base-holdout-f16.bin` при объявленном `base-logits-ready.json`: калибровщик не проверял return code и существование файла. Holdout пересоздан, валидатор исправлен.
- Коллизия helper-порта 8096 со stock BFCL: результаты невалидного neutral-запуска удалены; добавлены отдельный порт, pre-check и `proc.poll()` после health.
- `equal_size30b.sh` ждал маркер не в том логе; idle-waiter остановлен, последовательность восстановлена.
- Windows CRLF в `.sh` ломал `/bin/bash` (`pipefail\r`); все shell-скрипты нормализованы в LF.
- Первый 30B BFCL model-run стартовал с `65536/np8`; partial run остановлен, корректный F16 base cache сохранён, evaluation перезапущен с каноническими `32768/np4`.
- Release validator обнаружил старые recipe без `-fit` и YAML `on/off` booleans; launch metadata нормализованы кавычками и `-fit off`, GGUF не менялись. Imatrix выбирается по фактическому пути stock provenance, а не по приоритету расширения.

## Приложение: воспроизведение

```bash
# сервер lab server, всё в ~/bitsurgeon
bash pipeline.sh Qwen3-1.7B 16 8192 1     # полный конвейер
bash bench.sh Qwen3-1.7B 8192 1           # tok/s + KLD
bash equal_size.sh Qwen3-1.7B 1           # equal-size тест
bash floor_test.sh                        # изоляция полом меню
.venv/bin/python passport.py work/Qwen3-1.7B work/tool-tasks.jsonl

# финальные equal-byte/BFCL/release проверки 2026-11-26
BS_EQUAL_SUFFIX=-ffn BS_EQUAL_ROLES=ffn_down,ffn_up,ffn_gate .venv/bin/python scripts/equalize_8b.py
BS_EQUAL_SUFFIX=-ffn .venv/bin/python scripts/eval_equal8b_full.py
BFCL30B_LIMIT=800 BFCL30B_STRATIFIED=1 bash scripts/bfcl30b.sh
.venv/bin/python scripts/pack_release.py work release
.venv/bin/python divergence.py work/Qwen3-1.7B work/tool-tasks.jsonl

# локально (Windows): cargo test --lib (31/31), cargo build --release
# синтетика: node scripts/gen_synth_model.mjs testdata
```

**Артефакты на сервере:** `~/bitsurgeon/work/Qwen3-{1.7B,8B,30B-A3B}/` — model-f16.gguf, fdiag/{scores.json, imatrix.npz, run_meta.json}, recipe-{quality,speed,long-ctx,equal,floor-*}.yaml, tt-*.txt, bs-*.gguf, stock-*.gguf, bench-*.json, passport.json, pairs.json, divergence.json, base-logits.bin. Финальные кандидаты: `bs-refix-fair.gguf`, `bs-2opt-equal-ffn.gguf`, `bs-equal.gguf`.

**Память проекта:** локальный журнал состояний проекта — актуальное состояние, замеры, грабли и план.