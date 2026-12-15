# Проект: FlowScale-macOS (Rust + objc2-metal + ScreenCaptureKit)

## ЖЕСТКИЕ ПРАВИЛА ЭКОНОМИИ КОНТЕКСТА (24K LIMIT)
1. **КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО** запускать `find`, `glob` или сканировать дерево директорий `reference_cpp/`! Читай **ТОЛЬКО** те конкретные пути файлов, которые явно указаны в запросе пользователя.
2. Папка `reference_cpp/` — **строго READ-ONLY** (не изменять, не создавать и не удалять файлы внутри).
3. Выполняй **строго по одному модулю за сессию**. После изменений всегда запускай `cargo check` или `cargo test`.

## Технологический стек
- **Графика / Compute:** ТОЛЬКО `objc2-metal`, `objc2-quartz-core` (`CAMetalLayer`), `objc2-foundation`.
- **Захват экрана:** ТОЛЬКО `objc2-screen-capture-kit` (`SCStream`, `SCContentFilter`), `objc2-core-media`, `objc2-core-video`, `objc2-io-surface`.
- **Окна:** `winit` + `raw-window-handle`.
- **ЗАПРЕЩЕНО:** Устаревшие крейты `metal`, `cocoa`, `core-foundation`, `screencapturekit`.

## Правила работы с `objc2` и буферами
1. Используй `objc2::rc::Retained` и `objc2::runtime::ProtocolObject` (например, `Retained<ProtocolObject<dyn MTLDevice>>`).
2. Если `cargo check` ругается на сигнатуру метода в `objc2-*`, ищи реальное определение через `grep` строго в `~/.cargo/registry/src/`, а не в папке проекта.
3. Структура `FgCb` (`#[repr(C)]`, 48 байт) уже описана в `src/shaders/mod.rs` — переиспользуй её, не дублируй.

## Карта эталонного проекта `reference_cpp/` (точные пути)
- **Шейдеры (УЖЕ ГОТОВЫ в `src/shaders/*.metal` и проходят `cargo test`):** `reference_cpp/src/framegen/shaders/`
- **Настройки:** `reference_cpp/src/core/Settings.h`, `reference_cpp/src/core/Settings.cpp`, `reference_cpp/src/core/Profile.h`, `reference_cpp/src/core/Profile.cpp`
- **Математика и Pacer:** `reference_cpp/src/core/FlowMath.h`, `reference_cpp/src/core/PacerMath.h`, `reference_cpp/tests/math_tests.cpp`
- **Пайплайн FrameGen:** `reference_cpp/src/framegen/FrameGen.h`, `reference_cpp/src/framegen/FrameGen.cpp`
- **Главный цикл и статистика:** `reference_cpp/src/core/Engine.h`, `reference_cpp/src/core/Engine.cpp`, `reference_cpp/src/core/Stats.h`, `reference_cpp/src/core/Stats.cpp`

## Статус миграции
- [x] **Этап 1:** Все 5 шейдеров MSL (`src/shaders/*.metal`) + `FgCb` + тест компиляции на GPU M1 (`cargo test` проходит).
- [ ] **Этап 2:** Портирование `src/settings.rs` и `src/pacer.rs` + юнит-тесты из `math_tests.cpp`.
- [ ] **Этап 3:** Metal compute-пайплайн в `src/framegen.rs` (`objc2-metal`).
- [ ] **Этап 4:** Окно `winit` + `CAMetalLayer` + билинейный вывод в `src/presenter.rs`.
- [ ] **Этап 5:** Захват окон через `objc2-screen-capture-kit` (`src/capture.rs`) + сборка в `src/main.rs`.
