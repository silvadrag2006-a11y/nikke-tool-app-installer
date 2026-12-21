# Reverse: 1999 Companion Studio (`v2.0.0`) — Tiến Độ Phát Triển

> **Workspace chính thức:** `E:\reverse1999_studio` (cạnh Bluepoch client `E:\bluepoch\reverse1999_global\`)  
> **Mục tiêu:** Chuyển đổi toàn bộ dự án thành trình tra cứu & đồng hành chuyên biệt cho **Reverse: 1999 PC**, tự động bật và nhúng thẳng cửa sổ game vào Dashboard khi mở từ Launcher.

---

## Cập Nhật Chuyển Đổi Chuyên Biệt Reverse: 1999 (`v2.0.0`)
- [x] Di chuyển toàn bộ workspace (kèm `.git`, `.env`) sang `E:\reverse1999_studio`.
- [x] Rebrand `core/version.py` thành `Reverse: 1999 Companion Studio` (`2.0.0`).
- [x] Tinh gọn `ui/db_viewer.py` chỉ giữ `🌐 Web Hub` & `Arcanists` có ảnh chân dung.
- [x] Tinh gọn `ui/dashboard.py` bỏ multi-game selector & generic tools, thêm `_auto_embed_loop()` tự nhúng `Reverse: 1999`.
- [x] Tạo `tools/r1999_auto_launcher.py` + `install_startup_watcher.ps1` tự động mở Studio khi phát hiện cửa sổ `Reverse: 1999`.

---

## Lịch Sử Kiến Trúc Cũ (Tham Khảo)

> **Tài liệu tham chiếu:** [Làm Tool Auto NIKKE.pdf](file:///d:/nikke_tool_app/Làm%20Tool%20Auto%20NIKKE.pdf)  
> **Mục tiêu:** Xây dựng tool tự động hóa cho *Goddess of Victory: NIKKE* bản PC theo kiến trúc **External Vision + Input Simulation** (an toàn với ACE), tách lớp rõ ràng (Perception -> State Machine -> Decision/Scheduler -> Action/Watchdog), ưu tiên an toàn tài nguyên (Gem Guard) và dễ bảo trì khi game cập nhật UI.  
> **Ngày khởi tạo:** 2026-12-04

---

## Tổng Quan Trạng Thái Các Giai Đoạn

| Phase | Tên Giai Đoạn | Trạng Thái | Tiến Độ |
|---|---|---|---|
| **Phase 0** | Khởi tạo dự án, Môi trường & Kiểm chứng kỹ thuật PC | `Hoàn tất (Chờ test input nền)` | 95% |
| **Phase 1** | Hạ tầng lõi (Capture, Vision, OCR, Input, Incident Log) | `Hoàn tất` | 100% |
| **Phase 2** | Bộ công cụ bảo trì UI (`roi_calibrator`, `asset_cropper`) | `Hoàn tất` | 100% |
| **Phase 3** | Lõi điều phối (State Machine, Popup Interceptor, Watchdog, Hotkeys) | `Hoàn tất` | 100% |
| **Phase 4** | Các module Daily cơ bản (Outpost/Dispatch, Shop, Mail/Missions, Advise) | `Hoàn tất` | 100% |
| **Phase 5** | Các module Chiến đấu & Giới hạn ngày (Arena, Interception, Tribe Tower, Sim Room) | `Hoàn tất` | 100% |
| **Phase 6** | Đẩy tiến độ & Vét bản đồ (Campaign, Event Farm, Map Scavenger) | `Hoàn tất` | 100% |
| **Phase 7** | Bộ não tối ưu (Scheduler, Checkpoint, Reset Ngày, DAG Yield Planner) | `Hoàn tất` | 100% |
| **Phase 8** | Mở rộng thông minh & Giao diện (GUI Dashboard, Squad Advisor, Upstream Sync) | `Hoàn tất` | 100% |

---

## Chi Tiết Kế Hoạch & Checklist Từng Giai Đoạn

### Phase 0: Khởi tạo dự án, Môi trường & Kiểm chứng kỹ thuật PC
- [x] Tạo cấu trúc thư mục chuẩn (`config/`, `data/`, `assets/`, `core/`, `logs/`, `tools/`, `tests/`).
- [x] Thiết lập `requirements.txt` (Python 3.14.4 hiện có trên máy).
- [x] Cài đặt các thư viện phụ thuộc (`pip install -r requirements.txt` — đã chuyển sang `rapidocr>=3.0.0` + `onnxruntime>=1.24.0` cho Python 3.14).
- [ ] **Spike Test (Kiểm chứng bắt buộc trên game thật):**
  - [x] Xác nhận kích hoạt DPI Awareness (`per_monitor_v2` đã test OK qua `tools/spike_test_pc.py --skip-capture`).
  - [x] Test chụp cửa sổ NIKKE PC bằng WGC (`windows-capture`): bắt đúng cửa sổ `'NIKKE'` (`Client Area 1676x943`, WGC frame `1678x982` gồm viền + titlebar), ảnh sạch nét không bị cửa sổ khác che (`logs/spike_test_capture.png`).
  - [ ] Test gửi chuột/phím (`SendInput` foreground vs `PostMessage` background) để chốt cơ chế input thực tế game chấp nhận.
- [x] Khởi tạo `config/settings.json`, `config/pc_hotkeys.json`, `config/selectors_roi.json`, `config/profiles/default_daily.json` và bộ JSON Schema validator (`core/config_loader.py`).

### Phase 1: Hạ tầng lõi (Core Engine)
- [x] **Capture (`core/capture/window_capture.py`):** Tìm handle cửa sổ NIKKE PC, lấy `Client Area` rect, crop bỏ titlebar/viền, tự động scale về `1280x720`, hỗ trợ *Single Capture, Multi-ROI Slice* (`slice_roi`) và quy đổi tọa độ sang màn hình/client.
- [x] **Vision (`core/vision/matcher.py`):** Template matching (`cv2.matchTemplate`), kiểm tra chấm đỏ (HSV color mask), kiểm tra trạng thái nút sáng/tối (`check_button_active`), kiểm tra sai khác frame (`frame_diff_ratio`).
- [x] **OCR (`core/ocr/ocr_engine.py`):** Pipeline tiền xử lý (Crop -> Upscale -> Lọc sáng/Adaptive -> Threshold -> Morphology + Border Padding), hậu xử lý số & chữ, cơ chế On-Demand OCR + Cache theo pixel diff.
- [x] **Input (`core/input/controller.py`):** Click/drag có độ trễ ngẫu nhiên, hỗ trợ chế độ **Dry-Run**, hỗ trợ Foreground (`pydirectinput`) & Background (`PostMessageW`), phím nóng toàn cục (`F6`/`F7`/`F8`).
- [x] **Incident Logger (`core/watchdog/incident_logger.py`):** Tự động tạo gói sự cố (`raw_frame.png`, `annotated_frame.png`, `roi_crops/`, `incident.json`), giới hạn tần suất (30s) và dọn file cũ theo `keep_incident_days`.

### Phase 2: Bộ công cụ bảo trì UI (UI Maintenance Workbench)
- [x] **`tools/roi_calibrator.py`:** Live View (WGC) + Load PNG từ `logs/spike_test_capture.png` / `logs/incidents/`; vẽ/kéo thả/chỉnh từng pixel ROI (`Arrow` / `Shift+Arrow`); Live Test Bench (Template score, OCR output, Red Dot / Button active); lưu `selectors_roi.json` tự động tạo bản backup `.bak.json`.
- [x] **`tools/asset_cropper.py`:** Nạp frame trực tiếp từ game (WGC) hoặc file PNG; Zoom 6x kèm snap nhanh từ ROI có sẵn; chuẩn hóa tên `[tinh_nang]_[loai]_[ten_mo_ta].png`; self-check điểm khớp `>= 0.95` ngay sau khi lưu.
- [x] Thu thập bộ ảnh mẫu & ROI nền tảng đầu tiên cho **Lobby** (`lobby_anchor_nav.png`, `lobby_btn_*`, `common_indicator_gem.png`, `outpost_red_dot`, `gems_amount`, `credits_amount` — tất cả đạt `score=1.0000`). Còn các màn con (Outpost/Advise/Arena/Sim Room...) sẽ cắt tiếp khi có ảnh chụp từng màn.

### Phase 3: Lõi điều phối, Bảo vệ & Phím tắt
- [x] **State Machine Base (`core/state_machine/base.py`):** Định nghĩa `BaseStateMachine`, `BotContext`, `StateStepResult`, tích hợp tự động `PopupInterceptor -> Watchdog -> handle_state`.
- [x] **Popup & Alert Interceptor (`core/state_machine/popup_interceptor.py`):** Phân loại 4 nhóm popup (`AD_PROMO`, `SAFE_REWARD_CONFIRM`, `GEM_SPEND_WARNING`, `NETWORK_OR_MAINTENANCE`), ưu tiên chặn tuyệt đối tiêu Gem khi `block_gem_spending=true`.
- [x] **Watchdog & Recovery (`core/watchdog/watchdog.py`):** Giám sát State Timeout, Stall/Static Frame, No-Op Loop, Ping-Pong Transition; can thiệp 4 cấp kèm Circuit Breaker chuyển sang `SAFE_HALTED` + lưu incident.
- [x] **Hotkey Engine (`core/input/hotkeys.py`):** Ánh xạ hành động ngữ nghĩa (`ACTION_NEXT_STAGE`, `ACTION_SKIP_DIALOGUE`, `ACTION_TOGGLE_COVER`, `ACTION_BACK_OR_PAUSE`) qua `config/pc_hotkeys.json`.

### Phase 4: Các module Daily cơ bản (Ít rủi ro, giá trị cao)
- [x] **Outpost & Dispatch (`core/modes/outpost.py`):** Nhận thưởng Outpost Defense, Wipe Out (chỉ lượt miễn phí đầu tiên, chặn Gem), nhận & gửi lại nhiệm vụ Dispatch theo trọng số ưu tiên (`gem > recruit_voucher > core_dust > ...`).
- [x] **Shop & Friend/Missions (`core/modes/shop_claims.py`):** Nhận đồ Free / mua đồ Credit theo allowlist & mức dự trữ tối thiểu, khóa tuyệt đối Gem trên cả thẻ lẫn modal xác nhận; gửi/nhận điểm bạn bè & Batch Claim cuối phiên.
- [x] **Advise (`core/modes/advise.py`):**
  - [x] Tạo `data/advise_answers.json` + `tools/advise_db_helper.py` (search/add).
  - [x] Luồng `NIKKE_LIST` -> `ADVISE_DIALOGUE` (chờ hết typewriter) -> `ANSWER_SELECT` (RapidFuzz phân biệt cả biến thể/skin) -> `NEXT_CHECK` (đóng Rank Up an toàn).
  - [x] Fallback an toàn khi gặp Nikke mới chưa có trong DB (<70% fuzzy score -> chọn đáp án 1 + log `ADVISE_DB_MISS`).

### Phase 5: Các module Chiến đấu & Giới hạn ngày
- [x] **Arena (`core/modes/arena.py`):** Đọc CP đối thủ (Rookie 1 đội & Special Arena BO3 so sánh từng Team 1/2/3), nhận thưởng tích lũy, Refresh chỉ khi FREE, **Resource Guard chặn tuyệt đối nút đánh tốn Gem**, xử lý popup Rank Changed.
- [x] **Interception / Anomaly (`core/modes/interception.py`):** Chọn boss, ưu tiên Quick Battle, phân biệt nút đấu thật vs Mock Battle, hỗ trợ Early Exit khi đạt mốc stage mục tiêu.
- [x] **Tribe Tower (`core/modes/tribe_tower.py`):** Quản lý pool lượt chung giữa tháp tổng và tháp hãng, kiểm tra ngưỡng thâm hụt CP, xử lý thiếu chuỗi Burst ở tháp hãng, đánh dấu `COMPLETED_CAP` khi chạm trần.
- [x] **Simulation Room (`core/modes/simulation_room.py` & `data/sim_buff_priority.json`):** Chấm điểm Buff động (`W_base + W_stat*(1-penalty)^k + W_synergy - P_conflict`), xử lý kho đầy 8/8 (Replace vs Skip), ưu tiên ô Cure/Revive khi máu thấp/mất Burst, Quick Battle ở ô Normal.

### Phase 6: Đẩy tiến độ & Vét bản đồ
- [x] **Campaign (`core/modes/campaign.py`):** Tìm nhiệm vụ tiếp theo, so sánh Squad CP vs Recommended CP theo ngưỡng thâm hụt cho phép, tự bật AUTO (Aim/Burst), dùng phím `T` đánh thông chuỗi & `]` skip hội thoại, retry 1 lần khi Base Defense Time Over & nhận diện chuyển Chapter.
- [x] **Event Farm (`core/modes/event_farm.py`):** Hỗ trợ Quick Battle hoặc lặp màn farm tối ưu, chặn popup mua thêm vé bằng Gem khi hết vé.
- [x] **Map Scavenger (`core/modes/map_scavenger.py`):** Đọc bộ đếm `current/total` (`0/15`), thuật toán lia camera zic-zac (`GridCameraSweep`), nhận diện chạm biên (`Boundary Stall`), xử lý quái phụ/công tắc chặn đường (`OBSTACLE_RESOLVE`), blacklist tọa độ lỗi.

### Phase 7: Bộ não tối ưu (Scheduler, Checkpoint & DAG Planner)
- [x] **Priority Task Queue & Red-Dot Triage (`core/scheduler/planner.py`):** Phân tầng Tier 0–3, phân loại chấm đỏ (`URGENT_YIELD` / `POWER_SPIKE` / `BATCH_CLAIM` / `IGNORE_RED_DOT`).
- [x] **Session Persistence (`core/scheduler/session_state.py`):** Atomic write `logs/session_state.json` (`.tmp` + `os.replace`), khôi phục checkpoint giữa chừng & cooldown khi lỗi.
- [x] **Server Daily & Weekly Reset Handler:** Tính `server_cycle_id` & `server_week_id` theo `server_reset_hour_utc`, Reset Grace Window (60s quanh mốc reset) & tự động lưu summary ngày cũ vào `logs/summaries/`.
- [x] **Dependency & Yield Optimizer (`data/unlock_dependency_graph.json`, `main.py`):** Tính `Score(u)` động, kích hoạt *Backward Prerequisite Resolution* kèm *Unlock Attempt Budget* khi gặp màn/cấp độ bị khóa có khả năng mở ngay trong ngày.

### Phase 8: Mở rộng thông minh & Giao diện người dùng
- [x] **Desktop GUI (`ui/dashboard.py`):** Giao diện Dark Slate Tkinter (`ttk` styled) chạy tách luồng với `BotWorker` qua `queue.Queue`; Top Bar (Profile, Start/Pause/Stop/Emergency Stop, Status Badges, Gem Guard), Active State & Priority Queue, Live Mini-View (16:9), Log Stream có filter, Incident Feed (mở nhanh thư mục lỗi), Profile Manager & Squad Advisor modal.
- [x] **Squad Advisor (`core/squad_advisor.py`, `data/nikke_alias_map.json`, `data/community_comps.json`):** Chuẩn hóa alias/tên Nikke, đối chiếu Roster (`FULL_MATCH` / `SUBSTITUTABLE_MATCH` / `MISSING_CORE`), kiểm tra vòng xoay Burst I-II-III, phân bổ 3 đội không trùng lặp cho Special Arena, mặc định `Suggest-Only`.
- [x] **Upstream Sync (`tools/upstream_sync.py`):** Công cụ đồng bộ bán tự động tri thức (Advise DB, Alias Map) có sao lưu trước khi ghi và bảo vệ tuyệt đối các bản ghi `verified_local = true`.

---

## Nhật Ký Tiến Độ (Progress Log)

| Ngày | Nội Dung Thực Hiện | Kết Quả / Ghi Chú |
|---|---|---|
| 2026-12-04 | Đọc và phân tích toàn bộ tài liệu kiến trúc `Làm Tool Auto NIKKE.pdf` (35 trang); lập lộ trình 8 Phase và khởi tạo tệp theo dõi `PROGRESS.md`. | Hoàn tất bước lập kế hoạch. |
| 2026-12-04 | Hoàn tất **Phase 8**: `ui/dashboard.py` (Dark Slate GUI + Queue), `core/squad_advisor.py`, `data/nikke_alias_map.json`, `data/community_comps.json`, `tools/upstream_sync.py` + `tests/test_phase8_extensions.py`. | Toàn bộ 8 Phase kiến trúc đã hoàn thiện phần mềm & kiểm thử tự động. |
| 2026-12-04 | Phân tích 8 ảnh chụp mới trong `logs/` (`outpost`, `outpost_command_center_modal`, `command_center`, `advise_list`, `ark`, `simulation_room_hub`, `interception_hub`, `campaign_field`), cắt 22 asset (`score=1.0000`), cập nhật `selectors_roi.json` (9 màn hình) và xây dựng `tools/ui_tree_explorer.py`. | Toàn bộ `29 passed` trên `pytest`. |
| 2026-12-04 | Xây dựng `core/runner.py` (`LiveRunner` + `ScreenDetector` nối trực tiếp vào `BotWorker` & `main.py`), `core/updater.py` (Auto-Update từ GitHub Releases), nâng cấp `build/installer.iss` hỗ trợ nâng cấp đè (`CloseApplications`/`RestartApplications`) + `tests/test_runner_and_updater.py`. | Toàn bộ `32 passed` trên `pytest`. |
| 2026-12-05 | Chuyển đổi sang **Nền tảng Auto Đa Game (Universal Game Automation Studio)**: thêm `games/` (`template_pc_game`, `template_adb_emulator`), `core/game_manager.py`, `core/capture/adb_backend.py` (ADB giả lập Android), `core/flow_engine.py` (No-Code JSON Flow Engine), nâng cấp `ui/dashboard.py` (`+ New Game`, `Flow Editor`, chọn game) + `tests/test_multigame_platform.py`. | Toàn bộ `35 passed` trên `pytest`. |

---

## Lộ Trình Reverse: 1999 — Autonomous Self-Learning (`reverse_1999`)

> **Mục tiêu:** Mở rộng nền tảng đa game sang kiến trúc **tự khám phá → tự phân tích → tự sinh config → tự chơi → tự phục hồi** cho **Reverse: 1999 (PC Client, `pc_wgc`)** theo mô hình **Hybrid** (Local CV/OCR chạy nhanh mỗi tick + Vision LLM chỉ gọi khi gặp màn hình mới / event mới).

| Phase | Tên Giai Đoạn | Trạng Thái | Tiến Độ |
|---|---|---|---|
| **R1999-P1** | Nền tảng tự học (UI Knowledge Graph, Safety Guard, Scroll/Swipe Prober, Hybrid Analyzer, Explorer Bot, Profile `games/reverse_1999/`) | `Hoàn tất` | 100% |
| **R1999-P2** | Auto-Config Generator (từ UI Graph tự xuất `selectors_roi.json` & `flow.json` chạy thuần local + tách `core_ui.json` / `events/<event_id>.json`) | `Hoàn tất` | 100% |
| **R1999-P3** | Economy & Priority Planner (bảng `Input → Output`, phân loại `auto_farm` / `semi_auto` / `manual_or_guided` / `forbidden`, đọc thể lực, Daily/Wilderness/Replay loop) | `Hoàn tất` | 100% |
| **R1999-P4** | Roster Scanner, Team Advisor (nhập tri thức meta/guide) & Auto-Battle (thẻ bài/ghép sao/Ultimate khi chưa có Replay) | `Hoàn tất` | 100% |
| **R1999-P5** | Goal-Driven Character Upgrade Auto-Farmer (chọn nhân vật → đọc icon/nguyên liệu cần → tra nơi farm/craft/event shop → tự đi kiếm bằng phím tắt + `x4 Replay`) | `Lập kế hoạch` | 0% |

### Checklist R1999-P1 (MVP Tự Khám Phá & Tự Học)
- [x] Khởi tạo `games/reverse_1999/` (`game.json`, `safety_policy.json`, `selectors_roi.json`, `flow.json`, `graph/`, `knowledge/`).
- [x] `core/autonomous/ui_graph.py`: Đồ thị có hướng (node/edge), chữ ký perceptual hash + từ khóa OCR, lưu **scroll offset** cho vùng cuộn, tách đồ thị lõi và đồ thị event, tìm đường BFS, atomic write JSON.
- [x] `core/autonomous/safety_guard.py`: Phân loại rủi ro (`safe` / `caution` / `forbidden`), chặn từ khóa Summon/Gacha/Shop/Clear Drop/Reset/Delete/Purchase.
- [x] `core/autonomous/screen_prober.py`: Dò hotspot ứng viên (OCR + contour/edge + màu sắc) & thăm dò **swipe/scroll 4 hướng** có kiểm tra frame diff để phát hiện nút ẩn.
- [x] `core/autonomous/hybrid_analyzer.py`: Local CV+OCR fast path + adapter Vision LLM pluggable (offline fallback + hook Gemini/OpenAI HTTP).
- [x] `core/autonomous/explorer_bot.py`: Vòng lặp Dummy Explorer Bot an toàn (`dry_run=True` mặc định), ghi cạnh chuyển cảnh và tự gọi Analyzer khi gặp màn hình mới.
- [x] `tools/r1999_explorer_cli.py`: CLI chạy thử/kiểm tra đồ thị và test bằng `tests/test_r1999_autonomous.py`.
- [x] Kiểm thử `pytest -q`: `23 passed` (bao gồm 5 test mới cho `R1999-P1`).

### Checklist R1999-P2 (Auto-Config Generator & VLM Adapters)
- [x] `core/autonomous/config_generator.py`: Tự xuất `selectors_roi.json` và `flow.json` từ `UIGraph` (`core_ui.json` + optional `events/*.json`), tự động backup `.bak.json`, chỉ sinh rule cho hotspot `safe` (chặn tuyệt đối `forbidden` và `manual_or_guided`).
- [x] `core/autonomous/vlm_providers.py`: Adapter `GeminiVisionProvider` (đọc `GEMINI_API_KEY` từ env, nén JPEG để tiết kiệm token) & `OllamaVisionProvider` (local VLM tùy chọn).
- [x] Cập nhật `tools/r1999_explorer_cli.py`: hỗ trợ `--generate-config`, `--include-events`, `--provider none|gemini|ollama`.
- [x] Test bằng `tests/test_r1999_config_and_vlm.py` và xác nhận `pytest -q` (`26 passed`).

### Checklist R1999-P3 (Economy & Priority Planner)
- [x] Mở rộng `games/reverse_1999/knowledge/economy_seed.json` với `input_cost`, `output_rewards`, `daily_limit`, `supports_replay`, `mode_type`, `target_screen_id`.
- [x] `core/autonomous/economy_planner.py`: Chấm điểm ưu tiên động theo nhu cầu tài nguyên (`deficits`), phân bổ thể lực (`cellular_activity`), bỏ qua `forbidden`, chuyển `manual_or_guided` thành nhắc nhở, kèm đường đi BFS từ `UIGraph`.
- [x] Bảo mật `.env` (`.gitignore` + `.env.example` + `load_dotenv_if_present()` trong `vlm_providers.py`).
- [x] Cập nhật `tools/r1999_explorer_cli.py`: thêm `--plan`, `--stamina`, `--deficit`, `--event-active`.
- [x] Test bằng `tests/test_r1999_economy_planner.py` và xác nhận `pytest -q` (`28 passed`).

### Checklist R1999-P4 (Team Advisor, Card Battle AI & Live Demo Wiring)
- [x] Tạo `games/reverse_1999/knowledge/meta_teams_seed.json` và `roster_sample.json`.
- [x] `core/autonomous/team_advisor.py`: Chấm điểm đội hình theo meta archetype, độ đầu tư (Insight/Level/Portray) và khắc hệ Afflatus.
- [x] `core/autonomous/card_battle_ai.py`: Bộ chọn thẻ bài Incantation theo lượt (Ultimate, Heal khi máu thấp, ghép 2 thẻ cùng loại nâng sao, chọn AP tối ưu).
- [x] Nối cờ `--live`, `--recommend-team`, `--enemy-afflatus`, `--demo-battle` vào `tools/r1999_explorer_cli.py` để sẵn sàng chạy demo thật.
- [x] Test bằng `tests/test_r1999_team_and_battle.py` và xác nhận `pytest -q` (`30 passed`).

### Nhật Ký Reverse: 1999
| Ngày | Nội Dung Thực Hiện | Kết Quả / Ghi Chú |
|---|---|---|
| 2026-12-20 | Hoàn tất **R1999-P1**: profile `games/reverse_1999/`, gói `core/autonomous/` (`ui_graph.py`, `safety_guard.py`, `screen_prober.py`, `hybrid_analyzer.py`, `explorer_bot.py`), CLI `tools/r1999_explorer_cli.py`, test `tests/test_r1999_autonomous.py`. | `pytest -q`: `23 passed, 1 warning`. |
| 2026-12-20 | Hoàn tất **R1999-P2**: `core/autonomous/config_generator.py` (xuất `selectors_roi.json` & `flow.json`, merge event graph, backup `.bak.json`, chặn `forbidden`/`manual_or_guided`), `core/autonomous/vlm_providers.py` (`GeminiVisionProvider` đọc env `GEMINI_API_KEY`, nén JPEG tiết kiệm token + `OllamaVisionProvider`), nâng cấp `tools/r1999_explorer_cli.py`, test `tests/test_r1999_config_and_vlm.py`. | `pytest -q`: `26 passed, 1 warning`. |
| 2026-12-20 | Hoàn tất **R1999-P3**: thêm `.env` vào `.gitignore` + `.env.example` + `load_dotenv_if_present()`, mở rộng `economy_seed.json` (11 hoạt động `Input → Output`), viết `core/autonomous/economy_planner.py` (chấm điểm deficit, chia thể lực, gắn đường BFS, tách `forbidden` & reminder `manual_or_guided`), thêm `--plan` vào CLI, test `tests/test_r1999_economy_planner.py`. | `pytest -q`: `28 passed, 1 warning`. |
| 2026-12-20 | Hoàn tất **R1999-P4**: thêm `roster_sample.json`, `meta_teams_seed.json`, `core/autonomous/team_advisor.py`, `core/autonomous/card_battle_ai.py`, nối cờ `--live` (WGC capture dry-run), `--recommend-team`, `--demo-battle` vào `tools/r1999_explorer_cli.py`, test `tests/test_r1999_team_and_battle.py`. | `pytest -q`: `30 passed, 1 warning`. |
| 2026-12-20 | **Live Verification trên Reverse: 1999 PC thật:** sửa `load_dotenv_if_present()` (bỏ tiền tố `$env:`), chuyển mặc định sang `gemini-3.5-flash-lite`, thêm `_sanitize_box_norm()` & `_normalize_mode_type()` trong `hybrid_analyzer.py`, siết prompt VLM; xác nhận pass 1 (`used_vlm=True`, học `main_lobby` với `Mail` `(0.065, 0.275)`), pass 2 (`used_vlm=False`, 0 token), `--generate-config` xuất `48` ROIs + `2` rule an toàn (`Mail`, `Tasks`), chặn `2` nút `forbidden`. | `pytest -q`: `31 passed, 1 warning`. |
| 2026-12-20 | **Thám hiểm thật (`--live --execute --probe-scroll`) trên Reverse: 1999 PC:** tự click thật qua `SendInput` (an toàn, chặn `Bank`/`Summon`), tự swipe thăm dò vùng cuộn, khám phá **3 màn thật** (`main_lobby`, `weekly_activeness` cuộn `down/up`, `beginning_of_the_tale` cuộn `down`), **5 cạnh nối**, **145 hotspots**, `--generate-config` xuất **`143` ROIs & `12` rule local**. | Đã sẵn sàng mở rộng thêm màn hình bằng vòng lặp `--live --execute`. |
| 2026-12-20 | **Thám hiểm mở rộng 60 bước (`--allow-caution --backtrack-esc --max-no-new 10`):** tự khám phá **`10` màn hình thật** (`main_lobby`, `weekly_activeness`, `beginning_of_the_tale`, `item_details_mf_polarization`, `stage_select`, `wilderness`, `wilderness_main`, `puzzle_screen`, `shop_limited`, `storage_materials`), **`59` cạnh nối**, **`484` hotspots**, **`9` màn cuộn được**. `--generate-config` xuất **`8` màn, `377` ROIs, `17` rule local**, tự chặn **`107` vùng `forbidden`** & **`2` màn `manual_or_guided`**. Đồng thời tối ưu `ExplorerBot._next_safe_hotspot` (ưu tiên `vlm` trước `red_dot`/`contour`) và sửa `no_new_streak` chỉ tính khám phá thực (màn mới / cạnh khác màn / hướng cuộn mới). | `pytest -q`: `32 passed, 1 warning`. |
| 2026-12-20 | **Escape Escalation 3 tầng trong `r1999_explorer_cli.py`:** tự thoát kẹt ở `streak=3` (`ESC`), `streak=6` (bấm nút `Back`/`Close`/`Home` đã học hoặc góc trên trái), `streak=8` (reset pan + double `ESC`), trước khi dừng hẳn ở `streak > 10`. | Đã kiểm chứng cú pháp `py_compile`. |
| 2026-12-20 | **Tích hợp nút `🤖 Auto-Explore` & modal điều khiển trực tiếp vào `ui/dashboard.py`:** chọn Provider/Model (`3.5-flash-lite`, `hydrogen`, `neon`, `argon`, `carbon`, ...), checkbox an toàn/thăm dò, `Max Steps`/`Max No-New`, log stream trực tiếp, các nút `Start Explore`, `Stop`, `Generate Config`, `Graph Summary`, `Economy Plan`, `Recommend Team`. | `py_compile` OK, `pytest -q`: `32 passed, 1 warning`. |
| 2026-12-20 | **Bố cục `🖥 Snap 1v1` & `↩ Restore` trong `ui/dashboard.py`:** tự đo work area màn hình bằng Win32 `SPI_GETWORKAREA`, xếp cửa sổ game thật ở **góc trái 62% chuẩn 16:9** (không dùng `SetParent` để tránh đen màn hình/crash Unity/DX), Dashboard lấp kín **38% bên phải full-height**, cửa sổ `🤖 Auto-Explore` tự khớp vào **khoảng trống dưới game** nếu đủ chỗ. | `py_compile` OK, `pytest -q`: `32 passed, 1 warning`. |
| 2026-12-20 | **Nhúng trực tiếp cửa sổ game (`ui/window_embedder.py` + `📌 Embed Game` / `↩ Detach`):** tạo khung `GAME VIEWPORT` bên trái trong **1 cửa sổ Dashboard thống nhất**, dùng Win32 `SetParent` + **auto-scale chuẩn `16:9`** theo sự kiện `<Configure>`, tự `Detach` an toàn trả lại parent/style/vị trí gốc khi bấm `Detach` hoặc tắt app, fallback sang `Snap 1v1` nếu bị chặn quyền. Sidebar phải gọn cố định `470px`, không cắt nút. | `py_compile` OK, `pytest -q`: `32 passed, 1 warning`. |
| 2026-12-20 | **Lưu tri thức khoanh vùng thật + `F8` Kill Switch + Inline Tab `🤖 Auto-Explore`:** lưu `games/reverse_1999/knowledge/annotated_zones.json` (điểm xuất phát `main_lobby`, `Cellular Activity` / `Enter Show` / `Crew`, carousel tệp cha-con `The Roots of the Tale`, 9 mode gameplay dưới đáy), khóa cứng hũ `Clear Drop x60` (`screen_only: activity_refill`) trong `safety_policy.json` + `SafetyGuard`, thêm **phím tắt `F8` toàn cục** (`GetAsyncKeyState(0x77)`) trong `r1999_explorer_cli.py`, tích hợp thẳng **`🤖 Auto-Explore`** làm Tab 1 trong sidebar (bỏ cửa sổ rời) và gom nút template cũ vào tab `⚙ Tools`. | `py_compile` OK, `pytest -q`: `32 passed, 1 warning`. |
| 2026-12-20 | **Lưu bản đồ phím tắt chính thức (`knowledge/keybindings.json`):** ghi nhận `Key Prompt = ON`, đường dẫn `main_lobby -> profile_drawer -> settings_key_settings`, vùng vuốt ngang tab (`Home page`, `The Three Doors`, `Battle`, `Wilderness`) & cuộn dọc danh sách phím; đã nạp phím xác nhận (`F1`, `F2`, `` ` ``, `E`, `Q`, `B`, `Enter`, `W`, `C`, **cấm tuyệt đối phím `S` Summon**). | Sẵn sàng ưu tiên bấm phím thay chuột & quét tiếp các tab còn lại. |
| 2026-12-20 | **Lưu danh mục Goal Items (`knowledge/goal_items.json`) & bổ sung `R1999-P5`:** định nghĩa rõ mục tiêu kiếm đồ (`clear_drop`/`unilog` bảo vệ không tiêu, `sharpodonty`, `dust`, `psychube_exp`, `insight_materials`, `resonance_materials`, `event_currency`) + pipeline tương lai chọn nhân vật → đọc icon đồ yêu cầu → tự farm bằng `x4 Replay`. | Đã bám sát lộ trình `PROGRESS.md`. |
| 2026-12-20 | **Routine tự quét sạch `Settings -> Key Settings` (`tools/r1999_keysettings_learner.py` + nút `⌨ Learn Keys`):** tự bấm qua từng tab, cuộn dọc hết từng danh sách phím (dừng khi `diff < 0.015` 2 lần liên tiếp), vuốt ngang mở thêm tab ẩn, tự phân loại rủi ro & ghi thêm phím cấm vào `never_press_keys`, hỗ trợ `--hwnd` (game nhúng) & phím dừng khẩn cấp **`F8`**. | `py_compile` OK, `pytest -q`: `32 passed, 1 warning`. |
| 2026-12-20 | **Gói Hardening chống lặp chết (`core/autonomous/session_guard.py` + tích hợp CLI):** trần thời gian (`--max-runtime-sec 600`), trần VLM (`--max-vlm-calls 40`), phát hiện **Ping-Pong** (`recent_actions` + blacklist phiên), phát hiện **đơ khung hình** (`static_streak`), kiểm tra **cửa sổ sống & đủ kích thước** (`is_window_healthy`), `SafeHotkeyRegistry` (luôn chặn `never_press_keys`), và ghi log phiên vào `logs/explore_sessions/*.jsonl`. | `pytest -q`: `34 passed, 1 warning`. |
| 2026-12-20 | **Quan sát thật trực tiếp (`live_observe_now.png` + 10 bước có `SessionGuard`):** chụp thật popup `Sharpodonty` (`Inventory: 1394K`, `Resource - Mintage Aesthetics -> Go`), nâng đồ thị lên **`23` màn hình, `101` cạnh, `1194` hotspots, `14` màn cuộn** (chỉ tốn `3` VLM calls). Bắt được lỗi thực tế **`ESC` ở lobby mở popup thoát → bấm `Confirm`**, đã khóa cứng **`exit/quit/leave game/return to title`** & **chặn vĩnh viễn `confirm` trên `popup`/`notice_popup`**. | `pytest -q`: `34 passed, 1 warning`. |
| 2026-12-20 | **Stress-test 15 bước + fix gốc rễ `contour` lách luật:** nâng đồ thị lên **`28` màn hình, `113` cạnh, `1556` hotspots, `17` màn cuộn** (chỉ **`3`** VLM calls), xuất **`25` màn, `1392` ROIs, `77` rule local**. Bắt được bug **`contour_2` trùng tọa độ `Confirm`** trên `notice_popup` & swipe thừa ở `title_screen`/`cutscene`. Đã khóa triệt để trong `ExplorerBot` (cấm `contour`/`red_dot` trên popup, chặn mọi hotspot chồng lấn `IoU > 0.25` với vùng `forbidden`, bỏ swipe trên `SKIP_SCROLL_PROBE_TYPES`). | `pytest -q`: `35 passed, 1 warning`. |
| 2026-12-20 | **Kiểm chứng 10 bước sau fix (sạch 100%):** không văng `title_screen`, không lách `contour_2`, tự chặn `rehome_screen` (`shop`) & `BACKTRACK ESC`. Đồ thị đạt **`32` màn hình thật, `122` cạnh nối, `1721` hotspots, `17` màn cuộn** (chỉ **`4`** VLM calls); `--generate-config` xuất **`28` màn, `1520` ROIs, `80` rule local**, chặn **`201` vùng `forbidden`** & bảo vệ **`5` màn `manual_or_guided`**. | Đã ổn định cao để mở rộng tiếp nhánh **`Enter Show` / `Resource` / `Insight` / `Crew`**. |
| 2026-12-20 | **Khóa cứng Whitelist điểm xuất phát `main_lobby` + tách tuần tự Click/Swipe:** nối `load_whitelist_boxes()` từ `annotated_zones.json` vào `ExplorerBot` (ở `main_lobby` **chỉ** bấm `Enter Show` & `Crew`, bỏ qua `Wilderness`/`Friends`/`Notice`/...); nâng cấp `_live_click` (`move → 0.12s → down → 0.06s → up → 0.25s`) & `_live_swipe` (`move → 0.10s → kéo mượt → giữ 0.12s → up → 0.30s`). | `pytest -q`: `36 passed, 1 warning`. |
| 2026-12-20 | **Audit chất lượng Observer/Analyzer trên `core_ui.json` + fix gốc rễ phình hotspot:** phát hiện `main_lobby` phình `261` hotspots (`180` `red_dot`s), `profile_drawer` bị gộp nhầm do `max_hamming=8`, trùng nhãn VLM (`Mail`×3), `keywords: []` do chưa gắn `ocr_fn`, `83` self-loops / `39` cạnh thật, phân loại nhầm `storage_materials`/`rehome_screen` → `shop`. Đã vá `hybrid_analyzer.py`: siết `max_hamming=5`, giới hạn `max_hotspots_per_node=45`, bỏ nạp rác `red_dot`/`contour` trên fast-path, lọc trùng nhãn VLM. | `pytest -q`: `37 passed, 1 warning`. |
| 2026-12-20 | **Tích hợp Neural Network xếp hạng ưu tiên (`core/autonomous/action_policy_nn.py`):** MLP thuần NumPy (`14 → 12 → 1`, không cần PyTorch, `<0.1ms`), **chỉ xếp hạng các nút đã qua `SafetyGuard`** trong case nhiều lựa chọn mơ hồ, **tự học online** từ kết quả click thật (`+1.0` chuyển màn / `0.0` self-loop) và lưu trọng số vào `games/reverse_1999/knowledge/action_policy_nn.json`. | `pytest -q`: `38 passed, 1 warning`. |
| 2026-12-20 | **Gắn `RapidOCR` (PP-OCRv6 ONNX, có dHash cache) + chạy lại đồ thị sạch từ đầu:** backup đồ thị cũ (`core_ui.prev_audit.bak.json`), reset `core_ui.json`, chạy 10 bước sạch → **`6/6` cạnh chuyển màn thật (`0` self-loops vs `83` trước đó!)**, đúng whitelist `main_lobby` (`Crew`), **`kw=20..36` chữ OCR thật/màn**, tự train online `action_policy_nn.json`, xuất **`5` màn → `77` rule local**. Bổ sung trần `50` hotspots trong `UIGraph.upsert_node()`. | `pytest -q`: `38 passed, 1 warning`. |
| 2026-12-20 | **Thêm `Frontier-Guided BFS` & `CoverageTracker` (`core/autonomous/frontier_tracker.py`):** khi chạm ngõ cụt `idle`/`skip_forbidden`, tự tìm đường BFS ngắn nhất tới **màn hình gần nhất còn hotspot chưa khám phá** để tránh kẹt cục bộ; thêm cờ `--coverage` trong CLI (tự in sau mỗi phiên `--live`) và nút **`🧭 Coverage`** ngay trên Tab **`🤖 Auto-Explore`**. | `pytest -q`: `40 passed, 1 warning`. |
| 2026-12-20 | **Chạy sâu 15 bước vào lõi gameplay (`Enter Show`):** tuân thủ whitelist **`Enter`**, tự khám phá **`roots_of_the_tale_stage_select`**, **`pre_storm_protocol`** (`Wanderings`), **`insight_stage_select`**, **`resource_stage_select`**, **`stage_select_insight`** (chỉ **`4`** VLM calls!). **Coverage tăng gấp 3 (`7.1% → 21.4%`: `Crew`, `Resource`, `Insight`)**; đồ thị **`10` màn, `19` cạnh, `9` màn cuộn**; `--generate-config` xuất **`796` ROIs & `134` rule local**. | Sẵn sàng tiếp tục mở rộng 6 mode còn lại (`Story`, `Reflections`, `Anecdote`, `Limbo`, `Window`, `Reveries`). |
| 2026-12-20 | **Full run 61 bước (8m09s, chạm trần `SessionGuard: max_runtime_sec`) + tối ưu `combat`/`CoverageTracker`:** thêm ưu tiên nhãn mới `_session_clicked_labels`, bot tự đi xuyên `Reveries in the Rain` → `Hadal Zone 450M` → `stage_prep_combat` → `Assist` → **trận đánh thật (`Round 1..5 -> Defeat`)** → quay về an toàn (`vlm=33/35`, không crash/không tiêu Clear Drop). **Coverage thực `64.3%` (`9/14`)**; **`43` màn, `64` cạnh, `2048` hotspots, `28` màn cuộn**; xuất **`42` màn, `1996` ROIs, `168` rule local**; thêm `"combat"` vào `SKIP_SCROLL_PROBE_TYPES` & alias cho `CoverageTracker`. | `pytest -q`: `40 passed, 1 warning`. |
| 2026-12-20 | **Routine quét nhanh toàn bộ `Crew` (`tools/r1999_crew_scanner.py` + nút `👥 Scan Crew`):** bỏ qua hoàn toàn swipe thừa & node rác per-character; quét lưới theo trang (`--mode gemini` đọc `name/afflatus/rarity/insight/level` 1 lần/trang hoặc `--mode ocr` 0 token), tự cuộn tới đáy, gộp trùng & lưu thẳng vào `games/reverse_1999/knowledge/roster.json`; `--recommend-team` tự ưu tiên `roster.json` thật; Dashboard cân đối 2 hàng (`Learn Keys | Scan Crew | Coverage` / `Summary | Plan | Team`). | `pytest -q`: `40 passed, 1 warning`. |
| 2026-12-20 | **Chế độ quét sâu hồ sơ nhân vật (`character_detail_rois.json` + `r1999_crew_scanner.py --deep`):** lưu trọn bộ tọa độ chuẩn màn chi tiết nhân vật, trích xuất đầy đủ `name/afflatus/rarity/insight/level/bond/roles/stats/inheritance/euphoria/psychube/resonance/portrait` trực tiếp vào `roster.json`. Kiểm chứng thực tế trên ảnh nhân vật **`6`** chính xác 100% mọi chỉ số (`ATK 1564`, `HP 9277`, `I3 Lv.30/60`, `Res Lv.10`, `Psychube Lv.50`, `Advocator of Knowledge`). | `pytest -q`: `40 passed, 1 warning`. |
| 2026-12-21 | **Kết nối Database JSON công khai (`windbow27/kornblume`) + Optimizer chọn nhân vật bất kỳ (`kornblume_db.py`, `upgrade_planner.py`, `tools/r1999_db_planner.py` + Tab `🎯 Build Plan`):** tải 5 file JSON chính thức (`142` nhân vật, `91` vật phẩm, `50` công thức ghép, `37` psychube, `105` màn có drop count thật); đối chiếu `roster.json` khớp **`95/95` (`0` rác)**; bộ tối ưu **Expected-Value / Greedy Lagrangian** tính cả `side-drops` & `craft_suggestions` (tối ưu `"6"` `I0→I3 | Res 1→10 | Euphoria` xuống **`3,116` thể lực**); dọn file backup cũ (`core_ui.prev_audit.bak.json`, `logs/live_*.png`). | `pytest -q`: `41 passed, 1 warning`. |
| 2026-12-21 | **Nâng cấp Escape Escalation 4 tầng (Click Outside Modal):** xử lý triệt để các modal không có nút `X`/`Back` (như `Dream Corridor Reward`) bằng tầng `L2 (streak=5)` bấm lần lượt vùng viền mờ ngoài khung `(0.03,0.50)` / `(0.97,0.50)` / `(0.50,0.06)` và kiểm tra `diff >= 0.03`. | `py_compile` OK, `pytest -q`: `41 passed, 1 warning`. |
| 2026-12-21 | **Thêm `📚 Database Viewer` (`ui/db_viewer.py`) làm Tab cạnh `🎮 Game Viewport`:** xem trọn bộ **`Arcanists (142)`** (search + lọc `Owned`/`★`/`Afflatus` + thẻ nguyên liệu `Insight`/`Euphoria`), **`Teams / Meta`** (đối chiếu `roster.json` thật), **`Items & Formulas (91/50)`**, **`Psychubes (37)`**, **`Stages (105)`** có tỉ lệ drop thực tế; chuyển tab vẫn giữ game nhúng live. | `py_compile` OK, `pytest -q`: `41 passed, 1 warning`. |
| 2026-12-21 | **Thêm `🌐 Web Hub` trong `ui/db_viewer.py`:** tích hợp 1-click mở **`Prydwen Characters`**, **`Prydwen Tier List`**, **`Prydwen Guides`**, **`Kornblume Planner`**, **`Community Google Sheet (Build/Tier)`** và ô Custom URL ở chế độ **desktop app-window (`Edge/Chrome --app`)** không cài thêm WebView nặng. | `py_compile` OK, `pytest -q`: `41 passed, 1 warning`. |
| 2026-12-21 | **Nâng cấp `🌐 Web Hub` nhúng thẳng vào frame (`SetParent`):** dùng profile Chromium tạm (`--user-data-dir`) bắt đúng `HWND` mới và nhúng kín khung **`web_host`** (tự resize theo cửa sổ, có `Go` / `↗ Pop-out` / `✕ Close`, tự đóng sạch khi tắt app). Đưa **`🎯 Build Plan`** lên Tab 1 mặc định và dọn gọn nút thừa ở **`🤖 Explore`**. | `py_compile` OK, `pytest -q`: sẽ kiểm chứng ngay dưới đây. |
