# Hướng Dẫn Sử Dụng — Universal Game Automation Studio (`v1.0.0`)

Phần mềm tự động hóa đa game cho **Windows PC (WGC + SendInput)** và **Giả lập Android (ADB: LDPlayer, MuMu, BlueStacks)**, kết hợp **Computer Vision + OCR + No-Code JSON Flow Engine**.

---

## 1. Cài Đặt & Gỡ Cài Đặt

### Cài đặt
1. Chạy file **`dist\installer\Game-Auto-Studio-Setup-1.0.0.exe`**.
2. Dữ liệu cấu hình và game của bạn được lưu riêng tại `%LOCALAPPDATA%\GameAutoStudio\` (`config/`, `games/`, `assets/`, `logs/`).

### Gỡ cài đặt (Uninstall)
* **Control Panel → Programs and Features** (hoặc **Settings → Apps**) → chọn **`Game Auto Studio`** → **Uninstall**.
* Hoặc **Start Menu → Game Auto Studio → Uninstall Game Auto Studio**.

---

## 2. Cách Thêm & Auto Một Tựa Game Mới (Không Cần Code)

1. Mở **`Game Auto Studio`** (`python ui/dashboard.py` hoặc shortcut).
2. Bấm **`➕ New Game`**:
   - **Game ID:** tên thư mục viết liền (ví dụ `my_rpg`).
   - **Backend:** chọn **`pc_wgc`** (game PC) hoặc **`adb`** (giả lập Android).
   - **Window Regex / ADB Serial:** nhập tên cửa sổ game PC (ví dụ `^MyGame$`) hoặc serial ADB (`emulator-5554`).
3. Dùng **`🎯 ROI Calibrator`** và **`✂️ Asset Cropper`** để chụp màn hình game, cắt ảnh mẫu nút bấm và khoanh vùng đọc chữ/chấm đỏ.
4. Bấm **`📜 Flow Editor`** để định nghĩa luật chạy trong `flow.json` (khi thấy ảnh/chữ/chấm đỏ → click ROI / bấm phím / vuốt / chờ).
5. Bấm **`▶ Start`** để chạy thử ở chế độ **`DRY-RUN: ON`**; khi ổn định thì đổi `"dry_run": false` trong `config/settings.json`.

---

## 3. Phím Nóng Toàn Cục
* **`F6`**: Tạm dừng / Tiếp tục (`Pause / Resume`).
* **`F7`**: Dừng sạch sau bước hiện tại.
* **`F8`**: **Dừng khẩn cấp ngay lập tức (`EMERGENCY STOP`)**.
