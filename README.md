# Hướng Dẫn Sử Dụng — NIKKE PC Automation (`v1.0.0`)

Phần mềm tự động hóa cho **Goddess of Victory: NIKKE (bản PC)** theo hướng **External Vision + Input Simulation** (chỉ đọc hình ảnh màn hình qua Windows Graphics Capture và mô phỏng thao tác chuột/phím từ bên ngoài — không can thiệp bộ nhớ hay file game).

---

## 1. Cài Đặt & Gỡ Cài Đặt

### Cài đặt
1. Chạy file **`dist\installer\NIKKE-PC-Automation-Setup-1.0.0.exe`**.
2. Chọn thư mục cài đặt (mặc định: `Program Files` hoặc `LocalAppData\Programs`) và tick **Create a desktop icon** nếu muốn.
3. Sau khi cài xong, dữ liệu cấu hình cá nhân của bạn sẽ nằm ở:
   `%LOCALAPPDATA%\NIKKE_PC_Automation\` (`config/`, `data/`, `assets/`, `logs/`).

### Gỡ cài đặt (Uninstall)
Bộ cài đã tích hợp sẵn trình gỡ cài đặt chuẩn Windows:
* **Cách 1:** Mở **Control Panel → Programs and Features** (hoặc **Settings → Apps → Installed apps**), tìm **`NIKKE PC Automation`** → bấm **Uninstall**.
* **Cách 2:** Mở **Start Menu → NIKKE PC Automation → Uninstall NIKKE PC Automation**.

---

## 2. Hiểu Nhanh: "Cắt Ảnh Mẫu & Hiệu Chỉnh ROI" Là Gì?

Tool hoạt động giống mắt người: nó cần **nhìn đúng nút bấm và đọc đúng vùng chữ** trên màn hình game.
* **ROI (`ROI Calibrator`):** Là các khung chữ nhật khoanh sẵn vùng cần đọc (ví dụ: khung chữ *Lực chiến CP*, vùng *câu hỏi Advise*, góc *chấm đỏ thông báo*). Khoanh đúng vùng giúp tool chạy siêu nhanh và không đọc nhầm chữ chỗ khác.
* **Ảnh mẫu (`Asset Cropper`):** Là hình ảnh nhỏ của các nút bấm/biểu tượng đặc trưng (ví dụ: nút `Ark`, nút `Battle`, biểu tượng `Gem` để cảnh báo).

> Bạn chỉ cần cắt và lưu 1 lần trên giao diện game thật — về sau nếu game cập nhật giao diện mới chỉ cần mở 2 công cụ này cắt lại đúng nút bị đổi là chạy tiếp, không cần sửa code.

---

## 3. Quy Trình Sử Dụng Từng Bước

### Bước 1: Mở Game NIKKE PC Đúng Chuẩn
* Mở **NIKKE PC** ở chế độ **Cửa sổ (Windowed)** tỷ lệ **16:9** (khuyên dùng `1280x720`, hoặc kích thước 16:9 bất kỳ như `1676x943` — tool tự scale chuẩn về `1280x720`).
* **Lưu ý:** **KHÔNG bấm nút Minimize (`_`)** thu nhỏ game xuống thanh taskbar (Windows sẽ ngừng vẽ hình khi minimize). Bạn có thể để các cửa sổ khác đè lên phía trên hoặc đẩy game sang Virtual Desktop 2 (`Win + Ctrl + D`).

### Bước 2: Cắt Ảnh Mẫu & Khoanh Vùng ROI (Làm Lần Đầu)
Mở **Start Menu → NIKKE PC Automation**:
1. Mở **`Asset Cropper`**:
   * Bấm **`Grab NIKKE (WGC)`** để chụp trực tiếp màn hình game.
   * Kéo chuột bao quanh nút bấm/icon cần lấy (có ô phóng đại **6x** để cắt sát mép).
   * Chọn nhóm (`anchors`, `buttons`, `indicators`, `buffs_icons`), đặt tên và bấm **`Save Asset & Self-Check`** (điểm khớp `>= 0.95` là đạt).
2. Mở **`ROI Calibrator`**:
   * Bấm **`Grab NIKKE (WGC)`**.
   * Chọn màn hình (`lobby`, `advise`, `simulation_room`...) hoặc tạo mới bằng **`+ Screen`**.
   * Bấm **`+ Anchor`** hoặc **`+ ROI`**, kéo chuột khoanh vùng trên khung hình (dùng phím mũi tên `↑ ↓ ← →` để dịch từng pixel).
   * Bấm **`Test Template` / `Test OCR` / `Test RedDot/Btn`** để kiểm tra ngay tại chỗ xem tool đã đọc đúng chưa.
   * Bấm **`Save selectors_roi.json`** (tự động tạo bản sao lưu `.bak.json`).

### Bước 3: Chạy Dashboard Chính
Mở **`NIKKE PC Automation`** (icon Desktop hoặc Start Menu):
* **Top Bar:**
  * Chọn Profile (`default_daily`), bấm **`▶ Start`** để chạy, **`⏸ Pause/Resume`** để tạm dừng, **`⛔ EMERGENCY STOP (F8)`** để dừng khẩn cấp ngay lập tức.
  * Kiểm tra các đèn báo bên phải: `WIN: 1280x720` (hoặc kích thước 16:9), `GEM GUARD: LOCKED` (bảo vệ tuyệt đối không tiêu Gem).
* **Chế độ chạy thử an toàn (`Dry-Run`):**
  * Mặc định tool bật **`DRY-RUN: ON`** (chỉ giả lập đọc màn hình và ghi log dự định click, **không click chuột thật**).
  * Khi bạn đã kiểm tra kỹ ROI/Asset và muốn tool bấm thật, mở `%LOCALAPPDATA%\NIKKE_PC_Automation\config\settings.json` và đổi `"dry_run": false`.
* **Công cụ phụ trợ ngay trên Dashboard:**
  * **`⚙ Profile Manager`**: Bật/tắt nhanh từng chế độ daily.
  * **`🛡 Squad Advisor`**: Nhập danh sách Nikke bạn có (hỗ trợ viết tắt như `rh`, `dkw`, `sbs`) để gợi ý đội hình chuẩn.
  * **`RECENT INCIDENTS` → `Open Folder`**: Mở nhanh thư mục ảnh chụp tự động mỗi khi tool gặp sự cố.

---

## 4. Phím Nóng Toàn Cục (Global Hotkeys)
* **`F6`**: Tạm dừng / Tiếp tục (Pause / Resume).
* **`F7`**: Dừng sạch sau khi xong bước hiện tại.
* **`F8`**: **Dừng khẩn cấp ngay lập tức (Emergency Halt)**.
