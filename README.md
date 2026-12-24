# Reverse: 1999 Companion Studio (`v2.0.0`)

Trình đồng hành chuyên biệt cho **Reverse: 1999 (PC Global)** đặt tại `E:\reverse1999_studio`, tích hợp:
- **Live Embedded Game Viewport (16:9):** Tự động phát hiện khi mở game từ Bluepoch Launcher (`E:\bluepoch\reverse1999_global\reverse1999-launcher.exe`) và nhúng thẳng cửa sổ `Reverse: 1999` vào bên trái Studio.
- **Database Viewer trực quan:** Nhúng trực tiếp **🌐 Web Hub** (Prydwen.gg, Kornblume Planner, Tier List & Build Sheet) cùng tab **Arcanists** có ảnh chân dung & lọc độ hiếm/nguyên tố.
- **Build Plan & Goal Explorer:** Tra cứu nguyên liệu nâng nhân vật, định tuyến khám phá & cày ải tự động với **F8 Emergency Stop**.

---

## 1. Khởi chạy nhanh

```powershell
Set-Location E:\reverse1999_studio
python ui\qt_dashboard.py
```

### Tự động bật Studio khi mở game từ Bluepoch Launcher
Chạy 1 lần script sau để cài đặt watcher vào Windows Startup (và chạy ngầm ngay lập tức):

```powershell
powershell -ExecutionPolicy Bypass -File E:\reverse1999_studio\install_startup_watcher.ps1
```

Để gỡ khỏi Startup:
```powershell
powershell -ExecutionPolicy Bypass -File E:\reverse1999_studio\install_startup_watcher.ps1 -Uninstall
```

---

## 2. Phím Nóng Toàn Cục
* **`F6`**: Tạm dừng / Tiếp tục (`Pause / Resume`).
* **`F7`**: Dừng sạch sau bước hiện tại.
* **`F8`**: **Dừng khẩn cấp ngay lập tức (`EMERGENCY STOP`)** (không tắt game).
