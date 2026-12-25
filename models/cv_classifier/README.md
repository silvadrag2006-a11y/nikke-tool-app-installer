# CV Classifier Workspace (Reverse: 1999)

Cấu trúc chuẩn bị cho hướng train **AI thị giác siêu nhẹ (CV Classifier / ONNX)** chạy < 50ms trên CPU:

- `datasets/cv_classifier/screens/` — Ảnh chụp màn hình theo nhãn (`combat`, `victory`, `defeat`, `lobby`, `combat_choice`, `popup`)
- `datasets/cv_classifier/cards/` — Ảnh crop lá bài / nhân vật / số sao (`1star`, `2star`, `3star`, `ultimate`, tên nhân vật)
- `models/cv_classifier/` — Chứa file trọng số `.onnx` và `labels.json` sau khi train
