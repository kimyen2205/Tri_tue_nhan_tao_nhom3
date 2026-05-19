# Tri_tue_nhan_tao_nhom3
# 🎯 THỊ GIÁC — Hệ thống Nhận dạng Hành động theo Thời gian Thực

> **Human Action Recognition** sử dụng HOG + Optical Flow + MHI + Improved Dense Trajectories → SVM  
> Môn học: Trí Tuệ Nhân Tạo | Trường Đại học Bách Khoa Đà Nẵng | Năm học 2025–2026

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-80.21%25-brightgreen)]()

---

## 📌 Giới thiệu

**THỊ GIÁC** là hệ thống nhận dạng hành động người thời gian thực, hoạt động hoàn toàn **offline trên CPU thông thường**, không cần GPU hay kết nối cloud. Hệ thống nhận diện 6 hành động cơ bản từ tập dữ liệu KTH Action Dataset.

### 6 hành động được nhận diện

| Hành động | Mô tả |
|---|---|
| 🥊 Boxing | Đấm bốc |
| 👏 Handclapping | Vỗ tay |
| 👋 Handwaving | Vẫy tay |
| 🏃 Jogging | Chạy bộ nhẹ |
| 🏅 Running | Chạy nhanh |
| 🚶 Walking | Đi bộ |

---

## 🏗️ Kiến trúc hệ thống

```
📹 Video / Webcam
        │
        ▼
┌─────────────────────────────────────────────┐
│           Feature Extraction (30 frames)     │
│  ┌─────────┐ ┌──────────┐ ┌─────┐ ┌───────┐ │
│  │  HOG    │ │Opt. Flow │ │ MHI │ │  IDT  │ │
│  │3,528 c  │ │  24 c    │ │1,767│ │  96 c │ │
│  └─────────┘ └──────────┘ └─────┘ └───────┘ │
│              Vector 5,415 chiều              │
└─────────────────────────────────────────────┘
        │
        ▼
  StandardScaler → PCA (330 components, 95% var)
        │
        ▼
  SVM Linear (C=0.1)  →  Label + Confidence %
        │
        ▼
┌─────────────────────┐
│   FastAPI Backend   │
│  /api/predict/...   │
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  Frontend Web App   │
│  HTML + Chart.js    │
└─────────────────────┘
```

---

## 📁 Cấu trúc thư mục

```
Tri_tue_nhan_tao_nhom3/
├── backend/
│   ├── model/
│   │   └── kth_svm_idt_model.pkl   # Model đã train (scaler + pca + svm)
│   ├── feature_extractor.py        # Pipeline trích xuất đặc trưng
│   ├── main.py                     # FastAPI server
│   └── requirements.txt
├── frontend/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   ├── app.js                  # Logic chính
│   │   ├── charts.js               # Biểu đồ Chart.js
│   │   └── webcam.js               # Xử lý webcam
│   └── index.html
└── kth_results/
    └── results/
        ├── ablation_study.png
        ├── confusion_matrix.png
        ├── data_distribution.png
        ├── gridsearch_heatmap.png
        ├── logo_cv.png
        └── pca_variance.png
```

---

## ⚙️ Cài đặt & Chạy

### Yêu cầu hệ thống

- Python 3.10+
- Không cần GPU

### Bước 1 — Clone repository

```bash
git clone https://github.com/kimyen2205/Tri_tue_nhan_tao_nhom3.git
cd Tri_tue_nhan_tao_nhom3
```

### Bước 2 — Cài đặt thư viện

```bash
cd backend
pip install -r requirements.txt
```

### Bước 3 — Chạy backend

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Bước 4 — Truy cập ứng dụng

Mở trình duyệt và vào: **http://localhost:8000**

---

## 🚀 Tính năng

| Tính năng | Mô tả |
|---|---|
| 🎬 Upload Video | Phân tích file `.mp4` / `.avi`, streaming kết quả từng đoạn (SSE) |
| 📷 Webcam Live | Nhận dạng real-time, tự động dự đoán mỗi 5 giây |
| 📊 Trực quan hóa | Biểu đồ xác suất 6 lớp, confusion matrix, ablation study |
| 📥 Xuất báo cáo | Export kết quả phân tích dạng PNG |

---

## 📊 Kết quả mô hình

### Độ chính xác tổng thể

| Chỉ số | Giá trị |
|---|---|
| **Test Accuracy** (subject split) | **80.21%** |
| LOGO-CV Mean | 77.63% ± 8.81% |
| GridSearch CV | 70.98% |
| Best SVM params | Linear, C=0.1 |
| PCA components | 330 (giữ 95% variance) |

### Kết quả theo từng lớp

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Handwaving | 1.000 | 1.000 | **1.000** |
| Handclapping | 0.941 | 1.000 | 0.970 |
| Boxing | 1.000 | 0.750 | 0.857 |
| Walking | 0.667 | 0.875 | 0.757 |
| Running | 0.733 | 0.688 | 0.710 |
| Jogging | 0.533 | 0.500 | 0.516 |

### Ablation Study

| Cấu hình | Accuracy |
|---|---|
| IDT only | 31.2% |
| OF only | 55.2% |
| MHI only | 67.7% |
| HOG only | 70.8% |
| HOG + OF | 71.9% |
| HOG + OF + MHI | 77.1% |
| **ALL (HOG + OF + MHI + IDT)** | **80.21%** |

---

## 🔌 API Endpoints

| Method | Endpoint | Mô tả |
|---|---|---|
| `POST` | `/api/predict/video` | Nhận dạng toàn bộ video |
| `POST` | `/api/predict/video/stream` | Stream kết quả từng đoạn (SSE) |
| `POST` | `/api/predict/frames` | Nhận dạng từ webcam (base64 frames) |
| `GET` | `/api/model-info` | Thông tin model, ablation data |
| `GET` | `/api/health` | Health check |

### Ví dụ gọi API

```python
import requests

# Upload video
with open("test.mp4", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/predict/video",
        files={"file": f}
    )
print(response.json())
# {
#   "action": "walking",
#   "confidence": 0.87,
#   "probabilities": { "boxing": 0.02, "walking": 0.87, ... },
#   "inference_ms": 1240
# }
```

---

## 📚 Tài liệu tham khảo

1. Schuldt et al., *"Recognizing Human Actions: A Local SVM Approach"*, ICPR 2004.
2. Dalal & Triggs, *"Histograms of Oriented Gradients for Human Detection"*, CVPR 2005.
3. Wang & Schmid, *"Action Recognition with Improved Trajectories"*, ICCV 2013.
4. Bobick & Davis, *"Recognition of Human Movement Using Temporal Templates"*, TPAMI 2001.
5. Farneback, *"Two-Frame Motion Estimation Based on Polynomial Expansion"*, SCIA 2003.

---

## 📄 License

MIT License — xem file [LICENSE](LICENSE) để biết thêm chi tiết.
