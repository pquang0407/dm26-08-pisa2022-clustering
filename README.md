# DM26-08 — Clustering Student Profiles & Education Systems with PISA 2022

**Phân cụm hồ sơ học sinh và hệ thống giáo dục từ dữ liệu OECD PISA 2022: Vị trí của Việt Nam**

![Python](https://img.shields.io/badge/Python-3.10%2B-1D3557?style=flat-square)
![Data](https://img.shields.io/badge/Data-OECD%20PISA%202022%20(613%2C744%20students)-0B7A75?style=flat-square)
![Methodology](https://img.shields.io/badge/Stats-10%20PVs%20%2B%20W__FSTUWT%20%2B%20Fay's%20BRR-2A9D8F?style=flat-square)
![Progress](https://img.shields.io/badge/Progress-Week%201%20Completed-1D3557?style=flat-square)
![License](https://img.shields.io/badge/Data%20Source-OECD%20Open%20Data-6C757D?style=flat-square)

---

## 1. Tổng quan bài toán

Việt Nam thường được quốc tế chú ý vì đạt kết quả PISA cao vượt trội so với mức điều kiện kinh tế–xã hội (`ESCS`). Đồ án thực hiện **phân cụm hai cấp** trên dữ liệu **OECD PISA 2022** (`613,744` học sinh, `80` hệ thống giáo dục, `6,068` học sinh Việt Nam thuộc `178` trường) với tiêu chuẩn thống kê khảo sát giáo dục chính thống:

```mermaid
flowchart LR
    A["OECD PISA 2022 (.sav 2.07 GB)<br/>613,744 HS | 80 Hệ thống GD"] --> B["Trích chọn 55 cột + 80 Rep Weights<br/>Nén sang Parquet siêu nhẹ"]
    B --> C["Module chuẩn OECD (src/pisa_stats.py)<br/>W_FSTUWT + 10 PVs + Fay's BRR SE"]
    C --> D["Cấp 1 (Tuần 2): Phân cụm 80 Quốc gia<br/>K-Means & Ward + Dendrogram + ARI"]
    C --> E["Cấp 2 (Tuần 3): Phân cụm 6,068 HS Việt Nam<br/>Chỉ bối cảnh & thái độ (không dùng PV)"]
    E --> F["So sánh điểm 3 môn giữa các cụm<br/>Chuẩn 10 PV + BRR vs Cách sai (PV1 / Không trọng số)"]
```

---

## 2. Kết quả kiểm chứng chuẩn OECD & Phát hiện EDA nổi bật (Tuần 1)

### 2.1. Kiểm chứng độ chính xác công thức `src/pisa_stats.py` (khớp 100% báo cáo OECD PISA 2022)

| Môn thi | Việt Nam (`10 PV + W_FSTUWT`) | Sai số chuẩn (`Fay's BRR SE`, 80 reps) | Khoảng tin cậy 95% | Trung bình OECD (37 nước) | Dưới Mức 2: VNM vs OECD |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Toán (`MATH`)** | **469.40** | `3.93` | `[461.70, 477.10]` | `472.36` | **`28.16%`** vs `31.09%` |
| **Đọc hiểu (`READ`)** | **461.89** | `3.94` | `[454.17, 469.61]` | `475.59` | **`22.95%`** vs `26.25%` |
| **Khoa học (`SCIE`)** | **472.38** | `3.59` | `[465.34, 479.42]` | `484.65` | **`21.05%`** vs `24.49%` |

### 2.2. Những phát hiện cốt lõi từ `notebooks/01_eda_pisa2022.ipynb`

* **Nghịch lý "điểm cao trên nền ESCS thấp":** Việt Nam có `ESCS` trung bình **`-1.288`** (thấp hơn chuẩn OECD `0.00` gần `1.3` độ lệch chuẩn), nhưng điểm Toán **`469.40`** **vượt mức kỳ vọng theo `ESCS` tới `+98.69` điểm** — **xếp hạng `#3 / 79` hệ thống giáo dục toàn cầu**.
* **Công bằng cá nhân tốt hơn OECD, nhưng phân hóa giữa trường cao hơn:** Độ dốc `ESCS → Toán` của Việt Nam là **`27.62`** điểm/`1` đơn vị ESCS (`R² = 13.77%`), công bằng hơn trung bình OECD (`39.39`). Tuy nhiên, tỷ lệ biến thiên giữa trường (**`ICC Toán = 40.96%`**) lại cao hơn OECD (`34.55%`).
* **Hồ sơ tâm lý & môi trường học tập đặc trưng của học sinh Việt Nam:** Lo âu Toán cao (`ANXMAT = +0.45`), tự tin Toán thấp (`MATHEFF = -0.62`), cảm giác thuộc về trường thấp (`BELONG = -0.28`), nhưng **hỗ trợ giáo viên (`TEACHSUP = +0.45`)**, **kỷ luật lớp học (`DISCLIM = +0.39`)**, **kiên trì (`MATHPERS = +0.34`)** cao vượt chuẩn OECD và **bắt nạt học đường (`BULLIED = -0.43`)** thấp hơn nhiều so với OECD.
* **Chất lượng dữ liệu & Missing:** `ICTHOME` và `ICTQUAL` thiếu **`100%`** tại Việt Nam (không tham gia mô-đun bảng hỏi phụ ICT), trong khi **`ICTRES`** chỉ thiếu **`0.02%`** và `11` chỉ số còn lại thiếu `< 2.5%` → dùng `ICTRES` thay thế.

---

## 3. Cấu trúc kho mã nguồn

```text
dm26-08-pisa2022-clustering/
├── README.md                                  # Tổng quan dự án, kết quả kiểm chứng & hướng dẫn chạy
├── requirements.txt                           # Thư viện Python cần thiết
├── .gitignore                                 # Chặn file .sav (2.07 GB), .parquet và cache
├── data/
│   ├── README_DATA.md                         # Link tải OECD PISA 2022, ngày tải, giấy phép
│   └── extract_parquet.py                     # Script trích chọn 55 cột + 80 rep weights -> Parquet (~45s)
├── src/
│   ├── __init__.py
│   └── pisa_stats.py                          # Hàm chuẩn OECD: W_FSTUWT, 10 PVs, ICC, Fay's BRR SE
├── notebooks/
│   └── 01_eda_pisa2022.ipynb                  # [Tuần 1] Kiểm chứng công thức OECD & EDA (6 biểu đồ)
├── results/
│   ├── figures/                               # Biểu đồ PNG độ phân giải cao (đối chiếu báo cáo)
│   └── tables/                                # Bảng kết quả CSV (đối chiếu báo cáo)
└── reports/
    └── De_xuat_Du_an_Tuan1_DM2608.docx        # [Tuần 1] Đề xuất đồ án (1–2 trang)
```

---

## 4. Hướng dẫn cài đặt & thứ tự chạy

* **Yêu cầu phần cứng:** Laptop 8 GB RAM, không cần GPU.
* **Thời gian chạy ước tính:** Trích xuất Parquet từ `.sav`: `~45 giây` (chạy 1 lần duy nhất); Notebook `01_eda_pisa2022.ipynb`: `~25 giây`.

```bash
# 1. Clone kho mã nguồn
git clone https://github.com/pquang0407/dm26-08-pisa2022-clustering.git
cd dm26-08-pisa2022-clustering

# 2. Cài đặt thư viện
pip install -r requirements.txt

# 3. Tải 2 file SPSS (.sav) từ OECD (xem data/README_DATA.md) đặt vào data/raw/ rồi trích Parquet
python data/extract_parquet.py

# 4. Chạy Notebook Tuần 1 (tự động xuất bảng CSV & biểu đồ PNG vào results/)
jupyter notebook notebooks/01_eda_pisa2022.ipynb
```

---

## 5. Tiến độ thực hiện (4 tuần)

| Tuần | Nội dung trọng tâm | Sản phẩm chính | Trạng thái |
| :---: | :--- | :--- | :---: |
| **Tuần 1** | Trích Parquet, cài hàm chuẩn PISA (`W_FSTUWT + 10 PV + Fay BRR`), EDA (`6` biểu đồ), đề xuất dự án. | `01_eda_pisa2022.ipynb`, `src/pisa_stats.py`, `De_xuat_Du_an_Tuan1_DM2608.docx`, `results/` | **Hoàn thành** |
| **Tuần 2** | Tổng hợp bảng chỉ số `80` hệ thống giáo dục, K-Means & Ward, Dendrogram, ARI, độ ổn định bỏ từng chỉ số (Q1–Q2). | `02_country_clustering.ipynb`, bảng & hình `results/` | Tiếp theo |
| **Tuần 3** | Phân cụm học sinh Việt Nam (K-Means & GMM/Ward) trên bối cảnh/thái độ, so sánh điểm 10 PV + Fay BRR SE vs cách tính sai (Q3–Q5). | `03_vietnam_student_clustering.ipynb`, bảng so sánh Q3–Q5 | Kế hoạch |
| **Tuần 4** | Báo cáo tổng kết 7 chương (15–25 trang), Slide (10–12 trang), kiểm tra tái lập và bảo vệ vấn đáp. | Trọn bộ 7 sản phẩm mục 4.1 | Kế hoạch |

---

## 6. Trích dẫn & Giới hạn phân tích

* **Nguồn dữ liệu:** OECD (2023), *PISA 2022 Database*, https://www.oecd.org/en/data/datasets/pisa-2022-database.html.
* **Giới hạn:** PISA 2022 là dữ liệu khảo sát cắt ngang (*cross-sectional*), mọi phát hiện chỉ phản ánh tương quan và cấu trúc hồ sơ, **không suy diễn quan hệ nhân quả**; các chỉ số thái độ tự báo cáo (`WLE`) có thể chịu ảnh hưởng khác biệt văn hóa giữa các quốc gia.
