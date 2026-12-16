# DM26-08 — Clustering Student Profiles & Education Systems with PISA 2022

**Phân cụm hồ sơ học sinh và hệ thống giáo dục từ dữ liệu OECD PISA 2022: Vị trí của Việt Nam**

![Python](https://img.shields.io/badge/Python-3.10%2B-1D3557?style=flat-square)
![Data](https://img.shields.io/badge/Data-OECD%20PISA%202022%20(613%2C744%20students)-0B7A75?style=flat-square)
![Methodology](https://img.shields.io/badge/Stats-10%20PVs%20%2B%20W__FSTUWT%20%2B%20Fay's%20BRR-2A9D8F?style=flat-square)
![Progress](https://img.shields.io/badge/Progress-Week%203%20Completed-1D3557?style=flat-square)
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

### 2.3. Kết quả phân cụm cấp quốc gia (`notebooks/02_country_clustering.ipynb` — Tuần 2, Q1–Q2)

Trên **`77` hệ thống giáo dục** đầy đủ `9` chỉ số (loại minh bạch `3` hệ thống thiếu `CRI`, `ISR`, `KSV`), chọn **`K = 5`** (`K-Means Silhouette = 0.2437`, `Davies–Bouldin = 1.2922`; **độ đồng thuận K-Means vs Ward: `ARI = 0.7871`**; độ ổn định bỏ lần lượt từng chỉ số `LOFO ARI` trung bình **`0.761`**):

| Cụm | Tên nhóm hệ thống giáo dục | Số nước | Toán TB | Dưới Mức 2 (%) | `ESCS` TB | Độ dốc `ESCS` | `ICC` (%) | `DISCLIM` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1** | Đỉnh cao Đông Á (`SGP, MAC, TAP, HKG, JPN, KOR`) | `6` | `546.15` | `12.18%` | `-0.10` | `39.62` | `36.45%` | `+0.53` |
| **C2** | Phát triển đồng đều, ít phân hóa trường (`FIN, EST, CAN, AUS, USA...`) | `16` | `480.96` | `26.18%` | `+0.21` | `37.31` | **`20.50%`** | `-0.06` |
| **C3** | Châu Âu lục địa, phân hóa trường mạnh (`CHE, DEU, FRA, NLD, POL...`) | `16` | `475.04` | `29.55%` | `-0.04` | `44.17` | **`47.70%`** | `+0.02` |
| **C4** | **Chuyển tiếp trung bình–khá — có `VNM`** (`VNM, TUR, BRN, MYS, CHL...`) | `16` | `424.10` | `50.68%` | `-0.45` | `31.38` | `37.41%` | `+0.02` |
| **C5** | Đang phát triển, thách thức nền tảng (`IDN, THA, PHL, KHM, BRA...`) | `23` | `368.42` | `77.42%` | `-1.03` | `18.39` | `34.06%` | `+0.02` |

* **Vị trí & khác biệt của Việt Nam (Q2):** Tách hẳn khỏi nhóm Đông Nam Á `C5` (`IDN, THA, PHL, KHM`); trong cùng cụm `C4`, Việt Nam vượt trội **`+45.30` điểm Toán** (`469.40` vs `424.10`), giảm **`-22.52%` dưới Mức 2** (`28.16%` vs `50.68%`), kỷ luật lớp cao hơn hẳn (`+0.39` vs `+0.02`), nhưng nằm ở `C4` gắn liền với nền tảng `ESCS` thấp hơn nhiều (`-1.29` vs `-0.45`).
* **Phát hiện độ nhạy `ESCS` (`Jaccard = 0.0000`) & Độ vững với Đọc hiểu:** Khi loại riêng `ESCS_mean` hoặc `ESCS_slope_MATH` trong kiểm định LOFO, `Jaccard` nhóm bạn đồng cụm của Việt Nam rơi về **`0.0000`** và Việt Nam dịch chuyển thẳng sang đứng chung nhóm 6 hệ thống Đông Á dẫn đầu (`HKG, JPN, KOR, MAC, SGP, TAP`). Ngược lại, khi loại `READ_mean`, `ARI = 0.9613` (`Jaccard = 0.9375`), khẳng định phân cụm ít nhạy với lưu ý hạn chế so sánh môn Đọc hiểu của OECD cho Việt Nam.
* **Top 5 hệ thống gần Việt Nam nhất (khoảng cách Euclid chuẩn hóa):** `TUR` (`2.22`), `HKG` (`2.34`), `QUR` (`2.43`), `BRN` (`2.55`), `MYS` (`2.75`).

### 2.4. Kết quả phân cụm học sinh Việt Nam & Kiểm toán chuẩn OECD (`notebooks/03_vietnam_student_clustering.ipynb` — Tuần 3, Q3–Q5)

Trên **`6,068` học sinh Việt Nam** (`939,459` học sinh theo trọng số `W_FSTUWT`), loại `HOMEPOS` do đa cộng tuyến mạnh (`r = 0.894` với `ICTRES`) và **tuyệt đối không đưa điểm `PV` vào không gian phân cụm**. Chọn **`K = 4`** với `K-Means` có trọng số (`Multi-seed ARI = 0.9983`, bất biến trọng số `ARI(W vs UnW) = 0.9782`, `LOFO ARI = 0.7421`):

| Cụm | Hồ sơ học sinh Việt Nam | Tỷ lệ dân số | Toán (`± BRR SE`) | Dưới Mức 2 Toán | Đọc (`± SE`) | Khoa học (`± SE`) | Đặc trưng nổi bật |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **S1** | Gia đình khá giả, nguồn lực cao | `26.72%` | **`514.19 ± 5.64`** | `12.07%` | `502.85 ± 5.21` | `507.72 ± 4.74` | `ESCS = -0.10`, `ICTRES = -0.39` |
| **S2** | Vượt khó, động lực & hỗ trợ cao | `19.48%` | **`475.05 ± 3.82`** | `25.65%` | `464.03 ± 3.59` | `470.36 ± 4.02` | `MATHPERS = +1.72`, `TEACHSUP = +1.23`, `ANXMAT = -0.16` |
| **S3** | Rủi ro tâm lý, lo âu & bắt nạt cao | `22.63%` | **`447.34 ± 4.91`** | `35.90%` | `443.26 ± 5.17` | `457.86 ± 4.81` | `BULLIED = +0.58`, `ANXMAT = +1.07`, `MATHEFF = -1.17` |
| **S4** | Bất lợi `ESCS` sâu, môi trường ổn định | `31.17%` | **`443.52 ± 3.73`** | `37.88%` | `438.97 ± 3.99` | `453.90 ± 3.47` | `ESCS = -2.09`, `ICTRES = -1.89`, `BULLIED = -0.80` |

* **Phát hiện ngoại kiểm (Q4 — kiểm định chênh lệch trực tiếp trên `80` trọng số lặp Fay's BRR):** Khoảng cách `S1 − S4 = +70.67` điểm Toán (`SE_diff = 6.20`, `z = +11.40`, `p < 0.001`). Nhóm vượt khó `S2` đạt trên trung bình OECD (`472.36`) và cao hơn `S3/S4` từ `+27.71` (`SE_diff = 5.22`) đến `+31.53` điểm (`SE_diff = 4.40`, `p < 0.001`). Riêng cặp `S3 − S4 = +3.82` điểm (`SE_diff = 3.76`, `p = 0.3098`) chưa đủ bằng chứng ở mức `5%` để bác bỏ giả thuyết không có khác biệt.
* **Kiểm toán phương pháp đúng vs sai (Q5):** Cách tính ngây thơ (thay đổi đồng thời 3 yếu tố: bỏ `W_FSTUWT`, chỉ dùng `PV1`, và dùng `SE` mẫu ngẫu nhiên đơn `sd/sqrt(n)` thay vì `Fay's BRR`) làm **đánh giá thấp sai số chuẩn `SE` tới `3.60` lần trên toàn quốc (`1.09` vs `3.93`)** và **`1.67–2.80` lần trong từng cụm**, trong đó yếu tố chi phối mạnh nhất là bỏ qua hiệu ứng thiết kế cụm trường học (`ICC = 40.96%`).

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
│   ├── 01_eda_pisa2022.ipynb                  # [Tuần 1] Kiểm chứng công thức OECD & EDA (6 biểu đồ)
│   ├── 02_country_clustering.ipynb            # [Tuần 2] Chỉ số 77 nước, K-Means & Ward, Dendrogram, ARI (Q1–Q2)
│   └── 03_vietnam_student_clustering.ipynb    # [Tuần 3] Phân cụm 6,068 HS Việt Nam, 10 PV + Fay BRR vs sai (Q3–Q5)
├── results/
│   ├── figures/                               # Biểu đồ PNG độ phân giải cao (đối chiếu báo cáo)
│   └── tables/                                # Bảng kết quả CSV (đối chiếu báo cáo)
└── reports/
    └── De_xuat_Du_an_Tuan1_DM2608.docx        # [Tuần 1] Đề xuất đồ án (1–2 trang)
```

---

## 4. Hướng dẫn cài đặt & thứ tự chạy

* **Yêu cầu phần cứng & môi trường kiểm chứng:** Laptop `8 GB` RAM, không cần GPU; đã kiểm chứng chạy sạch `0` lỗi trên `Python 3.12` (`pandas`, `numpy`, `scikit-learn`, `scipy`, `pyreadstat`, `matplotlib`, `seaborn`).
* **Thời gian chạy ước tính:**
  * `data/extract_parquet.py` (chạy 1 lần duy nhất): `~45 giây`.
  * `notebooks/01_eda_pisa2022.ipynb`: `~25 giây`.
  * `notebooks/02_country_clustering.ipynb`: `~35 giây`.
  * `notebooks/03_vietnam_student_clustering.ipynb`: `~75 giây`.

```bash
# 1. Clone kho mã nguồn
git clone https://github.com/pquang0407/dm26-08-pisa2022-clustering.git
cd dm26-08-pisa2022-clustering

# 2. Cài đặt thư viện
pip install -r requirements.txt

# 3. Tải 2 file SPSS (.sav) từ OECD (xem data/README_DATA.md) đặt vào data/raw/ rồi trích Parquet
python data/extract_parquet.py

# 4. Chạy tuần tự 3 Notebook (tự động xuất bảng CSV & biểu đồ PNG vào results/)
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda_pisa2022.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/02_country_clustering.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/03_vietnam_student_clustering.ipynb
```

---

## 5. Tiến độ thực hiện (4 tuần)

| Tuần | Nội dung trọng tâm | Sản phẩm chính | Trạng thái |
| :---: | :--- | :--- | :---: |
| **Tuần 1** | Trích Parquet, cài hàm chuẩn PISA (`W_FSTUWT + 10 PV + Fay BRR`), EDA (`6` biểu đồ), đề xuất dự án. | `01_eda_pisa2022.ipynb`, `src/pisa_stats.py`, `De_xuat_Du_an_Tuan1_DM2608.docx`, `results/` | **Hoàn thành** |
| **Tuần 2** | Tổng hợp bảng chỉ số `77` hệ thống giáo dục, K-Means & Ward (`K=5`), Dendrogram, `ARI = 0.787`, độ ổn định LOFO (Q1–Q2). | `02_country_clustering.ipynb`, bảng `t05–t09` & hình `f07–f10` | **Hoàn thành** |
| **Tuần 3** | Phân cụm `6,068` học sinh Việt Nam (`K=4`, 10 biến phi rò rỉ), so sánh điểm 3 môn chuẩn `10 PV + Fay BRR SE` vs cách tính sai, hồi quy nội cụm (Q3–Q5). | `03_vietnam_student_clustering.ipynb`, bảng `t10–t16` & hình `f11–f15` | **Hoàn thành** |
| **Tuần 4** | Báo cáo tổng kết 7 chương (15–25 trang), Slide (10–12 trang), kiểm tra tái lập và bảo vệ vấn đáp. | Trọn bộ 7 sản phẩm mục 4.1 | Tiếp theo |

---

## 6. Trích dẫn & Giới hạn phân tích

* **Nguồn dữ liệu & Tài liệu kỹ thuật:**
  * OECD (2023), *PISA 2022 Database*, https://www.oecd.org/en/data/datasets/pisa-2022-database.html.
  * OECD (2024), *PISA 2022 Technical Report*, OECD Publishing, Paris.
  * OECD (2009), *PISA Data Analysis Manual: SPSS (2nd Edition)*, Chapter 11 (Replicate weights & difference SE).
  * OECD (2023), *PISA 2022 Results (Volume I & II) — Country Notes: Viet Nam* (lưu ý hạn chế khả năng so sánh trực tiếp điểm Đọc hiểu `READ` của Việt Nam với các quốc gia khác).
* **Giới hạn:** PISA 2022 là dữ liệu khảo sát cắt ngang (*cross-sectional*), mọi phát hiện chỉ phản ánh mối liên hệ thống kê và cấu trúc hồ sơ, **không suy diễn quan hệ nhân quả**; các chỉ số thái độ tự báo cáo (`WLE`) có thể chịu ảnh hưởng khác biệt văn hóa giữa các quốc gia.
