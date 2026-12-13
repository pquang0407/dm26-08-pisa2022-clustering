# Hướng dẫn tải và chuẩn bị dữ liệu OECD PISA 2022

- **Tên bộ dữ liệu:** OECD PISA 2022 Database (Student Questionnaire & School Questionnaire).
- **Đơn vị cung cấp:** Tổ chức Hợp tác và Phát triển Kinh tế (OECD).
- **Liên kết chính thức:** https://www.oecd.org/en/data/datasets/pisa-2022-database.html
- **Ngày tải:** 12/2026.
- **Giấy phép & trích dẫn:** Miễn phí cho mục đích nghiên cứu/học thuật; tuân thủ điều khoản sử dụng của OECD và trích dẫn nguồn *OECD (2023), PISA 2022 Database*.

## Cách tải và trích xuất Parquet siêu nhẹ

1. Tải 2 file SPSS từ trang OECD (mục *SPSS Data Files*):
   - `CY08MSP_STU_QQQ.sav` (~2.07 GB — Bảng hỏi học sinh)
   - `CY08MSP_SCH_QQQ.sav` (~19.4 MB — Bảng hỏi nhà trường)
2. Đặt 2 file `.sav` vào `data/raw/` (hoặc thư mục cha ngay bên ngoài repo).
3. Chạy script trích xuất chỉ 55 cột cần thiết (+ 80 trọng số lặp riêng cho Việt Nam) sang định dạng `.parquet`:

```bash
python data/extract_parquet.py
```

Kết quả sinh ra trong `data/processed/` (đã được chặn trong `.gitignore`, không đẩy lên Git):
- `pisa2022_global.parquet`: toàn bộ học sinh 80+ quốc gia/vùng lãnh thổ (55 cột).
- `pisa2022_vnm.parquet`: toàn bộ học sinh Việt Nam (`CNT == "VNM"`, 135 cột gồm cả `W_FSTURWT1..80`).
- `pisa2022_school.parquet`: dữ liệu trường học (9 cột chính).
