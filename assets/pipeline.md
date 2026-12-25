# Quy trình đánh giá ẩn danh

```mermaid
flowchart TD
    A["Dữ liệu nguồn"] --> B["Kiểm tra SHA-256, chọn QI, SA và nhãn"]
    B --> C["Chia tập, kiểm tra trùng mã hoặc cụm"]
    C --> T["Train"]
    C --> V["Validation"]
    C --> E["Test"]
    T --> M["Mondrian: mức rủi ro tham chiếu"]
    T --> P["Phân hoạch và tổng quát hóa QI"]
    M --> P
    P --> R["Đo k, l, t, rủi ro và sai số truy vấn"]
    P --> F["Huấn luyện bộ phân loại"]
    V --> S["Chọn cấu hình và khóa ngưỡng"]
    F --> S
    R --> S
    S --> D["Dự đoán với ba seed"]
    E --> D
    D --> Q["AUPRC, AUROC, Macro-F1 và lỗi theo nhóm"]
    Q --> H["So sánh ghép cặp với phương pháp đối chứng"]
```

Với CMS, nhóm tuổi và bậc chi phí được tính từ hồ sơ năm 2008. Nhãn cho biết
có phát sinh chi trả nội trú năm 2009 hay không. Các phương pháp dùng chung
cách chia tập và 120 truy vấn đếm. Ngưỡng phân loại được chọn trên Validation
trước khi tính chỉ số trên Test.

[Quy trình chạy](../README.md) · [Bảng kết quả](tables/) · [Biểu đồ](figures/)
