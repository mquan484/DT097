# Đánh giá k-anonymity, l-diversity và t-closeness trên dữ liệu tổng hợp

Project cài đặt và đánh giá các thuật toán ẩn danh dữ liệu dạng bảng theo ba mô
hình `k-anonymity`, `l-diversity`, `t-closeness` trên bốn bộ dữ liệu y tế tổng
hợp (`cms_synpuf_s4`, `cdc_nhis_hud_cms`, `cdc_nhcs_ndi`, `israel_birth_2014`).
Chương trình gồm thuật toán `SafeAnonymity` cùng các thuật toán `Mondrian`,
`Top-Down Refinement (TDR)`, `InfoGain Mondrian` và `MDAV-generic`, đi kèm bộ
đánh giá mức mất thông tin, sai số truy vấn đếm, rủi ro liên kết, suy diễn thuộc
tính nhạy cảm, hiệu năng phân loại và công bằng nhóm.

## Yêu cầu

- Python 3.11 và Git trên Windows.
- Chạy các lệnh bên dưới bằng PowerShell từ thư mục gốc `DT097`.

## Cài đặt

Tải mã nguồn, tạo môi trường ảo và cài thư viện:

```powershell
git clone -c core.autocrlf=false https://github.com/mquan484/DT097.git
cd DT097
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Tải mã nguồn `k-AnonML` dùng cho `Mondrian`:

```powershell
git clone -c core.autocrlf=false https://github.com/fhstp/k-AnonML.git sources/k-AnonML
git -C sources/k-AnonML checkout --detach 160b63e973defe023357a0ca359e6223fb68573b
```

## Chạy chương trình

### Kiểm thử và kiểm tra mã nguồn

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src tests
```

### Chạy thử thuật toán SafeAnonymity

Chạy trên dữ liệu đã chia sẵn trong `data/` (có thể đổi `--dataset` sang
`cdc_nhis_hud_cms`, `cdc_nhcs_ndi` hoặc `israel_birth_2014`):

```powershell
.\.venv\Scripts\python.exe -m src.run_experiments fit --dataset cms_synpuf_s4 --threads 2
```

### Vẽ lại biểu đồ từ bảng dữ liệu

```powershell
.\.venv\Scripts\python.exe -m src.plot_figures
```

### Chạy lại toàn bộ thực nghiệm

Với bộ dữ liệu `cms_synpuf_s4`:

```powershell
.\.venv\Scripts\python.exe -m src.run_experiments tune --dataset cms_synpuf_s4 --threads 2
.\.venv\Scripts\python.exe -m src.run_experiments lock-thresholds --dataset cms_synpuf_s4 --threads 2
.\.venv\Scripts\python.exe -m src.run_experiments main --dataset cms_synpuf_s4 --threads 2
.\.venv\Scripts\python.exe -m src.run_experiments sweep --dataset cms_synpuf_s4 --threads 2
.\.venv\Scripts\python.exe -m src.run_experiments ablation --dataset cms_synpuf_s4 --threads 2
.\.venv\Scripts\python.exe -m src.run_experiments analyze --dataset cms_synpuf_s4 --threads 2
```

Với ba bộ dữ liệu còn lại:

```powershell
foreach ($ds in @('cdc_nhis_hud_cms', 'cdc_nhcs_ndi', 'israel_birth_2014')) {
    .\.venv\Scripts\python.exe -m src.run_experiments tune --dataset $ds --threads 2
    .\.venv\Scripts\python.exe -m src.run_experiments lock-thresholds --dataset $ds --threads 2
    .\.venv\Scripts\python.exe -m src.run_experiments external --dataset $ds --threads 2
}
```

Đánh giá trên nhiều bộ phân loại và xuất lại bảng tổng hợp:

```powershell
foreach ($ds in @('cms_synpuf_s4', 'cdc_nhis_hud_cms', 'cdc_nhcs_ndi', 'israel_birth_2014')) {
    .\.venv\Scripts\python.exe -m src.run_experiments classifiers --dataset $ds --threads 2
}
.\.venv\Scripts\python.exe -m src.export_tables --tables-dir results/tables
```
