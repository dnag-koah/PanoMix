# PanoMix: thống kê

## Test (số lệnh theo bộ × nguồn × expect)

| bộ | nguồn | expect | số lệnh |
|---|---|---|---|
| S1 | aprs | one | 200 |
| S1 | eagle360 | one | 200 |
| S1 | panospace | one | 200 |
| S2 | aprs | one | 600 |
| S3 | aprs | one | 515 |
| S4 | hstar | one | 600 |
| S5 | pandora | all | 33 |
| S5 | pandora | none | 139 |
| S5 | pandora | one | 105 |
| S6 | pandora | all | 132 |
| S6 | pandora | ask | 138 |

## Train và dev (theo nguồn × expect)

| bộ | nguồn | expect | số lệnh |
|---|---|---|---|
| train | aprs | one | 6413 |
| train | hstar | one | 165 |
| train | pandora | all | 1322 |
| train | pandora | ask | 905 |
| train | pandora | none | 1709 |
| train | pandora | one | 1280 |
| train | panoworld | one | 6285 |
| dev | aprs | one | 708 |
| dev | hstar | one | 20 |
| dev | pandora | all | 142 |
| dev | pandora | ask | 92 |
| dev | pandora | none | 185 |
| dev | pandora | one | 144 |
| dev | panoworld | one | 748 |

## Loại vì rò rỉ (dòng train/dev trùng scene hoặc ảnh với test)

- aprs: 1419
- hstar: 2
- pandora: 21
- panoworld: 2

### Cỡ thành phần rò rỉ APRS (thành phần có ảnh test và ảnh APRS train; cỡ = số ảnh train + test)

| cỡ | số thành phần |
|---|---|
| 2 | 137 |
| 3 | 1 |
| 4 | 6 |
| 5–9 | 9 |
| 10–49 | 22 |
| ≥ 50 | 1 |

## S5/S6 theo mẫu câu × expect (ruling 23)

| phần | bộ | mẫu câu | loại | expect | số lệnh |
|---|---|---|---|---|---|
| test (ứng viên, chưa kiểm tay) | S5 | `find all the {cs}` | NONE | none | 37 |
| test (ứng viên, chưa kiểm tay) | S5 | `find all the {cs}` | PRESENT | all | 37 |
| test (ứng viên, chưa kiểm tay) | S5 | `find the {c}` | NONE | none | 38 |
| test (ứng viên, chưa kiểm tay) | S5 | `find the {c}` | PRESENT | one | 38 |
| test (ứng viên, chưa kiểm tay) | S5 | `is there {a} {c} here?` | NONE | none | 37 |
| test (ứng viên, chưa kiểm tay) | S5 | `is there {a} {c} here?` | PRESENT | one | 37 |
| test (ứng viên, chưa kiểm tay) | S5 | `where is the {c}?` | NONE | none | 38 |
| test (ứng viên, chưa kiểm tay) | S5 | `where is the {c}?` | PRESENT | one | 38 |
| test (ứng viên, chưa kiểm tay) | S6 | `find all the {cs}` | MULTI | all | 150 |
| test (ứng viên, chưa kiểm tay) | S6 | `find the {c}` | MULTI | ask | 150 |
| train + dev | S5 | `find all the {cs}` | NONE | none | 470 |
| train + dev | S5 | `find all the {cs}` | PRESENT | all | 470 |
| train + dev | S5 | `find the {c}` | NONE | none | 476 |
| train + dev | S5 | `find the {c}` | PRESENT | one | 476 |
| train + dev | S5 | `is there {a} {c} here?` | NONE | none | 482 |
| train + dev | S5 | `is there {a} {c} here?` | PRESENT | one | 482 |
| train + dev | S5 | `where is the {c}?` | NONE | none | 466 |
| train + dev | S5 | `where is the {c}?` | PRESENT | one | 466 |
| train + dev | S6 | `find all the {cs}` | MULTI | all | 994 |
| train + dev | S6 | `find the {c}` | MULTI | ask | 997 |

### Luật chỉ-chữ trên S5 (none vs có mặt; fit trên train S5, ngẫu nhiên = 0,50)

| đoán theo | train | test (ứng viên) |
|---|---|---|
| tên loại (canon) | 0.514 | 0.527 |
| mẫu câu | 0.500 | 0.500 |

## Ghi chú

- Đích train H* là hộp tổng hợp 60×40 độ quanh điểm `submit` (hos_sft không có hộp thật); detector không train trên các dòng này (train/det_data.det_rows).
- S1 phải báo **theo từng nguồn** (EAGLE-360 / PanoSpace / APRS UNIQ) bên cạnh số gộp: EAGLE-360, PanoWorld và HVS đã được train trên miền benchmark của chính họ, và hos_sft (train H*) có một ảnh trùng hệt ảnh test H* (đã loại ở trên, nhưng cho thấy độ gần miền).
- S5 test = 150 vắng mặt (NONE) + 150 đối chứng có mặt (PRESENT) cùng phân bố mẫu câu; báo balanced accuracy và theo mẫu câu.
- Đối thủ nhận ảnh ERP đã cuộn để hướng robot (heading) ở giữa ảnh (competitors/common.rolled), cả train lẫn test.
- Dev tách theo panorama: nhóm theo scene (PanoWorld theo YouTube id) và theo thành phần ảnh gần trùng (như rò rỉ).
- Các bộ dựa PANDORA (S5/S6) chỉ có ảnh trong nhà.
- PanoWorld train: ngoài trời, câu `find the X`, mỗi video một dòng (khung đầu); mọi khung đã tải của video đều được kiểm rò rỉ.
- Rò rỉ: đồ thị ảnh (sai khác trung bình < 8/255 trên ảnh 32×16 xám), loại mọi ảnh train cùng thành phần liên thông với ảnh test.
