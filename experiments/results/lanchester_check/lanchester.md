# Kiểm chứng Lanchester trên Hard

Mỗi ô dùng 50 trận. Giá trị lần lượt là tỷ lệ thắng, tỷ lệ quân chết và điểm S. Cột đỏ/xanh chỉ phía của mô hình. Mỗi ô tính thống kê từ phía mô hình.
Seed chính `76000000`. Thiết bị suy luận `Intel Core i7-12700F (WSL, 4 tiến trình)`. Tổng thời gian đánh giá 617.0 giây.
Các cặp chính dùng chung dải seed bản đồ. Mỗi trận giới hạn 500 lượt. Mô hình lấy mẫu hành động từ logits của checkpoint. Tỷ lệ quân chết tính trên 81 quân ban đầu mỗi trận.
Điểm S = 0.8 × (W + 0.5 × D) + 0.2 × (kill% − death% + 100) / 200, với W và D là tỷ lệ thắng và hòa trong [0, 1].

## Đối đầu trực tiếp v08b và v01 trên Kaggle T4

Chạy suy luận từ hai checkpoint `hard.pt` trên Hard bằng `bzrl.eval.measure.play`. Cả hai cấu hình đổi phía dùng chung dải seed `76000000–76000049` với 50 trận mỗi cấu hình. Lượt Tesla T4 hoàn tất 100 trận trong 86,14 giây. [JSON đối đầu](v08b_vs_v01_t4.json) · [Notebook Kaggle](https://www.kaggle.com/code/trnmnhtn/bz-step-v08b-v01-hard-t4)

| Đỏ | Xanh | Đỏ thắng | Hòa | Xanh thắng | Đỏ chết | Xanh chết | S đỏ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v08b_mappo_lg3` | `v01_mappo` | 39/50 | 0/50 | 11/50 | 65,7% | 86,7% | 0,745 |
| `v01_mappo` | `v08b_mappo_lg3` | 20/50 | 0/50 | 30/50 | 79,1% | 71,6% | 0,413 |

**`v08b_mappo_lg3` thắng nhiều trận hơn trong lượt đấu này, 69/100 so với 31/100.** Có 0 trận hòa. Điểm S trung bình khi tính đều hai phía là **0,666** cho v08b và **0,334** cho v01.

## Kết luận

- **Điều kiện Subtask B:** Cả bốn mô hình cầm đỏ đều thắng 50/50 trận trước từng preset Lanchester xanh, tổng cộng 600/600. Khi đổi phía, mô hình thắng thêm 600/600. Kết quả bác bỏ nhận định cho ba preset và bốn checkpoint đã thử.
- **Chiến thuật và lợi thế phía xanh:** Rush tự đấu cho xanh thắng 47/50, đỏ thắng 2/50 và hòa 1/50 trên dải seed này. Trong các cặp với mô hình đỏ, rush xanh và focus xanh giữ tỷ lệ thắng của mô hình ở 76–100% và 82–100%. Chúng làm mô hình mất 71.8–86.4% quân, so với 0.0–44.8% trước Lanchester xanh. Lanchester đỏ thua rush xanh cả 150 trận. Khi đổi phía, chỉ preset aggressive xanh thắng được rush đỏ, 7/50 trận.
- **Mô hình chịu tốt nhất:** `v05c_mappo_league2`, với S trung bình 0.985 khi cầm đỏ và 0.987 qua cả hai phía trước ba preset.
- **Preset nguy hiểm nhất:** aggressive làm mô hình mất trung bình 37.3% quân qua cả hai phía, so với 17.4% của balanced và 3.3% của cautious. Điểm S trung bình của mô hình trước aggressive là 0.961.
- **Độ dao động theo seed:** Cả tám cặp chạy lại với balanced vẫn thắng 50/50 từ phía mô hình. Chênh lệch tuyệt đối lớn nhất là 1.33 điểm phần trăm về tỷ lệ chết và 0.00133 về S.

Các bảng chi tiết bên dưới dùng [JSON CPU](lanchester.json). Lượt CPU chạy bốn tiến trình độc lập. Cả hai lượt đều dùng `bzrl.eval.measure.play` với 58 cặp và 2.900 trận mỗi lượt. Các mô hình đỏ thắng toàn bộ trận gặp Lanchester trên cả hai thiết bị, nên không có trận thua đủ điều kiện để ghi lại.

## Đối chiếu với Kaggle Tesla T4

Lượt Kaggle đã hoàn tất. Hai lượt có cùng bốn SHA-256 checkpoint, preset, cặp đấu và seed. Thời gian đánh giá là **958,94 giây** trên Kaggle Tesla T4 và **616,95 giây** trên CPU i7-12700F. T4 chạy các cặp tuần tự với PyTorch `2.11.0+cu130`, còn lượt CPU chạy bốn tiến trình với PyTorch `2.15.0+cu132`. Thời gian phản ánh toàn bộ pipeline trên mỗi cấu hình, gồm cả mô phỏng trên CPU. [JSON T4](lanchester_t4.json) · [Notebook Kaggle, phiên bản 1](https://www.kaggle.com/code/tung12122006/bz-step-lanchester-check-gpu)

| Nhóm | Số cặp | Δ thắng tối đa (điểm %) | Δ chết tối đa (điểm %) | Δ S tối đa |
| --- | ---: | ---: | ---: | ---: |
| Mô hình gặp Lanchester | 24 | 0,00 | 1,88 | 0,0019 |
| Mô hình gặp rush/focus | 16 | 12,00 | 1,80 | 0,1077 |
| Các heuristic đấu với nhau | 10 | 0,00 | 0,00 | 0,0000 |
| Lặp balanced với seed khác | 8 | 0,00 | 1,31 | 0,0013 |

Chênh lệch trong bảng là giá trị tuyệt đối lớn nhất theo từng nhóm. Kết quả trên T4 xác nhận kết luận chính. Các mô hình thắng **600/600** khi cầm đỏ và **600/600** khi cầm xanh trước Lanchester. `v05c_mappo_league2` vẫn đứng đầu, với S trung bình **0,9854** khi cầm đỏ. Preset `aggressive` vẫn gây thiệt hại nhiều nhất, trung bình **37,39%** quân của mô hình qua cả hai phía. Khi đổi seed trên T4, cả tám cặp `balanced` vẫn đạt 50/50 và tỷ lệ chết dao động tối đa 2,05 điểm phần trăm.

Cả mười cặp chỉ dùng heuristic khớp ở mọi chỉ số trận đấu. Mức chênh lớn nhất về tỷ lệ thắng và S nằm ở `v02_vdn` cầm xanh gặp rush đỏ. CPU đạt **39/50 (78%)**, S **0,7560**. T4 đạt **33/50 (66%)**, S **0,6483**. Mô hình lấy mẫu hành động trên thiết bị chạy suy luận. Cùng seed giữ nguyên dải bản đồ, còn chuỗi mẫu hành động có thể khác giữa hai runtime. Khi mô hình cầm đỏ trên T4, rush/focus vẫn gây thiệt hại lớn hơn cả ba preset Lanchester ở từng mô hình.

## Lanchester

| Mô hình | cautious đỏ | cautious xanh | balanced đỏ | balanced xanh | aggressive đỏ | aggressive xanh |
| --- | --- | --- | --- | --- | --- | --- |
| v01_mappo | 100% / 0.2% / 1.000 | 100% / 0.1% / 1.000 | 100% / 17.3% / 0.983 | 100% / 12.2% / 0.988 | 100% / 44.8% / 0.955 | 100% / 34.6% / 0.965 |
| v02_vdn | 100% / 0.3% / 1.000 | 100% / 0.3% / 1.000 | 100% / 20.3% / 0.980 | 100% / 18.8% / 0.981 | 100% / 41.4% / 0.959 | 100% / 38.0% / 0.962 |
| v05c_mappo_league2 | 100% / 0.0% / 1.000 | 100% / 0.0% / 1.000 | 100% / 10.6% / 0.989 | 100% / 8.9% / 0.991 | 100% / 35.4% / 0.965 | 100% / 25.9% / 0.974 |
| v08b_mappo_lg3 | 100% / 12.9% / 0.987 | 100% / 12.7% / 0.987 | 100% / 26.6% / 0.969 | 100% / 24.6% / 0.969 | 100% / 42.2% / 0.952 | 100% / 36.5% / 0.954 |

## Đối chứng

| Mô hình | rush đỏ | rush xanh | focus đỏ | focus xanh |
| --- | --- | --- | --- | --- |
| v01_mappo | 98% / 83.5% / 0.903 | 100% / 81.0% / 0.914 | 98% / 82.4% / 0.896 | 100% / 80.3% / 0.916 |
| v02_vdn | 76% / 86.4% / 0.723 | 78% / 86.4% / 0.756 | 82% / 85.3% / 0.775 | 94% / 84.2% / 0.864 |
| v05c_mappo_league2 | 100% / 77.9% / 0.922 | 100% / 75.6% / 0.924 | 100% / 75.7% / 0.924 | 100% / 74.5% / 0.926 |
| v08b_mappo_lg3 | 96% / 72.6% / 0.885 | 98% / 71.0% / 0.904 | 100% / 71.8% / 0.911 | 100% / 70.3% / 0.912 |

## Đấu giữa các heuristic

Các chỉ số dưới đây tính theo phía đỏ.

| Đỏ | Xanh | Thắng / chết / S của đỏ |
| --- | --- | --- |
| rush | rush | 4% / 99.7% / 0.127 |
| lanchester_cautious | rush | 0% / 100.0% / 0.003 |
| rush | lanchester_cautious | 100% / 7.0% / 0.993 |
| lanchester_cautious | lanchester_cautious | 0% / 100.0% / 0.000 |
| lanchester_balanced | rush | 0% / 100.0% / 0.015 |
| rush | lanchester_balanced | 100% / 51.3% / 0.949 |
| lanchester_balanced | lanchester_balanced | 0% / 100.0% / 0.014 |
| lanchester_aggressive | rush | 0% / 100.0% / 0.040 |
| rush | lanchester_aggressive | 86% / 77.4% / 0.809 |
| lanchester_aggressive | lanchester_aggressive | 0% / 99.8% / 0.043 |

## Kiểm tra seed khác

Preset `lanchester_balanced` chạy lại với seed `76100000`. Δ là giá trị ở lần chạy lại trừ giá trị ở lần đầu.

| Mô hình | Phía | Thắng / chết / S | Δ thắng | Δ S |
| --- | --- | --- | --- | --- |
| v01_mappo | đỏ | 100% / 17.1% / 0.983 | +0 đpt | +0.000 |
| v01_mappo | xanh | 100% / 12.0% / 0.988 | +0 đpt | +0.000 |
| v02_vdn | đỏ | 100% / 21.2% / 0.979 | +0 đpt | -0.001 |
| v02_vdn | xanh | 100% / 19.0% / 0.981 | +0 đpt | -0.000 |
| v05c_mappo_league2 | đỏ | 100% / 9.3% / 0.991 | +0 đpt | +0.001 |
| v05c_mappo_league2 | xanh | 100% / 8.2% / 0.992 | +0 đpt | +0.001 |
| v08b_mappo_lg3 | đỏ | 100% / 26.6% / 0.970 | +0 đpt | +0.001 |
| v08b_mappo_lg3 | xanh | 100% / 25.0% / 0.969 | +0 đpt | +0.000 |
