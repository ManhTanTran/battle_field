# Kiểm chứng Lanchester trên Hard

Mỗi ô dùng 50 trận. Giá trị lần lượt là tỷ lệ thắng, tỷ lệ quân chết và điểm S. Cột đỏ/xanh chỉ phía của mô hình. Mỗi ô tính thống kê từ phía mô hình.
Seed chính `76000000`. Thiết bị suy luận `Intel Core i7-12700F (WSL, 4 tiến trình)`. Tổng thời gian đánh giá 617.0 giây.
Các cặp chính dùng chung dải seed bản đồ. Mỗi trận giới hạn 500 lượt. Mô hình lấy mẫu hành động từ logits của checkpoint. Tỷ lệ quân chết tính trên 81 quân ban đầu mỗi trận.
Điểm S = 0.8 × (W + 0.5 × D) + 0.2 × (kill% − death% + 100) / 200, với W và D là tỷ lệ thắng và hòa trong [0, 1].

## Kết luận

- **Điều kiện Subtask B:** Cả bốn mô hình cầm đỏ đều thắng 50/50 trận trước từng preset Lanchester xanh, tổng cộng 600/600. Khi đổi phía, mô hình thắng thêm 600/600. Kết quả bác bỏ nhận định cho ba preset và bốn checkpoint đã thử.
- **Chiến thuật và lợi thế phía xanh:** Rush tự đấu cho xanh thắng 47/50, đỏ thắng 2/50 và hòa 1/50 trên dải seed này. Trong các cặp với mô hình đỏ, rush xanh và focus xanh giữ tỷ lệ thắng của mô hình ở 76–100% và 82–100%. Chúng làm mô hình mất 71.8–86.4% quân, so với 0.0–44.8% trước Lanchester xanh. Lanchester đỏ thua rush xanh cả 150 trận. Khi đổi phía, chỉ preset aggressive xanh thắng được rush đỏ, 7/50 trận.
- **Mô hình chịu tốt nhất:** `v05c_mappo_league2`, với S trung bình 0.985 khi cầm đỏ và 0.987 qua cả hai phía trước ba preset.
- **Preset nguy hiểm nhất:** aggressive làm mô hình mất trung bình 37.3% quân qua cả hai phía, so với 17.4% của balanced và 3.3% của cautious. Điểm S trung bình của mô hình trước aggressive là 0.961.
- **Độ dao động theo seed:** Cả tám cặp chạy lại với balanced vẫn thắng 50/50 từ phía mô hình. Chênh lệch tuyệt đối lớn nhất là 1.33 điểm phần trăm về tỷ lệ chết và 0.00133 về S.

Lượt dùng để báo cáo gồm 58 cặp và 2.900 trận, chạy trên CPU bằng bốn tiến trình độc lập với cùng pipeline `bzrl.eval.measure.play`. Tài khoản Kaggle ban đầu hết hạn mức GPU. Lượt T4 dùng token mới vẫn đang trong hàng đợi tại thời điểm chốt số liệu. Các mô hình đỏ thắng toàn bộ trận gặp Lanchester nên không có trận thua đủ điều kiện để ghi lại.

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
