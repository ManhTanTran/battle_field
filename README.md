# MAgent Battle-Zones: kết quả training phần A

Kết quả train hai thuật toán bằng self-play cho bài MAgent Battle-Zones. Base policy chỉ dùng để đánh giá, không dùng để train hay chọn checkpoint.

| Nhánh | Nội dung |
|---|---|
| `MAPPO` | Trọng số, log và kết quả của 3 lần train MAPPO: train riêng, train liên tục lần 1, train liên tục lần 2 |
| `VDN` | Kế hoạch và kết quả VDN giai đoạn 3 (train liên tục Easy → Hard) và giai đoạn 4 (train riêng) |

Số liệu: policy chơi đỏ, 20 trận mỗi dòng, seed riêng (không phải seed chấm chính thức). Train trên GPU Kaggle (T4).
