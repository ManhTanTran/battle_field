# Luồng cải tiến trên Hard: QMIX → VDN → MAPPO

**QMIX → VDN → MAPPO là thứ tự trình bày.** Quan hệ giữa các lần chạy và kết quả theo từng phe nằm trong [tiến trình thí nghiệm](TIEN_TRINH_THI_NGHIEM.md).

Trong ablation v09, VDN và QMIX dùng cùng lịch Easy 20 → Hard 30 phút. Hai lượt chạy lại VDN thắng v01 khi cầm đỏ lần lượt 4% và 74%. Qua nhóm đối thủ chung, mức chênh giữa hai thuật toán nằm trong dao động quan sát được giữa các seed. Trong 400 trận đấu chéo, VDN thắng 69%, QMIX thắng 29,5% và hòa 1,5% với bốn checkpoint đã thử. [Báo cáo ablation](ABLATION_VDN_QMIX.md) · [JSON đấu chéo](../experiments/results/v09_cross/benchmark.json)

Dùng **QMIX Hard của đồng đội làm mốc**, thử xem cấu hình **VDN Hard** cải thiện ở đâu, rồi đối chiếu với **MAPPO Hard**. Đây là thứ tự trình bày kết quả. Mỗi bước dùng một checkpoint riêng; tài liệu hiện có chưa xác nhận thứ tự phát triển của ba mô hình. [PR #1](https://github.com/ManhTanTran/battle_field/pull/1)

## 1. QMIX Hard: mốc ban đầu

**Câu hỏi.** QMIX Hard xử lý thế nào khi cầm đỏ trên map Hard? Trước Attack và Defense, QMIX thắng **0/10** và **1/10** khi cầm đỏ. Khi cầm xanh, QMIX thắng **10/10 ở cả hai cặp**. Vì vậy, nhìn riêng phe đỏ làm rõ điểm yếu mà tỷ lệ thắng gộp 50–55% dễ che khuất.

**Bước tiếp theo.** Dùng hai heuristic này làm đối thủ chung, đồng thời cho VDN Hard đấu trực tiếp với QMIX Hard.

## 2. QMIX Hard → VDN Hard: cải thiện rõ khi cầm đỏ

**Thay đổi được thử.** VDN dùng soft-Q với τ=0,03, Munchausen và giá trị tập trung. Cấu hình đã chốt train Easy 20 phút rồi tiếp tục cùng trọng số trên Hard 30 phút.

**Kết quả.** VDN Hard thắng QMIX Hard **17/20** khi đổi phe, trong đó thắng **8/10** khi cầm đỏ. Trước hai heuristic chung, VDN nâng số trận thắng cầm đỏ từ **0 lên 6/10** trước Attack và từ **1 lên 7/10** trước Defense. Tỷ lệ mất quân gộp hai phe giảm từ **91,0% xuống 88,6%** trước Attack và từ **90,1% xuống 82,5%** trước Defense.

**Quyết định.** VDN Hard là mốc value-based tốt hơn trong các cặp đã đo. Checkpoint Hard cũng quan trọng: trước cùng QMIX Hard, VDN Easy chỉ thắng **6/20** trên map Hard. Hai checkpoint có hiệu suất khác nhau; phép đo này chưa tách riêng tác dụng của τ, phần thưởng bổ sung và giai đoạn train Hard.

## 3. VDN Hard → MAPPO Hard: tăng thêm tỷ lệ thắng trước đối thủ chung

**Thay đổi được thử.** Chuyển sang actor–critic MAPPO và train Hard từ đầu trong 35 phút. Bản nộp dùng train riêng, sau các thử nghiệm train nối tiếp và trung bình trọng số.

**Kết quả.** MAPPO Hard thắng **10/10** khi cầm đỏ ở mỗi cặp heuristic, tăng **4 trận** trước Attack và **3 trận** trước Defense so với VDN Hard. Tỷ lệ mất quân gộp hai phe giảm tiếp xuống **83,1%** và **79,9%**. Trước đối thủ chung QMIX Hard, MAPPO thắng **20/20**, VDN thắng **17/20**.

| Mốc trên Hard | Thắng Attack khi cầm đỏ | Thắng Defense khi cầm đỏ | Thắng gộp trước QMIX Hard |
|---|---:|---:|---:|
| QMIX Hard | 0/10 | 1/10 | — |
| VDN Hard | 6/10 | 7/10 | 17/20 |
| MAPPO Hard | 10/10 | 10/10 | 20/20 |

**Quyết định.** Kết quả trước ba đối thủ chung ủng hộ việc giữ MAPPO Hard làm policy đề cử. Trong giải đấu nhanh nội bộ, MAPPO và VDN đều thắng **4/6 khi cầm đỏ** trước nhau, ở hai lượt riêng. Bảng đối chiếu của nhóm chưa có cặp MAPPO–VDN đủ lớn để kết luận về đấu trực tiếp. [Giải đấu nhanh nội bộ](https://github.com/ManhTanTran/battle_field/blob/6ad0be9/phan_B/giai_dau_quick_7_12.json)

## 4. Sau MAPPO Hard: thử cải tiến thêm rồi chốt

Bảng dưới theo dõi các thử nghiệm dẫn đến cấu hình MAPPO và VDN đã chốt, cùng những lần thử mở rộng sau đó. Các chỉ số giải đấu nội bộ dùng bộ đối thủ riêng.

| Bước | Thay đổi | Bằng chứng và quyết định |
|---|---|---|
| MAPPO: train riêng → thử nối tiếp 1 và 2 | Thử warm start Easy → Hard và trung bình trọng số | MAPPO train riêng thắng chain 2 bản cuối 78,8% và bản trung bình 90% trong đấu chéo Hard hai phe. Đây là các lần chạy cụ thể. Giữ train riêng cho v01. |
| VDN: từ Hard riêng → dò τ → nối tiếp | V tập trung, Munchausen, dò τ trên Easy, giữ τ=0,03 | Ở lượt dò 20 phút seed 1, τ=0,03 đạt điểm thắng bot gộp 70,0% trên Easy và 49,2% trên Hard; τ=0,05 dẫn vòng tròn Easy (85,6% so với 76,2%). Chốt v02 Easy 20 → Hard 30, chọn bản trung bình bằng bot. |
| Sau khi có v01/v02: đo 5 heuristic nội bộ | 50 trận/cặp trên Hard, ứng viên cầm đỏ | S trung bình MAPPO 0,912, VDN 0,830. VDN gặp flank thắng 64%. Đây là một bộ đối thủ khác với hai heuristic của đồng đội. |
| v03: thêm heuristic khi train và thưởng giữ quân | v03b tăng tỷ lệ cầm đỏ trong trận gặp bot/bản cũ | S heuristic 0,927 và S base 0,987, nhưng thắng v01 0% trong đấu trực tiếp cầm đỏ. Loại. |
| v04–v05: league với đối thủ đa dạng | Fine-tune từ bản cũ, rồi mở rộng league với PFSP | v04b thắng v01 84%; v05c thắng 94%. Tổng thời gian ghi nhận 90,3 và 125,3 phút, vượt ngân sách 60 phút. |
| v06–v08: thu league về ngân sách | Snapshot cùng lần chạy, train song song, rồi league 1 hoặc 3 model cũ | v06a đạt 86% trước v01 nhưng S heuristic 0,894; v07 tốt nhất 57% trước v01; v08a/b đạt 48%/80%. v08b vẫn chỉ thắng v00b 7%; dữ liệu ghi trong repo là một seed và dùng đối thủ train ngoài notebook. Giữ v01 đã nộp. |

Nguồn. [Nhánh MAPPO](https://github.com/ManhTanTran/battle_field/blob/MAPPO/README.md) · [Nhánh VDN](https://github.com/ManhTanTran/battle_field/blob/VDN/README.md) · [Leaderboard](https://github.com/ManhTanTran/battle_field/blob/addd8a1dde62386191ecd8f3b54991e9d47d08e1/experiments/LEADERBOARD.md)

## 5. Mốc đánh giá chính thức với base policy của môn

Từng ô gồm tỷ lệ thắng / tỷ lệ mất quân. Mô hình cầm đỏ. Base policy chỉ dùng để đánh giá.

| Train → đánh giá | Số trận | MAPPO v01 | VDN v02 | QMIX |
|---|---:|---:|---:|---|
| Easy → Easy | 20 | 100% / 42,2% | 95% / 61,8% | Chưa có CSV |
| Hard → Hard | 50 | 100% / 25,6% | 100% / 39,8% | Chưa có CSV |
| Easy → Hard | 50 | 98% / 45,7% | 88% / 61,7% | Chưa có CSV |

Nguồn. [results_A.json](https://github.com/ManhTanTran/battle_field/blob/addd8a1dde62386191ecd8f3b54991e9d47d08e1/submissions/phan_A/results_A.json)

## 6. Giới hạn và phép đo tiếp theo

- Notebook QMIX có mục đối chiếu Base-easy/Base-hard, nhưng CSV đã push chỉ có MAPPO, VDN và heuristic. Repo cũng chưa có notebook train, thời gian train, log hay checksum xác nhận chính xác checkpoint MAPPO/VDN đã được nạp cho lần xuất CSV. Gắn kết luận với các nhãn CSV, giữ cột QMIX gặp base trống và chưa kết luận về ngân sách train QMIX.
- CSV đã gộp kill/death của hai phe. Bảng này dùng riêng win đỏ từ CSV, còn tỷ lệ mất quân ghi rõ là gộp. Điểm S_B cầm đỏ cần đủ win, hòa, kill và death theo đúng phe; cùng seed đầu vẫn chưa đủ để gộp hai giao thức đánh giá.
- Khi cập nhật benchmark chuẩn, thêm QMIX và hai heuristic làm đối thủ đánh giá, chạy Hard 50 trận/cặp với cùng seed, cùng cách nạp checkpoint và cùng evaluator cho v01, v02 và các ứng viên league. Lưu SHA-256 trọng số và số liệu theo phe. Giữ kết quả đó ở bảng thí nghiệm riêng và giữ nguyên policy đã nộp.

## 7. Kết quả 200 trận QMIX Hard theo phe

QMIX Hard gặp mỗi heuristic 50 trận khi cầm đỏ và 50 trận khi cầm xanh. Mỗi lượt dùng cùng dãy seed bản đồ từ `76000000` đến `76000049`, với tối đa 500 bước mỗi trận. Seed lấy mẫu của QMIX là `76000000`. Heuristic tấn công dùng seed `11`, heuristic phòng thủ dùng seed `22`.

| Đối thủ | Phe QMIX | Số trận | Thắng | Hòa | Thua | Mất quân trung bình |
|---|---|---:|---:|---:|---:|---:|
| Heuristic-attack | Đỏ | 50 | 2% | 0% | 98% | 99,38% |
| Heuristic-attack | Xanh | 50 | 100% | 0% | 0% | 82,12% |
| Heuristic-defense | Đỏ | 50 | 6% | 2% | 92% | 99,21% |
| Heuristic-defense | Xanh | 50 | 96% | 2% | 2% | 80,32% |

Tỷ lệ mất quân được tính trên quân của QMIX trong từng lượt. Báo cáo lưu đầy đủ số liệu và SHA-256 của checkpoint. [JSON kết quả 200 trận QMIX Hard](../experiments/results/v00a_qmix/arena_hard_50_per_side_seed76000000.json)

## Phụ lục A. Bảng số liệu gốc

### A.1. Đấu trực tiếp trên Easy và Hard

Mỗi ô là tỷ lệ thắng của **QMIX** theo thứ tự **gộp / đỏ / xanh**. Một cặp trên một map gồm 20 trận, 10 mỗi phe. Hai phe dùng cùng dãy seed bản đồ; cấu hình notebook đặt seed đầu 20261216, tối đa 500 bước và lấy mẫu theo logits.

| Map | Checkpoint QMIX | Gặp MAPPO Easy | Gặp MAPPO Hard | Gặp VDN Easy | Gặp VDN Hard |
|---|---|---:|---:|---:|---:|
| Easy | Easy | 0% / 0% / 0% | 0% / 0% / 0% | 25% / 10% / 40% | 5% / 0% / 10% |
| Easy | Hard | 0% / 0% / 0% | 0% / 0% / 0% | 10% / 20% / 0% | 5% / 10% / 0% |
| Hard | Easy | 0% / 0% / 0% | 0% / 0% / 0% | 50% / 60% / 40% | 10% / 10% / 10% |
| Hard | Hard | 10% / 10% / 10% | 0% / 0% / 0% | 70% / 70% / 70% | 15% / 10% / 20% |

- Trên Hard, QMIX Hard thua MAPPO Hard **20/20** (không hòa). Gặp VDN Hard, QMIX Hard thắng **3/20**, thua **17/20**, không hòa. Khi đảo góc nhìn thành VDN cầm đỏ, VDN thắng **8/10** trận từ lượt QMIX cầm xanh.
- QMIX Hard thắng **14/20** trước VDN Easy trên Hard. Kết quả này chỉ ra điểm yếu của checkpoint Easy khi chuyển map, trong khi VDN Hard thắng **17/20** trước cùng QMIX Hard.

### A.2. Kết quả chi tiết trước hai heuristic

`Heuristic-attack` ưu tiên địch kề máu thấp rồi áp sát, rút khi máu thấp. `Heuristic-defense` chỉ tiến khi đủ quân theo tỷ lệ cục bộ, có cơ chế rút về ô xanh. Bảng Hard dùng cùng định dạng **gộp / đỏ / xanh**. Các dòng QMIX gặp heuristic trùng nhau ở hai CSV và chỉ được tính một lần.

| Checkpoint | Gặp Attack | Gặp Defense | Mất quân gộp Attack / Defense |
|---|---:|---:|---:|
| MAPPO Easy | 95% / 90% / 100% | 100% / 100% / 100% | 82,8% / 78,8% |
| MAPPO Hard | 100% / 100% / 100% | 100% / 100% / 100% | 83,1% / 79,9% |
| VDN Easy | 40% / 60% / 20% | 30% / 40% / 20% | 94,8% / 95,1% |
| VDN Hard | 60% / 60% / 60% | 75% / 70% / 80% | 88,6% / 82,5% |
| QMIX Easy | 50% / 0% / 100% | 50% / 0% / 100% | 90,8% / 88,9% |
| QMIX Hard | 50% / 0% / 100% | 55% / 10% / 100% | 91,0% / 90,1% |

Trên Hard, MAPPO Hard thắng cả 10 trận cầm đỏ trước mỗi heuristic nhưng vẫn mất trung bình khoảng 80–83% quân khi gộp hai phe. VDN Hard thắng 6/10 và 7/10 khi cầm đỏ. QMIX Hard thắng 0/10 và 1/10 khi cầm đỏ, rồi thắng 10/10 khi cầm xanh ở cả hai cặp. Vì thế tỷ lệ gộp 50–55% che mất chênh lệch theo phe.

Nguồn hai bảng. [CSV QMIX–MAPPO](https://github.com/ManhTanTran/battle_field/blob/addd8a1dde62386191ecd8f3b54991e9d47d08e1/dual-assets/results/duel_results_mappo.csv) · [CSV QMIX–VDN](https://github.com/ManhTanTran/battle_field/blob/addd8a1dde62386191ecd8f3b54991e9d47d08e1/dual-assets/results/duel_results_vdn.csv) · [Notebook đấu thử](https://github.com/ManhTanTran/battle_field/blob/addd8a1dde62386191ecd8f3b54991e9d47d08e1/dual-assets/notebook/qmix_arena.ipynb)
