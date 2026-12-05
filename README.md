# VDN: kế hoạch và kết quả giai đoạn 3 và 4

## Thiết kế

- VDN kiểu PQN: không replay buffer, không target network. Học trên lô lớn từ 64 trận song song, mục tiêu λ-return (λ = 0,95, γ = 0,985).
- `Q_tot` là tổng Q của các agent còn sống (`team_power=2`), cộng loss phụ theo reward riêng từng agent (`own_loss=1`).
- Chọn hành động bằng cách lấy mẫu từ softmax(Q / τ). File `.pt` xuất logits = advantage / τ, vì hàm chấm chính thức lấy mẫu từ logits.
- Q = V + A. V được nhìn toàn bản đồ, chỉ dùng khi train. Munchausen: cộng 0,9 · τ · log π(a) vào reward.
- ε-greedy từ 1,0 xuống 0,05 trong 15% đầu thời gian. Self-play: 75% trận đấu với chính nó, 25% với phiên bản cũ. Không dùng base policy hay bot viết tay để train.
- Reward: `dead_penalty=-1`, `attack_penalty=-0.02`, cộng reward tiến lại gần địch (hệ số 0,3).
- GPU Kaggle T4, seed 1.

Trước giai đoạn 3: thử khoảng 14 biến thể trên CPU và một ablation 15 phút trên GPU. Ablation cho thấy Munchausen với τ = 0,1 là cách duy nhất đạt mốc thắng bot rush (55% khi đỏ, 75% khi xanh).

## Thư mục

| Thư mục | Nội dung |
|---|---|
| `vdn/giai_doan_3/munch_tau01/` | Liên tục Easy 20 → Hard 30 phút, Munchausen τ = 0,1 |
| `vdn/giai_doan_3/sua_easy_10p/` | 4 cách sửa Easy, mỗi cách 10 phút: `nomunch`, `cold` (τ = 0,03), `approach` (thưởng tiến lại gần 1,0), `explore` (ε kéo dài 40%) |
| `vdn/giai_doan_3/tat_munch_easy/` | Liên tục, tắt Munchausen chỉ ở Easy |
| `vdn/giai_doan_3/tau003/` | Liên tục, τ = 0,03 ở cả hai giai đoạn |
| `vdn/giai_doan_4/hard_35p/` | Hard 35 phút từ đầu, cấu hình cũ (chưa có V toàn bản đồ, chưa có Munchausen) |
| `vdn/giai_doan_4/easy_20p_tau003/` | Easy 20 phút, τ = 0,03 (cùng file `easy.pt` với `tau003`) |
| `vdn/giai_doan_4/easy_25p_tau003_seed23/` | Easy 25 phút τ = 0,03, seed 2 (`e2`) và seed 3 (`e3`) |
| `vdn/giai_doan_4/do_tau/` | Dò τ: Easy 20 phút với τ = 0,01 / 0,02 / 0,05 / 0,07 (`t01`…`t07`), seed 1. `he_so_logits.txt`: dò hệ số nhân logits khi xuất |

`*_avg.pt` là bản trung bình trọng số. `*_10m.pt`, `*_20m.pt`, `*_30m.pt` là bản lưu giữa chừng. `log.txt` là log notebook, gồm cả kết quả đánh giá.

## Giai đoạn 3: train liên tục Easy 20 phút → Hard 30 phút

### Gặp base policy

Vai đỏ, 20 trận mỗi dòng. Ô ghi bản cuối / bản trung bình.

| Dòng chấm | Munchausen τ = 0,1 | Tắt Munchausen ở Easy | **τ = 0,03** |
|---|---|---|---|
| Easy → Easy | 0% / 0% | 10% / 15% | **100% (mất 8,5%)** / 85% |
| Hard → Hard | 80% (mất 71,9%) / 100% (mất 56,6%) | 95% (mất 88,1%) / 95% (mất 74,5%) | 90% (mất 49,6%) / 95% (mất 41,0%) |
| Easy → Hard | 0% / 0% | 20% / 0% | 85% / 75% |

### Vì sao Easy hỏng: thử 4 cách sửa (10 phút mỗi cách trên Easy)

Thắng bot trên Easy, khi chơi đỏ / xanh:

| Cách sửa | random | rush | hold3 | retreat | Cách chơi |
|---|---|---|---|---|---|
| Bỏ Munchausen | 100/100 | 0/0 | 15/10 | 0/0 | Đánh ngay từ đầu, Q dương |
| **τ = 0,03** | 100/100 | 0/5 | **80/80** | 5/30 | Đứng yên 4 phút rồi mới đánh |
| Thưởng tiến lại gần 1,0 | 0/0 | 0/0 | 0/0 | 0/0 | Vẫn đứng yên |
| ε-greedy kéo dài 40% | 100/100 | 0/0 | 0/0 | 0/0 | Phần lớn thời gian đứng yên |

Bản τ = 0,03 sau 10 phút gặp base: Easy → Easy thắng 95%, Easy → Hard thắng 85%.

Nguyên nhân: với τ = 0,1, phần Munchausen làm mọi Q âm ngay từ đầu. VDN học tránh đánh nhau trước khi kịp thấy lợi của việc diệt địch. Hạ τ thu nhỏ phần này, nên VDN thoát được.

### Gặp bot trên Hard (bản τ = 0,03, đỏ / xanh)

| Bản | rush | hold3 | retreat |
|---|---|---|---|
| Cuối | 22,5 / 40 | 15 / 27,5 | 57,5 / 65 |
| Trung bình | 87,5 / 92,5 | 77,5 / 72,5 | 100 / 97,5 |

Bản tắt Munchausen ở Easy, khi lên Hard, thắng cả 3 bot 100% ở cả hai phe, nhưng mất 74–88% quân khi gặp base.

## Giai đoạn 4: train riêng

### Bộ ghép tốt nhất hiện có

| Dòng chấm | Model | Thắng base | Mất |
|---|---|---|---|
| Easy → Easy | `easy_20p_tau003/easy.pt` | **100%** | 8,5% |
| Hard → Hard | `hard_35p/vdn.pt` | **100%** | 34,0% |
| Easy → Hard | `easy_25p_tau003_seed23/e2.pt` chơi trên Hard | **100%** | 50,3% |

Bản trung bình của Hard 35 phút: thắng base 95%, mất 55,7%.

Bản Hard 35 phút gặp bot (đỏ / xanh): rush 10 / 10, hold3 100 / 100, retreat 30 / 40. Nó thắng base tốt nhưng yếu với bot.

### Dò τ (Easy 20 phút, seed 1, mỗi ô 20 trận)

Chiến thắng TB vs bot = % thắng trung bình trước rush, hold3, retreat, gộp lượt đỏ và xanh. Chọn τ bằng bot và đấu trực tiếp, không bằng base policy.

| τ | Easy: rush / hold3 / retreat | Chiến thắng TB vs bot (Easy) | Chiến thắng TB vs bot (Hard) | Thắng base (E→E / H→H / E→H) |
|---|---|---|---|---|
| 0,01 | 2,5 / 32,5 / 12,5 | 15,8 | 14,2 | 100 / 100 / 100 |
| 0,02 | 0 / 30 / 5 | 11,7 | 12,5 | 15 / 15 / 30 |
| **0,03** | 47,5 / 72,5 / 90 | **70,0** | **49,2** | 100 / 90 / 85 |
| 0,05 | 2,5 / 32,5 / 12,5 | 15,8 | 13,3 | 100 / 100 / 100 |
| 0,07 | 0 / 50 / 5 | 18,3 | 19,2 | 100 / 100 / 100 |
| 0,1 | sụp: Q âm, tránh giao tranh | — | — | 0 / 80 / 0 (bản liên tục) |

- τ = 0,03 hơn hẳn khi gặp bot; các mức khác gần như không thắng được rush và retreat.
- Thắng base không phân biệt được các mức τ: 4/5 mức đều 100%.
- τ = 0,02 suýt sụp giữa chừng (Q âm, phút 3–6) rồi mới hồi, nên chỉ thắng base 15%.
- **Đấu vòng tròn trên Easy** (`dau_vong_tron.txt`, 40 trận mỗi cặp, đổi bên): tỉ lệ thắng trung bình τ0,05 85,6 · **τ0,03 76,2** · τ0,01 48,1 · τ0,02 26,2 · τ0,07 10,0. τ0,03 gặp τ0,05 là 45 / 55, gần như hoà. τ0,05 mạnh khi đấu mô hình khác nhưng thua bot rush/retreat, nên tính cả bot và đấu trực tiếp thì τ0,03 vẫn ổn định nhất.
- **Giới hạn:** mỗi τ chỉ 1 seed. Số của τ = 0,03 lấy từ `easy_20p_tau003/easy.pt` (seed khác, đo trên CPU), các mức còn lại đo trên Kaggle. Quan hệ τ → kết quả không đều đặn, nên phần lớn chênh lệch có thể do may rủi giữa các lần chạy. τ = 0,03 thêm 2 seed: xem bảng dưới.

### τ0,03 thêm 2 seed (Easy 25 phút, notebook `easy2`)

| Mô hình | Chiến thắng TB vs bot (Easy) | Chiến thắng TB vs bot (Hard) | Thắng base E→E / H→H / E→H | Mất quân khi gặp base |
|---|---|---|---|---|
| Seed cũ, 20 phút | 70,0 | 49,2 | 100 / 90 / 85 | 8,5–49,6% |
| Seed 2 (`e2.pt`) | 63,3 | **70,8** | **100 / 100 / 100** | 50–53% |
| Seed 3 (`e3.pt`) | 71,7 | 55,8 | 80 / 75 / 65 | 52–56% |

- Cả 3 seed của τ0,03 đều đạt 63–72 khi gặp bot trên Easy, trong khi các mức τ khác chỉ 12–18. Kết luận chọn τ = 0,03 lặp lại được, không phải may rủi.
- `e2.pt` là bản Easy tốt nhất hiện có: gặp bot trên Hard 70,8 (rush 35/50, hold3 90/100, retreat 85/65) và lần đầu Easy → Hard thắng base 100%.
- Nhược điểm: mất khoảng một nửa quân khi gặp base, nhiều hơn bản seed cũ.
- Thắng base vẫn lệch với thứ tự gặp bot: `e3` mạnh hơn `e2` trên Easy khi gặp bot nhưng chỉ thắng base 80%.

### Hệ số nhân logits khi xuất (chiến thắng TB vs bot, `he_so_logits.txt`)

Nhân logits ×k khi đánh tương đương dùng τ/k lúc chọn hành động, không cần train lại.

| Mô hình (map) | ×0,5 | ×0,75 | ×1 | ×1,5 | ×2 | ×3 |
|---|---|---|---|---|---|---|
| Easy 20 phút τ0,03 (Easy) | 62,5 | 70,8 | 70,0 | **80,8** | **80,8** | 79,2 |
| Easy 20 phút τ0,03 (Hard) | 41,7 | 48,3 | 49,2 | **55,8** | 50,8 | 51,7 |
| Hard 35 phút (Hard) | 43,3 | 45,8 | 45,8 | **53,3** | 47,5 | 47,5 |

Cả 3 đều tốt nhất ở khoảng ×1,5: trên Easy tăng ~10 điểm (chắc, vì ×1,5 đến ×3 đều quanh 80), trên Hard tăng 6–7 điểm (còn trong sai số ±10 của 20 trận).

### Kế hoạch

1. **Easy → Hard:** đã xong, seed 2 (`e2.pt`) thắng base 100% và mạnh nhất khi gặp bot trên Hard.
2. Notebook chính thức `A_value_based`, tổng 60 phút:
   - Easy 25 phút, τ = 0,03, seed 2 → `vdn_easy.pt`.
   - Hard 35 phút từ đầu, cấu hình cũ → `vdn_hard.pt`.
3. Chọn bản cuối hay bản trung bình bằng bot và đấu trực tiếp.
4. Giữ τ = 0,03 khi train. Cân nhắc nhân logits ×1,5 khi xuất, sau khi đo lại trên Hard với nhiều trận hơn.
5. Còn mở: hạ số quân bị mất trên Hard (Hard có Munchausen nhưng train lâu hơn).
