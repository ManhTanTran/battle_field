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
| Easy → Hard | `easy_20p_tau003/easy.pt` chơi trên Hard | 85% | 28,8% |

Bản trung bình của Hard 35 phút: thắng base 95%, mất 55,7%.

Bản Hard 35 phút gặp bot (đỏ / xanh): rush 10 / 10, hold3 100 / 100, retreat 30 / 40. Nó thắng base tốt nhưng yếu với bot.

### Kế hoạch

1. **Easy → Hard còn thiếu (85%).** Train Easy τ = 0,03 thêm 2 seed, 25 phút mỗi seed (đang chờ GPU). Chọn seed bằng bot trên Hard, không dùng base policy.
2. Notebook chính thức `A_value_based`, tổng 60 phút:
   - Easy 25 phút, τ = 0,03 → `vdn_easy.pt`.
   - Hard 35 phút từ đầu, cấu hình cũ → `vdn_hard.pt`.
3. Chọn bản cuối hay bản trung bình bằng bot và đấu trực tiếp.
4. Còn mở: hạ số quân bị mất trên Hard (thử nhiệt độ khi xuất file, hoặc Hard có Munchausen nhưng train lâu hơn).
