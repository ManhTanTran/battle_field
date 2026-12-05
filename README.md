# MAPPO: kết quả 3 lần train

| Thư mục | Lần train | Cách train |
|---|---|---|
| `mappo/rieng/` | Train riêng | Hard 35 phút từ đầu → `hard.pt`; Easy 20 phút từ đầu → `easy.pt` |
| `mappo/lien_tuc_1/` | Train liên tục lần 1 | Easy 20 phút → `easy.pt`, train tiếp chính trọng số đó trên Hard 30 phút → `hard.pt`, giữ nguyên lịch learning rate và entropy như train mới |
| `mappo/lien_tuc_2/` | Train liên tục lần 2 | Như lần 1, nhưng khi sang Hard hạ learning rate (0,3→0,1 lần) và entropy (0,004→0,002) |

Mỗi thư mục có:
- `easy.pt`, `hard.pt`: bản cuối (TorchScript, xuất logits).
- `*_avg.pt`: bản trung bình trọng số (mỗi vòng kéo 2% về trọng số mới). Chỉ có ở hai lần train liên tục.
- `*_10m.pt`, `*_20m.pt`, `*_30m.pt`: bản lưu giữa chừng.
- `*.pt.json`: số liệu trong lúc train. `log.txt`: log notebook, gồm cả kết quả đánh giá.

## Thiết kế chung

- Một actor dùng chung cho cả hai đội (quan sát đội xanh đã lật gương). Critic nhận quan sát riêng và trạng thái toàn cục.
- Self-play: 75% trận đấu với chính nó, 25% với phiên bản cũ. Không dùng base policy hay bot viết tay để train.
- Reward: `step_reward=0`, `dead_penalty=-1`, `attack_penalty=-0.02`, cộng reward tiến lại gần địch dạng potential (hệ số 0,3).
- GPU Kaggle T4, seed 1.

## Gặp base policy

Vai đỏ, 20 trận mỗi dòng. Ô ghi: tỉ lệ thắng, tỉ lệ quân mình bị mất.

| Dòng chấm | Riêng | Liên tục 1, cuối | Liên tục 1, trung bình | Liên tục 2, cuối | Liên tục 2, trung bình |
|---|---|---|---|---|---|
| Easy → Easy | 100%, 3,6% | 95%, 62,7% | 100%, 50,7% | 100%, 5,7% | 100%, 6,0% |
| Hard → Hard | 100%, 40,6% | 100%, 21,5% | 100%, 22,7% | 100%, 37,3% | 100%, 26,7% |
| Easy → Hard | 100%, 6,9% | 100%, 47,8% | 100%, 40,4% | 100%, 11,3% | 100%, 8,2% |
| Điểm kiểu phần B (Hard) | 0,959 | 0,937 | 0,939 | 0,960 | **0,973** |

Liên tục lần 1 trên Hard chỉ diệt 58–62% quân base: thắng nhưng trận kéo gần hết 500 bước. Điểm kiểu phần B = 0,8·(thắng + 0,5·hòa) + 0,2·(diệt − mất + 100)/200.

## Gặp bot viết tay trên Hard

Thắng khi chơi đỏ / xanh, 40 trận mỗi phe.

| Bản | rush | hold3 | retreat |
|---|---|---|---|
| Riêng | 100 / 100 | 100 / 100 | 100 / 100 |
| Liên tục 2, cuối | 95 / 95 | 97,5 / 100 | 100 / 100 |

## Đấu trực tiếp

80 trận mỗi cặp, mỗi bên chơi đỏ 40 trận và xanh 40 trận.

| Bản đồ | Cặp đấu | Kết quả |
|---|---|---|
| Hard | Riêng vs Liên tục 2 cuối | Riêng thắng 79% |
| Hard | Riêng vs Liên tục 2 trung bình | Riêng thắng 90% |
| Hard | Riêng (bản phút 30) vs Liên tục 2 cuối | Riêng thắng 70% |
| Hard | Liên tục 2 cuối vs Liên tục 2 trung bình | Bản cuối thắng 61% |
| Easy | Riêng vs Liên tục 2 cuối | Riêng thắng 97,5% |

Hai bản Easy được train y hệt nhau (20 phút từ đầu, cùng seed) mà một bản thắng bản kia 97,5%, nên các lần chạy chênh nhau rất nhiều. Mỗi cách mới chạy một lần, vì vậy chưa kết luận được cách train nào tốt hơn.

Bản riêng thắng bản lưu ở phút 10 của chính nó 39/40 trận, phút 20 32/40, nhưng phút 30 chỉ 12/40. Bản cuối chưa chắc là bản mạnh nhất.

## Kế hoạch chạy chính thức

1. Easy 20 phút → `mappo_easy.pt`, train tiếp Hard 30 phút theo cách của liên tục lần 2 → `mappo_hard.pt`.
2. Chọn bản cuối hay bản trung bình bằng bot và đấu trực tiếp, không dùng base policy.
3. Đề xuất MAPPO cho phần B.
