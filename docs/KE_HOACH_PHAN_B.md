# Kế hoạch phần B: đấu với các baseline đã train kỹ

Lập ngày 6/12/2026, cập nhật 7/12 (mục 8: heuristic mạnh và giải đấu thay thế). Kết quả phần A: `KET_QUA_TONG_HOP.md`; bản nộp: `nop_bai/phan_A/`.

## 1. Luật phần B (theo `tai_lieu/description.pdf`, mục 5)

| Mục | Nội dung |
|---|---|
| Thời gian | 9/12 – 12/12/2026 (23:59 ICT). Baseline mới phát hành 9/12 |
| Đối thủ | Vài baseline "well-trained" cho chế độ Hard, dạng TorchScript, cùng giao diện (N,13,13,7) → logits (N,21) |
| Cách chấm | Policy đề cử của nhóm chơi **đỏ**, baseline chơi xanh, 50 trận mỗi baseline, Hard, seed chính thức |
| Được làm | Chỉ đổi đường dẫn file baseline và file policy trong ô cấu hình, rồi chạy đánh giá |
| Không được | Train thêm, tinh chỉnh, sửa code; dùng baseline mới để train. Notebook nộp ngày 8/12 bị khóa |
| Kiểm tra | Ban giảng dạy chạy lại để đối chiếu số |
| Nộp | Notebook đánh giá đã chạy, `results_B.json`, và toàn bộ code phân tích |
| Điểm | S_B = trung bình theo baseline của 0,8·(W + 0,5·D) + 0,2·(k − d + 100)/200 |
| Trọng số | 25% tổng điểm môn là 25·S_B |

**Hệ quả quan trọng:** trong phần B không được train gì nữa. Mọi việc train phục vụ phần B phải xong trong notebook phần A trước 23:59 thứ Ba 8/12. Kế hoạch dưới đây vì vậy chia hai nửa: chuẩn bị trước khi khóa code (6–8/12) và chạy đánh giá (9–12/12).

## 2. Đối thủ

### 2.1. Đối thủ thật (chưa biết trước)

Các baseline "well-trained" sẽ có từ 9/12. Dự đoán:
- Mạnh hơn base policy hiện tại rất nhiều. Base policy đánh thụ động và để trận kéo đến 500 bước; mọi mô hình của mình đều thắng nó 100%.
- Nhiều khả năng do ban giảng dạy train lâu hơn 60 phút, bằng MAPPO/IPPO/QMIX, và chơi chủ động.
- Mỗi baseline có thể có lối đánh khác nhau, nên cần policy không có điểm yếu rõ ràng hơn là policy khắc chế một kiểu.

Bất lợi cố định: mình luôn chơi **đỏ**, và đội đỏ được engine xử lý trước. Hai bot lao tới giống hệt nhau thì đội đỏ thua 30/30 trận. Policy đề cử phải chịu được việc này.

### 2.2. Bộ đối thủ thay thế để chọn policy (trước 9/12)

Vì không biết baseline thật, mình dựng một "giải đấu thay thế". Chỉ dùng để **đo và chọn**, không dùng để train:

| Nhóm | Đối thủ | Đại diện cho kiểu |
|---|---|---|
| A. Base policy | `base-policy` chính thức | Phòng thủ thụ động. Cho phép dùng để đánh giá |
| B. Bot viết tay | rush, hold3, retreat | Lao tới, giữ vị trí, rút lui dụ địch |
| C. Mô hình MAPPO khác của mình | Liên tục 1, liên tục 2 (cuối + TB), bản lưu phút 10/20/30 của bản riêng | Mô hình đã train, cùng thuật toán, lối đánh khác |
| D. Mô hình VDN của mình | Hard 35 phút, Easy τ0,03 chơi trên Hard, τ0,05 | Mô hình đã train, thuật toán khác |

Mỗi cặp đấu: Hard, policy đề cử chơi đỏ, 50 trận, tính S_B đúng công thức. Báo cáo:
- **S_B trung bình** của từng ứng viên trên cả bộ đối thủ.
- **S_B thấp nhất** (đối thủ khó nhất). Dùng để phá hòa, vì baseline thật chưa biết.

Nhóm C và D quan trọng nhất: chúng gần với baseline "well-trained" hơn là bot và base policy.

## 3. Policy đề cử

Ứng viên chính: **MAPPO `mappo_hard.pt`** xuất từ notebook `A_policy_based`, train riêng Hard 35 phút từ đầu.

Lý do (số trong `KET_QUA_TONG_HOP.md`):
- Thắng base 100% ở cả ba dòng chấm, điểm kiểu B khi gặp base 0,96–0,97.
- Bản riêng thắng cả 3 bot 100% ở cả hai phe trên Hard; VDN chỉ thắng rush 10%.

Ứng viên dự phòng: VDN `vdn_hard.pt`. Chỉ đổi nếu giải đấu thay thế ở mục 2.2 cho VDN S_B cao hơn rõ rệt.

## 4. Chuẩn bị trước khi khóa code (6–8/12)

Đây là phần "training cho phần B". Base policy và baseline mới không bao giờ được dùng để train.

### 4.1. Training (trong notebook `A_policy_based`)

| Việc | Cách làm | Điều kiện giữ lại |
|---|---|---|
| Cấu hình chính | Train riêng: Hard 35 phút từ đầu → `mappo_hard.pt`, Easy 20 phút từ đầu → `mappo_easy.pt`, seed 1. Self-play 75% với chính nó, 25% với phiên bản cũ | Mặc định (bản riêng thắng các bản liên tục khi đấu trực tiếp và thắng cả 3 bot 100%) |
| Thử: tăng tỉ lệ đấu phiên bản cũ lên 40–50% | Giảm việc "đi vòng" (bản mới thắng bản cũ này nhưng thua bản cũ khác), gần với kiểu league | Thắng bản cấu hình chính ≥ 55% khi đấu trực tiếp, và không tụt khi gặp bot |
| Thử: learner chơi đỏ nhiều hơn khi đấu bản cũ (75% đỏ) | Vì khi chấm luôn chơi đỏ, chịu bất lợi đi trước | Như trên, đo riêng phe đỏ |
| Thử: nhân logits khi xuất (×1,5) | Đã giúp VDN; MAPPO cần đo lại. Lấy mẫu "cứng" hơn thì ít hành động ngẫu nhiên hơn khi gặp đối thủ mạnh | S_B thay thế tăng, đo 50 trận trở lên |

Chỉ chấp nhận thay đổi nào thắng cấu hình chính. Mỗi thay đổi chạy ít nhất 2 seed vì các lần chạy chênh nhau rất nhiều. Với giới hạn 2 phiên GPU Kaggle cùng lúc, chỉ thử được khoảng 2 thay đổi trước 8/12; ưu tiên tỉ lệ đấu bản cũ và hệ số logits.

### 4.2. Chọn checkpoint trong notebook

**Trạng thái 6/12: đã làm** bằng `src/select_ckpt.py`: với mỗi chế độ, bản cuối và bản trung bình gặp rush, hold3, retreat (20 trận mỗi phe), giữ bản thắng nhiều hơn. Bản lưu phút 20 chưa được đưa vào.

- Notebook giữ 3 ứng viên: bản cuối, bản trung bình trọng số, bản lưu phút 20 của Hard.
- Cuối notebook chạy một giải đấu nhỏ với seed cố định giữa 3 bản này và bộ bot. Bản có S_B trung bình cao nhất được xuất thành `mappo_hard.pt`.
- Không dùng base policy trong bước chọn.
- Giải đấu chạy trong notebook nên khi chạy lại sẽ cho cùng kết quả (cố định seed, ghi log).

### 4.3. Ô cấu hình cho phần B (bắt buộc làm trước 8/12)

**Trạng thái 6/12: đã làm.** `tools/build_official.py` sinh `notebooks/A_policy_based.ipynb` và `notebooks/A_value_based.ipynb`; đánh giá nằm trong `src/subtask_a.py` và `src/subtask_b.py`. Đã thử ở máy: chế độ chỉ-đánh-giá bỏ qua train và ghi `results_B.json` đúng định dạng; bảng phần A ghi `results_A_<algo>.json`. Chưa chạy trên Kaggle.

Trong phần B chỉ được đổi đường dẫn, nên notebook nộp ngày 8/12 phải chạy được đánh giá **mà không train lại**, chỉ nhờ đổi đường dẫn:

```python
# ===== Cấu hình (phần B chỉ đổi các đường dẫn này) =====
POLICY_PATHS = {"easy": None, "hard": None}  # None: train từ đầu; đường dẫn .pt: bỏ qua train, chỉ đánh giá
BASELINE_PATHS = ["/kaggle/input/bz-base-policy/base.pt"]  # phần B: danh sách baseline mới
N_EPISODES_B = 50     # mỗi baseline, Hard, seed chính thức, policy chơi đỏ
```

Việc cần làm:
1. Thêm ô cấu hình này vào cả `A_policy_based` và `A_value_based`.
2. Nếu `POLICY_PATH` có giá trị: tải policy, bỏ qua train, chạy đánh giá với từng baseline trong `BASELINE_PATHS`, ghi `results_B.json`.
3. Ghi `results_B.json` gồm: với từng baseline W, D, L, kill %, death %, K/D, S_B của baseline đó; S_B trung bình; tên policy; seed; ngày chạy.
4. Dùng đúng hàm `evaluate` và seed của starter kit, không sửa.
5. Thử trước: đặt `POLICY_PATH` = file MAPPO hiện có, `BASELINE_PATHS` = [base policy, một mô hình VDN đóng vai baseline]. Kiểm tra notebook chạy đủ mà không train, `results_B.json` đúng định dạng.
6. Nộp kèm một notebook đánh giá riêng `B_evaluation.ipynb` (cùng ô cấu hình), để có sẵn nếu ban giảng dạy muốn tách riêng phần đánh giá.

### 4.4. Mốc thời gian

| Ngày | Việc |
|---|---|
| CN 6/12 | Viết ô cấu hình và chế độ chỉ-đánh-giá; dựng giải đấu thay thế (mục 2.2); chạy giải đấu trên các mô hình hiện có |
| T2 7/12 | Chạy chính thức `A_policy_based` và `A_value_based` trên GPU (mỗi notebook ≤ 60 phút train); song song thử 1–2 thay đổi ở mục 4.1 nếu còn GPU |
| T3 8/12 | Chạy giải đấu thay thế trên policy chính thức; chốt policy đề cử; gộp `results_A.json`; nộp trước 23:59. Để dư thời gian cho 1 lần chạy lại |

## 5. Chạy đánh giá (9–12/12)

1. **9/12:** tải các baseline mới, đưa lên Kaggle dạng dataset riêng (không chia sẻ công khai).
2. Chạy kiểm tra nhanh cục bộ, 5 trận mỗi baseline: kiểm tra định dạng file, giao diện, không lỗi.
3. Đổi `POLICY_PATH` và `BASELINE_PATHS` trong ô cấu hình, chạy toàn bộ notebook trên Kaggle: 50 trận mỗi baseline, Hard, seed chính thức.
4. Chạy lại lần 2 để chắc số khớp, vì ban giảng dạy sẽ chạy lại. Nếu lệch, ghi lại nguyên nhân (ví dụ GPU không tất định) trong báo cáo.
5. Lưu `results_B.json` và notebook đã chạy; nộp trước 23:59 thứ Bảy 12/12, mục tiêu nộp trong ngày 10/12 để dư 2 ngày.
6. **Phân tích cho báo cáo** (làm ngoài notebook, không đổi policy):
   - Xem replay các trận thua: thua vì bị dồn, vì đứng trên ô đỏ, hay vì bị đánh tập trung.
   - Cho cả MAPPO và VDN đấu với baseline mới, để so sánh hai họ thuật toán (chỉ để phân tích; điểm phần B chỉ tính policy đề cử).
   - So sánh xếp hạng của giải đấu thay thế với kết quả thật: bộ đối thủ thay thế có dự đoán đúng không.

## 6. Rủi ro

| Rủi ro | Cách xử lý |
|---|---|
| Notebook không chạy được đánh giá mà không train lại | Làm và thử chế độ chỉ-đánh-giá (mục 4.3) trước 8/12. Đây là việc ưu tiên số một |
| Baseline thật mạnh hơn hẳn, thua gần hết | S_B vẫn được 0,2·(k − d + 100)/200: cố giết nhiều và mất ít. Hòa được nửa điểm. Báo cáo phân tích nguyên nhân |
| Bất lợi phe đỏ | Thử cho learner chơi đỏ nhiều hơn (mục 4.1); đo riêng thắng ở phe đỏ trong giải đấu thay thế |
| Policy đề cử khắc chế một kiểu nhưng thua kiểu khác | Chọn bằng cả S_B trung bình và S_B thấp nhất trên bộ đối thủ đa dạng |
| Kết quả không khớp khi ban giảng dạy chạy lại | Dùng seed chính thức, chạy 2 lần, ghi phiên bản thư viện |
| Hàng đợi GPU Kaggle dài (đã gặp 2+ tiếng) | Đẩy notebook lên sớm; đánh giá phần B có thể chạy CPU nếu cần |
| Công thức S_B có thể được cập nhật ("maybe updated later") | Kiểm tra lại đề ngày 9/12 trước khi tính |

## 7. Câu hỏi nên hỏi ban giảng dạy

1. Notebook đánh giá phần B là chính notebook phần A (chế độ chỉ-đánh-giá) hay được nộp một notebook đánh giá riêng?
2. Định dạng `results_B.json` có mẫu bắt buộc không?
3. Policy đề cử phải là `<algo>_hard.pt` hay được chọn `<algo>_easy.pt`?

## 8. Cập nhật 7/12: heuristic mạnh và giải đấu thay thế

Phần A đã chốt (xem `nop_bai/phan_A/`). Từ 9/12 không được đổi model, nên mọi việc dưới đây chỉ để **đo và chọn**, không train.

### 8.1. Vì sao cần heuristic mạnh hơn
`mappo_hard.pt` thắng rush, hold3, retreat 100% ở cả hai phe, nên 3 bot cũ không còn phân biệt được model tốt và rất tốt. Baseline ngày 9/12 nhiều khả năng đánh có phối hợp, nên cần thêm đối thủ viết tay có chiến thuật.

### 8.2. Các heuristic (`src/heuristics.py`)
Một lớp `Tactic` có tham số, chỉ dùng quan sát 13×13×7 của từng agent:

| Tên | Cách đánh |
|---|---|
| `focus` | Đánh địch kề bên máu thấp nhất, ưu tiên địch đã bị nhiều quân mình vây; đi về phía địch yếu nhất trong nhóm gần |
| `phalanx` | Như `focus`, kéo về trọng tâm đồng đội, chờ đủ 3 đồng đội quanh mình mới vào giao tranh |
| `kite` | Như `focus`, máu dưới 30% thì lùi về phía đồng đội; máu rất thấp mà bị 2 địch kề thì bỏ chạy |
| `ambush` | Đội hình chặt, đứng yên chờ địch vào trong 4 ô rồi dồn hỏa lực |
| `flank` | Quân ở rìa đội vòng ra ngoài và lên trước, quân giữa giữ mặt trận |

Đo thử ngày 7/12 (10 trận, seed riêng):
- Trong engine này, đội xanh có lợi thế lớn khi hai bên đánh giống nhau (rush đấu rush: xanh thắng 100%). Nên heuristic được đo đúng như phần B: model của mình chơi đỏ, heuristic chơi xanh.
- Tránh ô đỏ và né chỗ đông địch làm chậm nhịp và làm heuristic yếu đi (rush chơi xanh thắng 100%, thêm tránh ô đỏ còn 60%). Hai tùy chọn này (`red_avoid`, `crowd`) để tắt mặc định.
- `mappo_hard.pt` (đỏ) thắng 100% cả 5 heuristic và rush, nhưng mất 65–84% quân, S khoảng 0,91–0,93.
- `vdn_hard.pt` (đỏ) thua một phần: `flank` chỉ thắng 50% (hòa 20%, S 0,58), `kite` 80%, `focus` 80%, rush 80%.
- Vậy các heuristic này phân biệt được MAPPO và VDN, điều 3 bot cũ không làm được (chơi xanh thì cả hai đều thắng).

### 8.3. Giải đấu thay thế (`src/tournament.py`)
- Ứng viên: các file `trong_so/*/hard.pt` (7 model Hard tốt nhất của mình, xem `trong_so/README.md`).
- Đối thủ: 3 bot cũ, 5 heuristic, các ứng viên còn lại, và base policy nếu có đường dẫn `--base`.
- Ứng viên chơi đỏ, Hard, 50 trận mỗi cặp, seed riêng 74_000_000 (không phải seed chấm chính thức).
- Mỗi cặp tính điểm theo công thức S_B. Mỗi ứng viên có S trung bình, S trung bình riêng với heuristic, và S thấp nhất (đối thủ khó nhất).
- In bảng xếp hạng và lưu `giai_dau.json`.

Cách chạy (máy có `magent2==0.3.4` và `battle_zones`, ví dụ Kaggle hoặc Linux; xem README):
```bash
python src/tournament.py --quick                                     # 6 trận mỗi cặp, kiểm tra nhanh
python src/tournament.py --n 50 --base /duong/dan/base_policy_hard.pt
python src/tournament.py trong_so/mappo_chinh_thuc/hard.pt --no-cross  # một model, chỉ gặp bot và heuristic
```

**Chạy nhanh ngày 7/12** (`--quick`, 6 trận mỗi cặp, CPU, nên số còn nhiễu; cần chạy lại 50 trận):

| Ứng viên (chơi đỏ) | S trung bình | S với 5 heuristic | S thấp nhất | Đối thủ khó nhất |
|---|---|---|---|---|
| `mappo_chinh_thuc` (**đề cử**) | **0,799** | **0,917** | 0,210 | `mappo_rieng_cu` |
| `mappo_rieng_cu` | 0,799 | 0,895 | 0,087 | `vdn_chinh_thuc` |
| `mappo_lien_tuc_2` | 0,746 | 0,893 | 0,082 | `mappo_rieng_cu` |
| `vdn_chinh_thuc` | 0,707 | 0,853 | 0,068 | `mappo_lien_tuc_2` |
| `vdn_tau003_tb` | 0,607 | 0,848 | 0,071 | `mappo_lien_tuc_1` |
| `mappo_lien_tuc_1` | 0,517 | 0,615 | 0,093 | `retreat` |
| `vdn_cu35` | 0,451 | 0,504 | 0,065 | `mappo_lien_tuc_2` |

Nhận xét:
- `mappo_hard.pt` đứng đầu và là model duy nhất có S ≥ 0,91 với **mọi** bot và heuristic. Giữ đề cử.
- Heuristic phân biệt được model: `flank` và `focus` hạ `vdn_cu35` xuống 0,09; `rush` hạ `vdn_chinh_thuc` xuống 0,50; `retreat` hạ `mappo_lien_tuc_1` xuống 0,09.
- Điểm yếu của `mappo_hard.pt` nằm ở các model đã train khác: chơi đỏ gặp `mappo_rieng_cu` chỉ được 0,21, gặp `vdn_tau003_tb` 0,36. Baseline "well-trained" ngày 9/12 gần với loại đối thủ này hơn là heuristic, nên cần ghi nhận rủi ro này trong báo cáo.
- Lợi thế phe xanh rất lớn: nhiều cặp model thắng nhau khi chơi xanh và thua khi chơi đỏ.

**Chạy đầy đủ ngày 7/12 trên Kaggle GPU** (`bz-step6-giai-dau`, `--heuristics-only`, 50 trận mỗi cặp, model chơi đỏ, seed 74_000_000; kết quả `ket_qua/bz-step6-giai-dau/heuristic_50.json`):

| Heuristic (xanh) | `mappo_hard.pt`: thắng / hòa / thua | mất quân | S | `vdn_hard.pt`: thắng / hòa / thua | mất quân | S |
|---|---|---|---|---|---|---|
| `focus` | 100 / 0 / 0 | 82,4% | 0,913 | 86 / 4 / 10 | 83,7% | 0,816 |
| `phalanx` | 98 / 2 / 0 | 81,0% | 0,907 | 100 / 0 / 0 | 74,4% | 0,925 |
| `kite` | 100 / 0 / 0 | 81,4% | 0,913 | 92 / 2 / 6 | 80,3% | 0,860 |
| `ambush` | 100 / 0 / 0 | 65,1% | 0,929 | 100 / 0 / 0 | 69,7% | 0,926 |
| `flank` | 98 / 0 / 2 | 81,1% | 0,899 | 64 / 2 / 34 | 85,4% | 0,624 |
| **Trung bình** | | | **0,912** | | | 0,830 |

Kết luận: `mappo_hard.pt` ổn định trước mọi heuristic (S 0,90–0,93), giữ đề cử. `vdn_hard.pt` yếu rõ trước `flank` (thua 34%) và `focus`. Điểm chung của cả hai: thắng nhưng mất 65–85% quân, nên phần điểm kill − death của S_B thấp; đây là chỗ mất điểm chính nếu baseline mạnh.

### 8.4. Cách dùng kết quả
- `mappo_hard.pt` vẫn đứng đầu (S trung bình và S thấp nhất): giữ đề cử.
- Một heuristic thắng được `mappo_hard.pt`: ghi lại để phân tích trong báo cáo (điểm yếu cụ thể). Không đổi được model sau 8/12.
- Model khác vượt rõ `mappo_hard.pt` trên toàn bộ đối thủ: chỉ đổi được nếu là model của notebook nộp (`vdn_hard.pt`) và phải đổi tên đề cử **trước 23:59 8/12**. Các model cũ trong `trong_so/` không do notebook nộp tạo ra nên không thể đề cử.

## 9. Hướng cải thiện sau giải đấu heuristic (7/12, chưa làm)

Vấn đề phát hiện ở mục 8:
1. Cả hai model thắng nhưng mất 65–85% quân, nên phần 0,2·(k − d + 100)/200 của S_B thấp.
2. `vdn_hard.pt` yếu trước `flank` (thua 34%) và `focus` (thua 10%).

Mọi thay đổi phải xong trước **23:59 thứ Ba 8/12** (sau đó notebook bị khóa). Mỗi lần chạy lại notebook mất khoảng 1,5 giờ GPU, chưa tính thời gian chờ máy. Bản đã chốt ở `nop_bai/phan_A/` luôn là phương án dự phòng.

### 9.1. Các ý tưởng, xếp từ rẻ đến đắt

| # | Ý tưởng | Cần train lại? | Đánh vào vấn đề | Cách làm |
|---|---|---|---|---|
| 1 | Logits sắc hơn khi xuất (×1,5 hoặc ×2) | Không (thử trên model có sẵn) | 1 | Hàm chấm lấy mẫu từ logits nên đôi khi chọn bừa và chết oan. Nhân logits giảm chọn bừa. Đã giúp VDN ở giai đoạn 4. Nếu tốt: thêm bước chọn hệ số bằng bot vào cuối notebook rồi chạy lại notebook |
| 2 | Thưởng giữ quân | Có | 1 | Tăng phạt khi chết, hoặc thêm thưởng cuối trận theo số quân còn sống so với địch |
| 3 | Thêm heuristic vào nhóm đối thủ khi train | Có | 2 | Ví dụ 60% tự đấu, 20% bản cũ, 20% heuristic (`flank`, `focus`, `kite`) và bot cũ. Đề cho phép đổi đối thủ khi train; chỉ cấm base policy và baseline mới |
| 4 | Cho learner chơi đỏ nhiều hơn khi train | Có | 1, 2 | Phần B luôn chơi đỏ, phe đỏ bất lợi rõ |

Lưu ý với ý 3: khi đã train với heuristic thì heuristic không còn là bài kiểm tra khách quan. Giữ riêng các đối thủ **không dùng khi train** để chọn model: `ambush`, `phalanx`, các model trong `trong_so/`, và base policy (chỉ để đánh giá).

### 9.2. Lịch

| Thời điểm | Việc |
|---|---|
| 7/12 | Thử ý 1 ở máy trên `mappo_hard.pt` (5 heuristic, đo tỉ lệ mất quân và S). Song song chạy 2 bản MAPPO trên Kaggle (2 phiên cùng lúc): bản A = ý 2 + 3, bản B = ý 2 + 3 + 4. Cùng cấu trúc train riêng Hard 35 + Easy 20 |
| Sáng 8/12 | So 2 bản mới với `mappo_hard.pt` hiện tại: đấu trực tiếp (chơi đỏ và xanh), gặp `ambush`/`phalanx`/model cũ, xem trước S_B với base |
| Chiều 8/12 | Chỉ đổi nếu bản mới thắng rõ (đấu trực tiếp ≥ 55% và S với đối thủ giữ riêng không giảm). Nếu đổi: cập nhật `tools/build_official.py`, chạy lại notebook chính thức, gộp lại `results_A.json`, nộp trước 23:59. Nếu không: giữ bản đã chốt |

### 9.3. Rủi ro
- Train lại có thể ra model kém hơn vì các seed chênh nhau nhiều. Chỉ đổi khi thắng rõ.
- Hàng đợi GPU Kaggle có lúc hơn 1 giờ. Nếu đến 18:00 ngày 8/12 chưa có bản mới thắng rõ thì giữ bản đã chốt.
- Đổi bản nộp thì phải chạy lại cả notebook (không ghép file từ lần chạy khác), để nhóm môn học chạy lại vẫn ra cùng kết quả.

### 9.1 Kết quả Phase 2 (7/12, Kaggle GPU, 50 trận/cặp, mô hình mới cầm đỏ)

Cấu hình chung: `mappo.py hard 35`, `bot_fraction=0.2 end_bonus=2`, `dead_penalty=-2.5 attack_penalty=-0.02`. B2 thêm `red_fraction=0.9`.

| Bản | S TB 5 heuristic | vs base | Đối đầu với bản đã chốt |
|---|---|---|---|
| Bản đã chốt `mappo_chinh_thuc/hard` | 0.911 | 0.974 (chết 24.5%) | — |
| B2 `hard` (đỏ 90%) | **0.927** (chết 47–80%) | **0.987** (chết 13.4%) | đỏ thắng 0%, xanh thua 100% |
| A2 `hard` | 0.506 (thua phalanx/rush) | 0.943 | đỏ thắng 0% |
| A2 `hard_avg` | 0.685 | 0.950 | đỏ thắng 0% |

Kết luận: B2 giảm tử vong trước heuristic/base nhưng thua toàn bộ trước bản đã chốt, nên bị quá chuyên biệt cho đối thủ kịch bản. A2 (đỏ chỉ ~1/3 số trận) còn tệ hơn khi cầm đỏ. Cả hai không đạt tiêu chí ≥55% đối đầu, nên **giữ nguyên bản đã chốt** (`mappo_hard.pt`) cho Subtask B, không chạy lại notebook chính thức.

### 9.2 League và quần thể (8/12)

| Thử nghiệm | Train Hard | Hợp lệ (≤60 phút)? | Kết quả chính (cầm đỏ) |
|---|---|---|---|
| league-b: từ bản đã nộp + 35 phút league (7 mô hình cũ, bot 10%, end_bonus 1, dead -1.5) | ~70 phút | Không | thắng bản đã nộp 84%; heuristic 0.918 |
| league2-c: từ league-b + 35 phút league 9 thành viên, PFSP | ~105 phút | Không | thắng league-b 94%, bản đã nộp 90–94%; base S 0.924 (mất 76% quân) |
| league2-d: như c, cầm đỏ 80% | ~105 phút | Không | thua c (c thắng 67.5%, d thắng 27.5%) |
| l60-a: 30 phút từ đầu + 15 phút league (snapshot của chính nó) | 45 phút | Có | s1 (30 phút) thắng bản đã nộp 72%; league fine-tune gần như không thêm gì |
| l60-b: 25 + 20 phút | 45 phút | Có | league fine-tune làm yếu đi (s1 thắng nó 84%) |
| pop2: 2 lần train song song × 40 phút | 40 phút | Có | mỗi bản chỉ ~1.9M bước; ngang bản đã nộp |
| pop3: 3 lần train song song × 40 phút | 40 phút | Có | mỗi bản ~1.3M bước, yếu hẳn; một bản sụp đổ |

Kết luận:
1. League với nhiều mô hình đa dạng là cải tiến thật, nhưng chỉ khi được thêm thời gian train vượt 60 phút.
2. Trong 60 phút, các lần train từ đầu mạnh ngang nhau, quan hệ thắng thua vòng tròn; chênh lệch giữa các lần chạy (GPU không tất định) lớn hơn chênh lệch giữa các công thức.
3. Chạy song song trên máy Kaggle 4 CPU làm mỗi lần train chậm gần một nửa, nên không có lợi.
4. Base policy yếu hơn nhiều so với các mô hình học được (cả bản sụp đổ p3 vẫn thắng base 100%), nên chỉ đánh giá với base không đủ để phân biệt các ứng viên.

## 10. CHỐT PHƯƠNG PHÁP (8/12)

Giữ nguyên hai phương pháp đã nộp ở Subtask A; không train lại (hết quota GPU tuần, và các hướng mạnh hơn đều vượt 60 phút hoặc dùng mô hình train ở notebook khác).

**MAPPO (policy-based) — `notebooks/A_policy_based.ipynb`, policy đề cử cho Subtask B: `mappo_hard.pt`**
- Actor CNN dùng chung cho mọi agent (quan sát 13x13x7 → 21 logits) + critic tập trung thấy toàn bản đồ (chỉ khi train).
- Self-play: 75% trận tự đấu, 25% với bản cũ của chính nó; không dùng base policy.
- Thưởng: thưởng gốc + shaping tiến lại gần địch (approach 0.3), dead_penalty -1, attack_penalty -0.02.
- PPO: 64 môi trường song song, rollout 32, gamma 0.985, GAE 0.95, lr 5e-4, entropy 0.01→0.002.
- Train riêng: Hard 35 phút từ đầu, Easy 20 phút từ đầu (tổng 55.3 phút).
- Chọn checkpoint bằng bot kịch bản (rush/hold3/retreat): Hard = bản cuối, Easy = trung bình trọng số.
- Kết quả với base: E→E thắng 100%, H→H thắng 100% (mất 25.6% quân), E→H 98%; preview S_B 0.974.

**VDN (value-based) — `notebooks/A_value_based.ipynb`**
- Q = V(quan sát, toàn bản đồ) + advantage; soft-Q (temperature 0.03), Munchausen 0.9, V tập trung.
- Self-play giống MAPPO; không dùng base policy.
- Train nối tiếp: Easy 20 phút → cùng trọng số tiếp Hard 30 phút (tổng 50.2 phút).
- Chọn checkpoint bằng bot kịch bản: cả Easy và Hard = trung bình trọng số.
- Kết quả với base: E→E 95%, H→H 100% (mất 39.8% quân), E→H 88%; preview S_B 0.957.

**Đưa vào báo cáo (phần phân tích / hướng phát triển)**: league với nhiều mô hình đa dạng (league-b, league2-c, lg3), độ dao động giữa các lần chạy GPU, giới hạn chạy song song, base policy yếu so với mô hình học được (mục 9.1–9.2).
Các tuỳ chọn mới trong `src/` (bot_fraction, end_bonus, red_fraction, league, init, league_pfsp, --vs, --kernel) đều mặc định tắt, không đổi hành vi của notebook đã nộp.
