# Trọng số tốt nhất để đánh giá

Tất cả là TorchScript, nhận `(N,13,13,7)` và trả logits `(N,21)`. Chỉ dùng để đánh giá và chọn policy, không dùng để train hay khởi tạo.

| Thư mục | Model | Nguồn |
|---|---|---|
| `mappo_chinh_thuc/` | `hard.pt` = `mappo_hard.pt` (**đề cử phần B**), `easy.pt` = `mappo_easy.pt`. MAPPO train riêng Hard 35 + Easy 20 phút | Notebook nộp `A_policy_based`, Kaggle `bz-step5-mappo` |
| `vdn_chinh_thuc/` | `hard.pt` = `vdn_hard.pt`, `easy.pt` = `vdn_easy.pt`. VDN τ0,03 liên tục Easy 20 → Hard 30 phút | Notebook nộp `A_value_based`, Kaggle `bz-step5-vdn` |
| `mappo_rieng_cu/` | MAPPO train riêng Hard 35 phút, lần chạy trước | Nhánh `MAPPO`, `mappo/rieng/hard.pt` |
| `mappo_lien_tuc_1/` | MAPPO liên tục Easy 20 → Hard 30, lần 1 | Nhánh `MAPPO`, `mappo/lien_tuc_1/hard.pt` |
| `mappo_lien_tuc_2/` | MAPPO liên tục Easy 20 → Hard 30, lần 2 | Nhánh `MAPPO`, `mappo/lien_tuc_2/hard.pt` |
| `vdn_cu35/` | VDN Hard 35 phút từ đầu, cấu hình cũ (đứng đầu đấu vòng tròn VDN trên Hard) | Nhánh `VDN`, `vdn/giai_doan_4/hard_35p/vdn.pt` |
| `vdn_tau003_tb/` | VDN τ0,03 liên tục, bản trung bình trọng số (thắng bot Hard khoảng 88%) | Nhánh `VDN`, `vdn/giai_doan_3/tau003/hard_avg.pt` |

Base policy của môn học không có ở đây. Tải từ Kaggle (`kimanh2002/base-policy`) rồi truyền đường dẫn bằng `--base`.
