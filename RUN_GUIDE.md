# Quy trình chạy thực nghiệm tấn công DCT lên YOLO (ảnh sương mù)

Một quy trình cho **mọi máy thuê**: thuê máy → cài → đặt cấu hình → chạy → đẩy kết quả lên Drive → trả máy.
Làm lần lượt mục 1 → 10. Mỗi khối lệnh copy–paste nguyên khối vào terminal của máy thuê.

> Đã chạy thật trên Vast.ai (RTX A4000 16 GB, ổ 50 GB, template PyTorch). Cài đặt mất khoảng 20–30 phút.

---

## 0. Tổng quan thực nghiệm

**Cấu hình cố định, mọi máy GIỐNG HỆT, không được đổi:**

| Tham số | Giá trị |
|---|---|
| data | `data/tt100k_fog.yaml` (1048 ảnh sương mù TT100K) |
| img_size / num_images | 2048 / 500 |
| conf_thres / iou_thres | 0.001 / 0.65 |
| iter_atk | **1000** (code trên GitHub mặc định 2000, mục 6 tự sửa) |
| target_map_reduction | 1.0 |
| alpha (sz) | **0.005** cho mọi cặp |

**Khối lượng:** 4 mô hình × 3 dải × 7 giá trị ε = **84 cấu hình**.

| Mô hình (`MODEL`) | File weights | Thư mục trên Drive | GPU tối thiểu |
|---|---|---|---|
| `yolov8` | `weights/yolov8_best.pt` | `adv_yolov8_fog/` | 16 GB |
| `yolo26` | `weights/yolo26.pt` | `adv_yolo26_fog/` | **24 GB** (16 GB không đủ VRAM) |
| `yolov5` | `weights/yolov5_best.pt` | `adv_yolov5_fog/` | 16 GB |
| `yoloCCA` | `weights/yoloCCA.pt` | `adv_yoloCCA_fog/` | 16 GB |

- Dải (`FREQ`): `high`, `mid`, `low`.
- ε (`EPS`): `0.001`, `0.003`, `0.005`, `0.008`, `0.01`, `0.015`, `0.02`.

**Mỗi máy nhận 1 mô hình + 1 dải + một vài giá trị ε** và chỉ chạy đúng phần đó.
Trước khi thuê máy, ghi phân công vào bảng ở [Phụ lục A](#phụ-lục-a-bảng-phân-công) để không có 2 máy chạy trùng.
Muốn có ước tính thời gian thật trước khi chia việc thì đo thử các cặp nặng nhất ở [Phụ lục E](#phụ-lục-e-đo-thử-cặp-nặng-để-ước-tính).

---

## 1. Thuê máy (Vast.ai)

- **GPU:** mỗi máy chạy **1 worker**. VRAM tối thiểu cho 1 worker (preflight cộng thêm 25% dự phòng):

  | Mô hình | VRAM dùng thật | GPU tối thiểu |
  |---|---|---|
  | yoloCCA | 9.3 GB | 15–16 GB (12 GB thì sát giới hạn: phải dùng `--skip-preflight`, xem Phụ lục C) |
  | yolov5 / yolov8 | 10.4 / 10.9 GB | 15–16 GB |
  | yolo26 | 13.1 GB | **20–24 GB** |

  Thuê một loại máy cho cả 4 mô hình thì chọn **24 GB**, ví dụ RTX 4090. 24 GB vẫn chỉ đủ 1 worker, và chạy 2 worker
  trên 1 GPU cũng chỉ nhanh hơn khoảng 10–30%. Tesla T4 (15 GB) chậm hơn A4000 khoảng 2–2.5 lần, chỉ nên giao cấu hình nhẹ.
- **Ổ đĩa: 50 GB.** Môi trường và dữ liệu chiếm khoảng 12 GB. Mỗi cấu hình 500 ảnh tạo khoảng 2.2 GB kết quả, và khi đóng gói
  thì cần thêm 2.2 GB nữa.
- **Template:** PyTorch (có sẵn git, tmux, rclone).
- **Lưu ý:** `/workspace` trên máy Vast **không phải ổ lưu trữ bền**. Recycle hoặc Destroy là **mất hết**, nên phải đẩy kết quả lên Drive (mục 10)
  trước khi trả máy. Tài khoản Vast hết tiền thì máy tự tắt và lần chạy chết theo, nên hãy nạp dư.

---

## 2. Cài Claude Code (không bắt buộc)

```bash
curl -fsSL https://claude.ai/install.sh | bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc && source ~/.bashrc
claude    # lần đầu: chọn cách đăng nhập -> mở link trên trình duyệt -> dán mã vào terminal
```

Câu lệnh mẫu để giao việc cho Claude trên máy mới (sửa phần trong `< >`):

```text
Làm theo /workspace/adversarial-attack-yolov8/RUN_GUIDE.md (chưa có thì làm mục 3 để clone trước).
Máy này: MAY=<may5>, MODEL=<yolov5>, FREQ=<low>, EPS="<0.001 0.003>".
Không đổi tham số nào khác. Cho tôi xem kết quả mục 6 và mục 7 trước khi chạy thật (mục 8).
Email (notify.env) và rclone tôi tự cấu hình: KHÔNG tự chạy rclone config/authorize.
Không commit/push git.
```

---

## 3. Lấy code

Clone **đúng vào `/workspace/adversarial-attack-yolov8`**: danh sách ảnh dùng chung lưu đường dẫn tuyệt đối theo thư mục này.

```bash
cd /workspace
git clone -b feat/email-notify https://github.com/kiendt04/adversarial-attack-yolov8.git
cd /workspace/adversarial-attack-yolov8
git log --oneline -1
```

---

## 4. Cài môi trường, model và dữ liệu (1 lệnh)

```bash
cd /workspace/adversarial-attack-yolov8
SKIP_PREFLIGHT=1 DOWNLOAD_DATA=1 ORIG_LABELS_ONLY=1 bash setup_env.sh 2>&1 | tee logs_setup.txt
```

Lệnh này tự làm hết các việc sau:
- Tạo `.venv` riêng, cài torch đúng bản CUDA và các thư viện.
- Tải **cả 4 model** vào `weights/` và code yolov5/yolov7 vào `third_party/`.
- Tải ảnh sương mù cùng nhãn và ghép thành `data/fog/` + `data/tt100k_fog.yaml`.

Lệnh tải tạm file zip 15.7 GB rồi tự xoá, nên lúc cài cần khoảng 20 GB trống.

Kiểm tra (phải thấy 4 model load được, 1048 ảnh và 1048 nhãn):

```bash
source .venv/bin/activate
for w in weights/*.pt; do python model_loader.py $w 2>&1 | tail -1; done
ls data/fog/images | wc -l; ls data/fog/labels | wc -l
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## 5. Email báo trạng thái và Google Drive (rclone)

**Cách nhanh nhất là chép 2 file cấu hình từ một máy đã chạy**, vì cùng 1 tài khoản Gmail và Drive dùng chung được cho mọi máy:

| File | Trên máy cũ | Đặt vào máy mới |
|---|---|---|
| Email | `/workspace/adversarial-attack-yolov8/notify.env` | cùng đường dẫn, rồi `chmod 600` |
| rclone | `~/.config/rclone/rclone.conf` | cùng đường dẫn, rồi `chmod 600` |

Mở file trên máy cũ (`cat …`), copy nội dung, rồi trên máy mới chạy `nano <đường dẫn>`, dán vào và lưu. Hai file này chứa mật khẩu ứng dụng
và token Drive: **không dán vào chat, không commit lên git.**

### 5a. Tạo mới notify.env (chỉ khi chưa có ở máy nào)

```bash
cd /workspace/adversarial-attack-yolov8
cp notify.env.example notify.env && chmod 600 notify.env
nano notify.env      # điền Gmail + App password (https://myaccount.google.com/apppasswords) + NOTIFY_TO
source .venv/bin/activate && python notify_run.py --test     # phải nhận được email thử
```

Không muốn nhận email thì bỏ qua mục này và dùng lệnh chạy "không email" ở mục 8.

### 5b. Tạo mới rclone remote (chỉ khi chưa có rclone.conf ở máy nào)

Làm hết trong **1 terminal**, không cần cài rclone trên máy cá nhân, không cần mở cổng.
Cần OAuth Client ID và Secret của Google, loại *Desktop app*, có bật Google Drive API.

```bash
read -p "Client ID: " CID; read -p "Client Secret: " CS
pkill -f 'rclone authorize' 2>/dev/null; rm -f /tmp/rc_auth.log
(setsid rclone authorize "drive" "$CID" "$CS" > /tmp/rc_auth.log 2>&1 &); sleep 4
curl -s -o /dev/null -w '\nMỞ LINK NÀY TRÊN TRÌNH DUYỆT:\n%{redirect_url}\n\n' \
  "$(grep -o 'http://127.0.0.1:53682/auth?state=[^ ]*' /tmp/rc_auth.log | head -1)"
```

1. Mở link `https://accounts.google.com/...` vừa in ra, đăng nhập rồi bấm **Allow**. Nếu Google cảnh báo "chưa xác minh" thì chọn Advanced → Go to….
2. Trình duyệt chuyển sang trang lỗi "This site can't be reached". **Chuyện đó là bình thường.** Copy **toàn bộ địa chỉ** trên thanh URL.
3. Quay lại terminal và chạy (dán địa chỉ vào giữa 2 dấu nháy):

```bash
curl -s "DÁN_ĐỊA_CHỈ_VÀO_ĐÂY" ; sleep 2
TOKEN=$(sed -n '/--->/,/<---/p' /tmp/rc_auth.log | sed '1d;$d' | tr -d '\n')
rclone config create foggy4 drive client_id "$CID" client_secret "$CS" scope drive token "$TOKEN"
rclone lsd foggy4: | head        # phải thấy các thư mục adv_yolov8_fog, adv_yolo26_fog...
```

Nếu báo `address already in use` ở cổng 53682 thì chạy `pkill rclone` rồi làm lại từ đầu mục 5b.

---

## 6. Đặt cấu hình cho máy này

**Sửa 4 dòng đầu**, rồi chạy nguyên khối. Các giá trị được lưu vào `machine.env` để dùng lại ở các mục sau, kể cả khi mất kết nối.

```bash
cd /workspace/adversarial-attack-yolov8
cat > machine.env <<'EOF'
export MAY=may5                    # tên máy, KHÔNG trùng máy khác
export MODEL=yolov5                # yolov8 | yolo26 | yolov5 | yoloCCA
export FREQ=low                    # high | mid | low
export EPS="0.001 0.003"           # các ε máy này chạy (alpha luôn 0.005)
export REMOTE=foggy4               # tên rclone remote
EOF
cat >> machine.env <<'EOF'
case $MODEL in yolov8) W=yolov8_best.pt;; yolo26) W=yolo26.pt;; yolov5) W=yolov5_best.pt;; yoloCCA) W=yoloCCA.pt;; esac
export WEIGHTS=weights/$W STEM=${W%.pt}
export LIST=tt100k_fog_${STEM}_img2048_conf0.001_iou0.65_min0.0_n500.txt
EOF
source machine.env && source .venv/bin/activate
python - <<'EOF'
import os, re
p = 'auto_attack.py'; s = open(p, encoding='utf-8').read()
eps = [float(x) for x in os.environ['EPS'].split()]
s, a = re.subn(r"'attack_freq': '[a-z]+'", f"'attack_freq': '{os.environ['FREQ']}'", s, count=1)
s, b = re.subn(r"'iter_atk': \d+", "'iter_atk': 1000", s, count=1)
new = "PARAM_PAIRS = [  # (epsilon, alpha)\n" + "".join(f"    ({e:g}, 0.005),\n" for e in eps) + "]"
s, c = re.subn(r"PARAM_PAIRS = \[.*?\n\]", new, s, count=1, flags=re.S)
assert a == b == c == 1, (a, b, c)
open(p, 'w', encoding='utf-8').write(s)
EOF
python - <<'EOF'
import os
from auto_attack import BASE_CONFIG as b, PARAM_PAIRS as p
want = dict(data='data/tt100k_fog.yaml', img_size=2048, num_images=500, conf_thres=0.001, iou_thres=0.65,
            iter_atk=1000, attack_freq=os.environ['FREQ'], target_map_reduction=1.0)
bad = {k: b[k] for k, v in want.items() if b[k] != v}
print('MÁY', os.environ['MAY'], '| MODEL', os.environ['MODEL'], os.environ['WEIGHTS'])
print('BASE_CONFIG:', {k: b[k] for k in want})
print('PARAM_PAIRS:', len(p), p)
print('LỖI cấu hình:' if bad else 'OK: cấu hình đúng chuẩn', bad or '')
EOF
```

Phải thấy dòng `OK: cấu hình đúng chuẩn` và đúng các cặp ε của máy này.

---

## 7. Danh sách 500 ảnh (dùng chung giữa các máy)

Mỗi mô hình có **1 danh sách 500 ảnh riêng** (ảnh có mAP gốc > 0 với mô hình đó). Mọi máy chạy cùng mô hình phải dùng **chung**
danh sách đó thì kết quả mới gộp được. Danh sách được lưu ở Drive: `foggy4:adv_image_lists/`.

```bash
cd /workspace/adversarial-attack-yolov8 && source machine.env
mkdir -p data/filtered
rclone copy "$REMOTE:adv_image_lists/$LIST" data/filtered/ 2>/dev/null
if [ -f "data/filtered/$LIST" ]; then
  echo "Dùng danh sách có sẵn trên Drive"; wc -l < "data/filtered/$LIST"
  n=0; while read -r f; do [ -f "$f" ] || n=$((n+1)); done < "data/filtered/$LIST"; echo "thiếu ảnh: $n"
  md5sum "data/filtered/$LIST"
else
  echo "Drive chưa có danh sách cho $STEM -> lần chạy đầu (mục 8) sẽ tự lọc, sau đó làm bước 7b"
fi
```

Kết quả đúng: **500** dòng, **thiếu ảnh: 0**.
- md5 đã biết của `yolov8_best`: `dc759517dec6efaefd7c0658db282128`. Máy 1 và máy 2 tự lọc độc lập và đều ra đúng giá trị này.
- **Không tự chạy `filter_images.py`.** `auto_attack.py` chỉ tự lọc khi chưa có file.

**7b. Máy đầu tiên của một mô hình:** sau khi mục 8 in ra `Danh sách: data/filtered/...txt`, đẩy file danh sách lên Drive
để các máy sau dùng chung:

```bash
cd /workspace/adversarial-attack-yolov8 && source machine.env
rclone copy --ignore-existing "data/filtered/$LIST" "$REMOTE:adv_image_lists/"
rclone md5sum "$REMOTE:adv_image_lists/$LIST"; md5sum "data/filtered/$LIST"   # 2 md5 phải giống nhau
```

Nếu 2 md5 khác nhau, nghĩa là đã có máy khác đẩy danh sách lên trước: **dừng lần chạy**, lấy bản trên Drive về (đầu mục 7) rồi chạy lại.

---

## 8. Chạy thật

### 8a. Preflight (đo VRAM và tốc độ, khoảng 1 phút)

```bash
cd /workspace/adversarial-attack-yolov8 && source machine.env && source .venv/bin/activate
python preflight.py --weights $WEIGHTS --attack-freq $FREQ --workers 1 --num-configs $(wc -w <<< "$EPS") --iter-atk 1000
```

Phải thấy `PREFLIGHT ĐẠT`. Thời gian in ra là **thời gian tối đa**, vì ảnh đạt mục tiêu thì dừng sớm.

### 8b. Khởi động trong tmux

Máy Vast tự mở sẵn một session tmux (`ssh_tmux`), nên lần chạy được tạo **ở chế độ nền** (`-d`). Như vậy không bị lỗi tmux lồng nhau.

```bash
cd /workspace/adversarial-attack-yolov8 && source machine.env
echo "export LOG=logs/${MAY}_${MODEL}_${FREQ}_$(date +%Y%m%d_%H%M%S).log" >> machine.env && source machine.env && mkdir -p logs
# CÓ email (đã làm mục 5):
tmux new -d -s atk "cd $PWD && source .venv/bin/activate && python notify_run.py --name '$MODEL $FREQ ($MAY)' --stall-min 60 -- python auto_attack.py --models $WEIGHTS --workers 1 2>&1 | tee $LOG; exec bash"
# KHÔNG email: dùng dòng này thay cho dòng trên
# tmux new -d -s atk "cd $PWD && source .venv/bin/activate && python auto_attack.py --models $WEIGHTS --workers 1 2>&1 | tee $LOG; exec bash"
sleep 90; tr '\r' '\n' < $LOG | sed 's/\x1b\[[0-9;]*m//g' | grep -E '^>>|PREFLIGHT|ε=|Traceback' | tail -6
```

Kiểm tra sau khoảng 1–2 phút:
- Có dòng `>> Dùng lại danh sách ảnh đã lọc`. Nếu thấy `>> Lọc 500 ảnh` mà mục 7 đã có danh sách thì **dừng ngay**, vì nghĩa là mục 7 sai.
  Máy đầu tiên của một mô hình thì thấy dòng này là đúng; khi đó làm bước 7b.
- Có dòng `chạy N cấu hình x 500 ảnh`, với N là số ε của máy này.

Lưu thư mục kết quả vào `machine.env`:

```bash
cd /workspace/adversarial-attack-yolov8
echo "export RUN=$(ls -td experiments/*/ | head -1 | sed 's#/$##')" >> machine.env && source machine.env && echo $RUN
```

---

## 9. Theo dõi, chạy tiếp, dừng

**Xem tiến độ trên 1 dòng.** Không cần vào tmux; thoát bằng Ctrl+C, lần chạy vẫn tiếp tục:

```bash
cd /workspace/adversarial-attack-yolov8 && source machine.env
watch -n 10 "tr '\r' '\n' < $LOG | sed 's/\x1b\[[0-9;]*m//g' | grep 'ε=' | tail -1 | sed 's/|[^|]*|/|/'"
```

Các thao tác khác:

| Việc | Lệnh |
|---|---|
| Vào xem màn hình lần chạy | `tmux switch-client -t atk` (quay lại: `tmux switch-client -t ssh_tmux`). **Không bấm Ctrl+C trong `atk`** |
| Còn chạy không? | `ps aux \| grep '[t]est.py --weights'` |
| Bảng kết quả các cặp đã xong | `column -s, -t < $RUN/overall_summary.csv \| less -S` |

**Bị dừng giữa chừng** (máy tắt, lỗi): chạy lại **đúng FREQ cũ** với `--resume`. Cặp nào xong rồi sẽ được bỏ qua; cặp đang chạy dở
sẽ **chạy lại từ đầu**.

```bash
cd /workspace/adversarial-attack-yolov8 && source machine.env && grep -n "'attack_freq'" auto_attack.py   # phải đúng $FREQ
tmux kill-session -t atk 2>/dev/null
tmux new -d -s atk "cd $PWD && source .venv/bin/activate && python notify_run.py --name '$MODEL $FREQ ($MAY) resume' --stall-min 60 -- python auto_attack.py --models $WEIGHTS --workers 1 --resume $RUN --skip-preflight 2>&1 | tee -a $LOG; exec bash"
```

Khi resume phải có `--skip-preflight`. Nếu không, preflight tính dung lượng ổ đĩa cho cả các cặp đã xong, báo thiếu và bỏ qua lần chạy.

**Nhận thêm ε sau khi đã xong:** thêm ε vào `EPS` trong `machine.env`, chạy lại mục 6, rồi chạy lệnh resume ở trên. Lệnh sẽ chỉ chạy các ε mới.

**Tự dừng ngay sau khi 1 cặp xong** (khi các cặp còn lại đã chuyển cho máy khác). Đổi `STOP_EPS` thành ε cần chờ:

```bash
cd /workspace/adversarial-attack-yolov8 && source machine.env
STOP_EPS=0.001; EXP=$(python3 -c "print(f'eps_{$STOP_EPS}_alpha_0.005'.replace('.','_'))")
tmux new -d -s stopper "until python3 -c \"import csv,sys; sys.exit(0 if any(r['exp_name']=='$EXP' and r['status']=='done' for r in csv.DictReader(open('$RUN/overall_summary.csv'))) else 1)\" 2>/dev/null; do sleep 30; done; pkill -f auto_attack.py; pkill -f 'test.py --weights'; echo STOPPED; exec bash"
```

---

## 10. Đẩy kết quả lên Drive

Đẩy sau mỗi đợt xong (không cần chờ hết). Mỗi lần đẩy tạo **một thư mục mới riêng**, tên có ngày, máy, ε, sz, n và iter.
Mọi file bên trong đều có tiền tố `<model>_fog_<freq>_iter1000_<máy>`, nên không lẫn với các đợt thực nghiệm cũ hay máy khác.

```
adv_<model>_fog/freq_<freq>/<YYYYMMDD>_<máy>_e<ε>_sz0.005_n500_iter1000/
├── <TAG>_README.txt              cấu hình + md5 danh sách ảnh
├── <TAG>_overall_summary.csv     1 dòng / cặp
├── <TAG>_run_config.json
├── <TAG>_image_list.txt
└── eps<ε>_alpha0.005/
    ├── <TAG>_eps<ε>_alpha0.005_attack_summary.csv   kết quả từng ảnh
    ├── <TAG>_eps<ε>_alpha0.005_config_summary.csv
    ├── <TAG>_eps<ε>_alpha0.005_run.log
    └── <TAG>_eps<ε>_alpha0.005_adv_images_500png.zip
```
`TAG` = `<model>_fog_<freq>_iter1000_<máy>`, ví dụ `yolov5_fog_low_iter1000_may5`.

**Sửa `EXPORT_EPS`** thành các ε **đã xong** muốn đẩy lần này (ε chưa xong thì script báo lỗi và dừng), rồi chạy nguyên khối:

```bash
cd /workspace/adversarial-attack-yolov8 && source machine.env
EXPORT_EPS="0.001 0.003"
TAG=${MODEL}_fog_${FREQ}_iter1000_${MAY}
ENAME=$(python3 -c "import sys; e=sorted(map(float,sys.argv[1:])); print(f'e{e[0]:g}' if len(e)==1 else f'e{e[0]:g}-{e[-1]:g}')" $EXPORT_EPS)
DST="$REMOTE:adv_${MODEL}_fog/freq_${FREQ}/$(date +%Y%m%d)_${MAY}_${ENAME}_sz0.005_n500_iter1000"
OUT="export/$(basename "$DST")"; echo "Đích: $DST"
.venv/bin/python - "$RUN" "$TAG" "$OUT" $EXPORT_EPS <<'EOF'
import sys, shutil, zipfile, hashlib, json
from pathlib import Path
import pandas as pd
RUN, TAG, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
want = [float(x) for x in sys.argv[4:]]
cfg = json.loads((RUN / 'run_config.json').read_text())
model = Path(cfg['models'][0]).stem
d = pd.read_csv(RUN / 'overall_summary.csv').drop_duplicates(['model', 'exp_name'], keep='last')
d = d[(d.status == 'done') & (d.model == model) & d.epsilon.round(6).isin([round(e, 6) for e in want])]
missing = sorted(set(round(e, 6) for e in want) - set(d.epsilon.round(6)))
if missing:
    sys.exit(f'!! Các ε chưa xong / không có trong {RUN}: {missing}')
if OUT.exists():
    sys.exit(f'!! {OUT} đã tồn tại, xoá hoặc đổi tên trước')
OUT.mkdir(parents=True)
d.sort_values('epsilon').to_csv(OUT / f'{TAG}_overall_summary.csv', index=False)
shutil.copy(RUN / 'run_config.json', OUT / f'{TAG}_run_config.json')
lists = sorted(Path('data/filtered').glob(f'*_{model}_img*_n*.txt'))
md5 = ''
if lists:
    shutil.copy(lists[0], OUT / f'{TAG}_image_list.txt')
    md5 = hashlib.md5(lists[0].read_bytes()).hexdigest()
for _, r in d.iterrows():
    sub = f'eps{r.epsilon:g}_alpha{r.alpha:g}'; pre = f'{TAG}_{sub}'
    src = RUN / model / r.exp_name; dst = OUT / sub; dst.mkdir()
    shutil.copy(src / 'results/attack_summary.csv', dst / f'{pre}_attack_summary.csv')
    shutil.copy(src / 'results/config_summary.csv', dst / f'{pre}_config_summary.csv')
    shutil.copy(src / 'run.log', dst / f'{pre}_run.log')
    pngs = sorted((src / 'results').glob('*_adv_FINAL.png'))
    with zipfile.ZipFile(dst / f'{pre}_adv_images_{len(pngs)}png.zip', 'w', zipfile.ZIP_STORED) as z:
        for p in pngs:
            z.write(p, f'{pre}_adv_images/{p.name}')
    print(f'{sub}: {len(pngs)} ảnh, SR {r.success_rate}%, mAP giảm {r.avg_map_reduction:.2f}%')
b = cfg['base_config']
(OUT / f'{TAG}_README.txt').write_text(
    f"Tấn công DCT — model {cfg['models'][0]} — {TAG}\n"
    f"data {b['data']} | img_size {b['img_size']} | num_images {b['num_images']} | conf {b['conf_thres']} | "
    f"iou {b['iou_thres']} | iter_atk {b['iter_atk']} | attack_freq {b['attack_freq']} | "
    f"target_map_reduction {b['target_map_reduction']}\n"
    f"Các cặp (epsilon, alpha): {[(float(e), float(a)) for e, a in zip(d.epsilon, d.alpha)]}\n"
    f"Danh sách ảnh: {TAG}_image_list.txt (md5 {md5})\n"
    f"Thư mục gốc trên máy: {RUN.resolve()}\n")
print('Đã tạo', OUT)
EOF
if rclone lsf "$DST" >/dev/null 2>&1; then echo "!! $DST đã tồn tại trên Drive -> KHÔNG đẩy (đổi tên/hỏi lại)";
else rclone copy "$OUT" "$DST" --transfers 4 --drive-chunk-size 64M -P && rclone check "$OUT" "$DST"; fi
```

Đúng khi dòng cuối có `0 differences found` và `N matching files`. Sau khi kiểm tra khớp, có thể xoá bản đóng gói để giải phóng ổ đĩa:
`rm -rf "$OUT"`. Kết quả gốc vẫn còn trong `$RUN`.

---

## Trước khi trả máy (Destroy)

1. Mọi cặp của máy đều `done` (xem `$RUN/overall_summary.csv`).
2. Mọi cặp đã được đẩy lên Drive và `rclone check` báo `0 differences found`.
3. Đã cập nhật [Phụ lục A](#phụ-lục-a-bảng-phân-công).
4. Rồi mới Destroy trên trang Vast. Stop thì vẫn tính tiền ổ đĩa.

---

## Phụ lục A. Bảng phân công

Cập nhật khi giao việc. Mỗi ô ghi tên máy và trạng thái.

| Model / dải | 0.001 | 0.003 | 0.005 | 0.008 | 0.01 | 0.015 | 0.02 |
|---|---|---|---|---|---|---|---|
| yolov8 high | may1 (đang chạy) | may2 (đang chạy) | may2 ✓ Drive | may2 ✓ Drive | may2 ✓ Drive | may2 ✓ Drive | may2 ✓ Drive |
| yolov8 mid | | | | | | | |
| yolov8 low | | | | | | | |
| yolo26 high / mid / low | | | | | | | |
| yolov5 high / mid / low | | | | | | | |
| yoloCCA high / mid / low | | | | | | | |

## Phụ lục B. Ước tính thời gian (1 cấu hình = 500 ảnh, 1 worker, RTX A4000)

Đo thật với yolov8, dải high:

| ε | 0.001 | 0.003 | 0.005 | 0.008 | 0.01 | 0.015 | 0.02 |
|---|---|---|---|---|---|---|---|
| Giờ | ~42 | ~25 (ước) | 11.3 | 4.9 | 3.2 | 1.4 | 1.0 |
| Thành công | ~30% | | 79.8% | 93.0% | 96.6% | 99.6% | 100% |

- **Dải mid:** chậm hơn high khoảng 10%.
- **Dải low:** chậm hơn high khoảng 2–3 lần (tối đa khoảng 60 giờ/cấu hình).
- **Tốc độ theo mô hình** (giây/vòng): yoloCCA 0.37, yolov8 0.43, yolov5 0.56. Trần thời gian là 500 ảnh × 1000 vòng × giây/vòng.
- **GPU nhanh hơn** (ví dụ RTX 4090) thì thời gian giảm tương ứng.

**Gợi ý chia việc:** mỗi máy nhận 1–2 cấu hình nặng (ε nhỏ, dải low/mid) cộng thêm vài cấu hình nhẹ (ε lớn).

## Phụ lục C. Lỗi thường gặp

| Hiện tượng | Nguyên nhân / cách xử lý |
|---|---|
| `sessions should be nested with care` | Đang ở trong tmux `ssh_tmux` của Vast. Dùng `tmux switch-client -t atk` thay cho `tmux attach` |
| Màn hình `atk` rối, nhiều thanh tiến trình chồng nhau | Do khung terminal hẹp, không phải lỗi. Xem bằng lệnh `watch` ở mục 9 |
| `PREFLIGHT KHÔNG ĐẠT … Ổ đĩa` khi resume | Thêm `--skip-preflight` (mục 9) |
| `PREFLIGHT KHÔNG ĐẠT … Đủ VRAM?` với yolo26 | Cần GPU ≥ 24 GB |
| Log có `>> Lọc 500 ảnh` dù đã có danh sách | Sai tên/vị trí file ở mục 7. Dừng, kiểm tra `data/filtered/$LIST` |
| `bind: address already in use` (53682) khi cấu hình rclone | `pkill rclone` rồi làm lại 5b |
| `notify_run.py` thoát ngay với `Thiếu cấu hình` | Chưa có `notify.env`: làm mục 5, hoặc dùng lệnh "không email" ở 8b |
| `ModuleNotFoundError` (pandas…) | Quên `source .venv/bin/activate`. Env `/venv/main` của Vast không có thư viện của dự án |
| GPU 12 GB: preflight báo ✗ chỉ ở mục `Đủ VRAM?` | Nếu `VRAM đỉnh` < VRAM trống: chạy 8b với thêm `--skip-preflight`. Theo dõi khoảng 20 ảnh đầu, thấy `out of memory` thì chuyển sang máy ≥ 15 GB |

## Phụ lục D. Cột kết quả ↔ file Excel

| `overall_summary.csv` | Excel |
|---|---|
| `avg_iterations` | avg_iter |
| `avg_map_reduction` | mAP (%) |
| `avg_attack_time` | AVG Time(s) |
| `avg_ssim` | SSIM |
| `avg_lpips` | LPIP |
| `success_rate` | SR |

## Phụ lục E. Đo thử cặp nặng để ước tính

`bench_heavy.py` đo các cặp nặng nhất (mặc định ε = 0.001 và 0.003) cho từng mô hình × dải, trên **K ảnh rải đều**
trong danh sách 500 ảnh. Nó gọi `test.py` với **đúng tham số** như lần chạy thật, rồi suy ra số giờ cho 500 ảnh.
Đối chiếu với kết quả thật: dữ liệu yolov8 high ε=0.005 cho ước tính 11.6 giờ, chạy thật là 11.3 giờ.

Làm sau mục 4. Mục 5 là tuỳ chọn, chỉ cần nếu muốn đẩy danh sách ảnh lên Drive. **Không chạy cùng lúc với lần chạy thật** trên cùng GPU.

```bash
cd /workspace/adversarial-attack-yolov8 && source .venv/bin/activate
python bench_heavy.py --dry-run          # xem danh sách việc sẽ đo
tmux new -d -s bench "cd $PWD && source .venv/bin/activate && python bench_heavy.py --k 6 2>&1 | tee logs_bench.txt; exec bash"
```

- Mặc định đo 4 mô hình × 3 dải × 2 ε = 24 lần × 6 ảnh, theo thứ tự **low → mid → high**.
  Mỗi ảnh tối đa 1000 vòng, nên trên RTX 4090 toàn bộ mất khoảng **5–8 giờ**.
- Muốn nhanh hơn: `--k 4`, hoặc giới hạn `--models yolo26 yolov5`, `--freqs low`.
- yolo26 tự bị bỏ qua nếu GPU < 20 GB.
- Bị ngắt thì chạy lại đúng lệnh cũ: phần đã đo xong được bỏ qua.
- Chưa có danh sách 500 ảnh của một mô hình thì script **tự lọc giống hệt `auto_attack.py`**, mỗi mô hình mất khoảng 3 phút.
  Sau đó nên đẩy danh sách lên Drive cho các máy khác dùng chung (bước 7b, với `MODEL` tương ứng).

Xem bảng ước tính bất cứ lúc nào, kể cả khi đang đo:

```bash
python bench_heavy.py --report
```

Bảng có 2 cột chính:
- `est_hours_500`: số giờ ước tính cho 1 cấu hình 500 ảnh.
- `max_hours_500`: số giờ khi mọi ảnh chạy đủ 1000 vòng, tức trần.

Bảng cũng có `sec_per_iter`, dùng để quy đổi sang GPU khác. Kết quả lưu ở `bench/bench_results.csv`.
Thư mục `bench/` chỉ để ước tính, **không phải kết quả thực nghiệm**, nên không đẩy vào các thư mục `adv_*_fog/`.
