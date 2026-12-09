# Hướng dẫn chạy thực nghiệm YOLOv8 và YOLO26 trên ảnh sương mù

Hai model chạy trên **2 máy Linux có GPU riêng**, mỗi máy chạy 1 model:

| Máy | Model | File weights | Freq | Số cặp (e, sz) mỗi freq | Làm theo |
|---|---|---|---|---|---|
| Máy 1 | YOLOv8 | `weights/yolov8_best.pt` | `high`, `mid`, `low` | 19 | [Phần A](#phần-a-máy-1-yolov8) |
| Máy 2 | YOLO26 | `weights/yolo26.pt` | `high`, `mid`, `low` | 18 | [Phần B](#phần-b-máy-2-yolo26) |

- **e** = `epsilon`: mức nhiễu tối đa.
- **sz** = `step_size` (`alpha`): bước cập nhật mỗi vòng tấn công.
- **freq** = `attack_freq`: dải tần số DCT bị tấn công.

Các cặp tham số lấy theo file `attack_results(success_rate)_Final.xlsx` (sheet *Tổng hợp*).

Cách làm: trên **mỗi máy**, làm [Phần chung](#phần-chung-làm-trên-cả-2-máy) trước, sau đó làm phần của model chạy trên máy đó.

---

# Phần chung: làm trên cả 2 máy

## C1. Cài Claude Code (không bắt buộc)

```bash
curl -fsSL https://claude.ai/install.sh | bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc && source ~/.bashrc
claude --version
claude    # lần đầu: chọn cách đăng nhập -> mở link trên trình duyệt -> dán mã vào terminal -> /exit
```

## C2. Lấy code

```bash
sudo apt install -y tmux git
git clone -b feat/email-notify https://github.com/kiendt04/adversarial-attack-yolov8.git
cd adversarial-attack-yolov8
```

Nếu máy đã có repo gốc kèm sẵn dữ liệu thì không clone lại. Trong thư mục repo đó, chạy:

```bash
git remote add fork https://github.com/kiendt04/adversarial-attack-yolov8.git
git fetch fork && git checkout -b feat/email-notify fork/feat/email-notify
```

## C3. Cài môi trường, model và dữ liệu

```bash
bash setup_env.sh                                      # torch đúng bản CUDA + thư viện + tải model vào weights/
DOWNLOAD_DATA=1 ORIG_LABELS_ONLY=1 bash setup_env.sh   # ảnh sương mù + nhãn -> data/fog/ (cần ~20 GB trống)
source .venv/bin/activate
ls weights/ data/fog/      # phải thấy file weights của model máy này và images/ labels/
```

### C3b. Cài tối thiểu (khi mạng chậm, thay cho C3)

`setup_env.sh` tải **tất cả** model (YOLOv8, YOLO26, YOLOv5, YOLOv7 + code 2 repo) và **cả file zip dataset gốc
15.7 GB** chỉ để lấy nhãn. Mỗi máy chỉ chạy 1 model trên ảnh sương mù, nên chỉ cần:

| Thứ cần tải | Dung lượng |
|---|---|
| PyTorch + thư viện | ~3 GB |
| Weights của model máy này | vài chục MB |
| Nhãn gốc (chỉ thư mục `labels/` trong zip 15.7 GB) | **~17 MB** |
| Ảnh sương mù `output_fog_4.zip` | 2.4 GB |

Đoạn Python lấy nhãn bên dưới đọc mục lục của file zip trên Google Drive bằng HTTP Range, rồi chỉ tải phần chứa nhãn.

Đặt `W=yolov8_best.pt` (máy 1) hoặc `W=yolo26.pt` (máy 2), rồi chạy:

```bash
W=yolov8_best.pt
python3 -m venv .venv && source .venv/bin/activate
pip install "torch<2.10" torchvision --index-url https://download.pytorch.org/whl/cu128   # driver cũ hơn CUDA 12.8: cu126/cu124
pip install -r requirements.txt
python -c "import cv2" || { pip uninstall -y opencv-python; pip install opencv-python-headless; }
python -c "import lpips; lpips.LPIPS(net='alex', verbose=False)"

# Chỉ tải weights của model máy này
mkdir -p weights data
python - "$W" <<'EOF'
import sys, gdown
fs = gdown.download_folder("https://drive.google.com/drive/folders/1kx-Uk4pi5vJPJFssoh5nIDTigEoADlEe",
                           skip_download=True, quiet=True)
f = next(f for f in fs if f.path.endswith(sys.argv[1]))
gdown.download(id=f.id, output=f"weights/{sys.argv[1]}", quiet=False)
EOF
python model_loader.py weights/$W | tail -1

# Nhãn gốc: chỉ lấy datatt100k/labels/ (~17 MB) từ zip 15.7 GB (đọc zip qua HTTP Range, không tải cả file)
python - 1Fmbph1NbTFhbXw3D3wCsXagcW6kxAOpq datatt100k/labels/ data <<'EOF'
import sys, io, zipfile, urllib.request
ID, PREFIX, OUT = sys.argv[1:4]
URL = f"https://drive.usercontent.google.com/download?id={ID}&export=download&confirm=t"
BLOCK = 8 << 20

def fetch(a, b):
    for _ in range(5):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status == 206: return r.read()
        except Exception as e: print("retry:", e)
    sys.exit(f"Tải đoạn {a}-{b} lỗi")

class RangeFile(io.RawIOBase):
    def __init__(self):
        with urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": "bytes=0-0"}), timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])
        self.pos, self.cache = 0, {}
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = [off, self.pos + off, self.size + off][whence]; return self.pos
    def readinto(self, b):
        n = min(len(b), self.size - self.pos); done = 0
        while done < n:
            i, o = divmod(self.pos, BLOCK)
            if i not in self.cache:
                if len(self.cache) > 16: self.cache.pop(next(iter(self.cache)))
                self.cache[i] = fetch(i * BLOCK, min((i + 1) * BLOCK, self.size) - 1)
            c = self.cache[i][o:o + n - done]
            b[done:done + len(c)] = c; done += len(c); self.pos += len(c)
        return done

z = zipfile.ZipFile(io.BufferedReader(RangeFile(), 1 << 16))
names = [n for n in z.namelist() if n.startswith(PREFIX)]
for n in names: z.extract(n, OUT)
print(f"Đã giải nén {len(names)} file {PREFIX} -> {OUT}")
EOF

# Ảnh sương mù (2.4 GB); -C - cho phép tải tiếp nếu bị ngắt
curl -L -C - --retry 5 -o data/output_fog_4.zip \
  "https://drive.usercontent.google.com/download?id=1X5pdPAgznM4GvHiBDHtk-wAuz_RUY94t&export=download&confirm=t"
python -c "import zipfile; zipfile.ZipFile('data/output_fog_4.zip').extractall('data')" && rm data/output_fog_4.zip

# Ghép ảnh sương mù với nhãn -> data/fog + data/tt100k_fog.yaml
python prepare_fog.py --fog-dir data/output_fog_4 --labels-root data/datatt100k/labels \
    --out data/fog --yaml data/tt100k_fog.yaml --mode move && rmdir data/output_fog_4
ls data/fog/images | wc -l; ls data/fog/labels | wc -l
```

Cách này không tạo `data/tt100k.yaml` (ảnh gốc). Nếu cần chạy trên ảnh gốc thì dùng C3.

## C4. Cấu hình gửi email

`notify_run.py` gửi email khi một lần chạy xong, bị lỗi, bị kill, hoặc bị treo.
Tiêu đề email có tên máy, nên 2 máy dùng chung 1 địa chỉ email vẫn phân biệt được.

```bash
cp notify.env.example notify.env && chmod 600 notify.env
nano notify.env            # điền Gmail + App password (https://myaccount.google.com/apppasswords)
python notify_run.py --test
python notify_run.py -- python -c "import os,time; time.sleep(2); os.kill(os.getpid(), 9)"   # phải nhận email "BỊ KILL"
```

## C5. Mở tmux

Luôn chạy trong `tmux` để mất kết nối SSH không làm dừng chương trình:

```bash
tmux new -s atk            # thoát mà vẫn chạy: Ctrl+B rồi D  |  vào lại: tmux attach -t atk
source .venv/bin/activate
```

---

# Phần A: Máy 1, YOLOv8

**3 lần chạy** (`high` → `mid` → `low`), mỗi lần **19 cặp (e, sz)**.

## A1. Các cặp (e, sz) của YOLOv8

Cả 3 freq dùng cùng bộ 19 cặp này:

| # | e | sz | Nhóm |
|---|---|---|---|
| 1 | 0.02 | 0.005 | giữ sz = 0.005, tăng e |
| 2 | 0.04 | 0.005 | |
| 3 | 0.06 | 0.005 | |
| 4 | 0.08 | 0.005 | |
| 5 | 0.10 | 0.005 | |
| 6 | 0.12 | 0.005 | |
| 7 | 0.14 | 0.005 | |
| 8 | 0.16 | 0.005 | |
| 9 | 0.18 | 0.005 | |
| 10 | 0.20 | 0.005 | |
| 11 | 0.2 | 0.001 | giữ e = 0.2, đổi sz |
| 12 | 0.2 | 0.002 | |
| 13 | 0.2 | 0.01 | |
| 14 | 0.2 | 0.02 | |
| 15 | 0.2 | 0.04 | |
| 16 | 0.2 | 0.05 | |
| 17 | 0.2 | 0.1 | |
| 18 | 0.2 | 0.2 | |
| 19 | 2 | 1 | điểm cực đại |

## A2. Đặt 19 cặp vào `auto_attack.py` (làm 1 lần)

```bash
python - <<'EOF'
import re
p = 'auto_attack.py'; s = open(p, encoding='utf-8').read()
new = ("PARAM_PAIRS = [  # (epsilon, step_size) - YOLOv8: 19 cặp\n"
       + "".join(f"    ({e/100:g}, 0.005),\n" for e in range(2, 21, 2))
       + "".join(f"    (0.2, {a:g}),\n" for a in (0.001, 0.002, 0.01, 0.02, 0.04, 0.05, 0.1, 0.2))
       + "    (2, 1),\n]")
s, n = re.subn(r"PARAM_PAIRS = \[.*?\n\]", new, s, count=1, flags=re.S)
assert n == 1; open(p, 'w', encoding='utf-8').write(s); print(new)
EOF
```

Kết quả in ra phải có đúng 19 dòng, dòng cuối là `(2, 1),`.

## A3. Kiểm tra GPU và chạy thử

```bash
python preflight.py --weights weights/yolov8_best.pt --attack-freq high --workers 2 --num-configs 19
python notify_run.py --name "thu yolov8" -- python auto_attack.py --models weights/yolov8_best.pt --num-images 20
```

Preflight cho biết số worker tối đa không bị tràn VRAM và ước lượng thời gian. Lần chạy thử 20 ảnh cho biết
thời gian thật mỗi ảnh, từ đó ước lượng tổng thời gian khi chạy đủ số ảnh.

## A4. Chạy 3 freq

### Cách 1: chạy từng freq bằng tay

**Lần 1: freq `high`**
```bash
sed -i "s/'attack_freq': '[a-z]*'/'attack_freq': 'high'/" auto_attack.py
python notify_run.py --name "yolov8 high" --stall-min 60 -- \
    python auto_attack.py --models weights/yolov8_best.pt --workers 2
```

**Lần 2: freq `mid`** (sau khi nhận email lần 1 xong)
```bash
sed -i "s/'attack_freq': '[a-z]*'/'attack_freq': 'mid'/" auto_attack.py
python notify_run.py --name "yolov8 mid" --stall-min 60 -- \
    python auto_attack.py --models weights/yolov8_best.pt --workers 2
```

**Lần 3: freq `low`** (sau khi nhận email lần 2 xong)
```bash
sed -i "s/'attack_freq': '[a-z]*'/'attack_freq': 'low'/" auto_attack.py
python notify_run.py --name "yolov8 low" --stall-min 60 -- \
    python auto_attack.py --models weights/yolov8_best.pt --workers 2
```

### Cách 2: chạy tự động cả 3 freq bằng 1 lệnh

```bash
for FREQ in high mid low; do
  sed -i "s/'attack_freq': '[a-z]*'/'attack_freq': '$FREQ'/" auto_attack.py
  python notify_run.py --name "yolov8 $FREQ" --stall-min 60 -- \
      python auto_attack.py --models weights/yolov8_best.pt --workers 2
done
```

Một freq bị lỗi không làm dừng vòng lặp: vòng lặp chuyển sang freq tiếp theo, và lần lỗi có email riêng.

## A5. Khi một freq bị dừng giữa chừng

Đặt lại **đúng freq** của lần đó, rồi chạy với `--resume` (đường dẫn có trong email báo lỗi):

```bash
sed -i "s/'attack_freq': '[a-z]*'/'attack_freq': 'mid'/" auto_attack.py      # thay mid bằng freq của lần bị dừng
python notify_run.py --name "yolov8 mid (resume)" -- \
    python auto_attack.py --models weights/yolov8_best.pt --workers 2 --resume experiments/<thư_mục_trong_email>
```

---

# Phần B: Máy 2, YOLO26

**3 lần chạy** (`high` → `mid` → `low`), mỗi lần **18 cặp (e, sz)**. So với YOLOv8, YOLO26 **không có cặp `(2, 1)`**.

## B1. Các cặp (e, sz) của YOLO26

Cả 3 freq dùng cùng bộ 18 cặp này:

| # | e | sz | Nhóm |
|---|---|---|---|
| 1 | 0.02 | 0.005 | giữ sz = 0.005, tăng e |
| 2 | 0.04 | 0.005 | |
| 3 | 0.06 | 0.005 | |
| 4 | 0.08 | 0.005 | |
| 5 | 0.10 | 0.005 | |
| 6 | 0.12 | 0.005 | |
| 7 | 0.14 | 0.005 | |
| 8 | 0.16 | 0.005 | |
| 9 | 0.18 | 0.005 | |
| 10 | 0.20 | 0.005 | |
| 11 | 0.2 | 0.001 | giữ e = 0.2, đổi sz |
| 12 | 0.2 | 0.002 | |
| 13 | 0.2 | 0.01 | |
| 14 | 0.2 | 0.02 | |
| 15 | 0.2 | 0.04 | |
| 16 | 0.2 | 0.05 | |
| 17 | 0.2 | 0.1 | |
| 18 | 0.2 | 0.2 | |

## B2. Đặt 18 cặp vào `auto_attack.py` (làm 1 lần)

```bash
python - <<'EOF'
import re
p = 'auto_attack.py'; s = open(p, encoding='utf-8').read()
new = ("PARAM_PAIRS = [  # (epsilon, step_size) - YOLO26: 18 cặp\n"
       + "".join(f"    ({e/100:g}, 0.005),\n" for e in range(2, 21, 2))
       + "".join(f"    (0.2, {a:g}),\n" for a in (0.001, 0.002, 0.01, 0.02, 0.04, 0.05, 0.1, 0.2))
       + "]")
s, n = re.subn(r"PARAM_PAIRS = \[.*?\n\]", new, s, count=1, flags=re.S)
assert n == 1; open(p, 'w', encoding='utf-8').write(s); print(new)
EOF
```

Kết quả in ra phải có đúng 18 dòng, dòng cuối là `(0.2, 0.2),`.

## B3. Kiểm tra GPU và chạy thử

```bash
python preflight.py --weights weights/yolo26.pt --attack-freq high --workers 2 --num-configs 18
python notify_run.py --name "thu yolo26" -- python auto_attack.py --models weights/yolo26.pt --num-images 20
```

Preflight cho biết số worker tối đa không bị tràn VRAM và ước lượng thời gian. Lần chạy thử 20 ảnh cho biết
thời gian thật mỗi ảnh, từ đó ước lượng tổng thời gian khi chạy đủ số ảnh.

## B4. Chạy 3 freq

### Cách 1: chạy từng freq bằng tay

**Lần 1: freq `high`**
```bash
sed -i "s/'attack_freq': '[a-z]*'/'attack_freq': 'high'/" auto_attack.py
python notify_run.py --name "yolo26 high" --stall-min 60 -- \
    python auto_attack.py --models weights/yolo26.pt --workers 2
```

**Lần 2: freq `mid`** (sau khi nhận email lần 1 xong)
```bash
sed -i "s/'attack_freq': '[a-z]*'/'attack_freq': 'mid'/" auto_attack.py
python notify_run.py --name "yolo26 mid" --stall-min 60 -- \
    python auto_attack.py --models weights/yolo26.pt --workers 2
```

**Lần 3: freq `low`** (sau khi nhận email lần 2 xong)
```bash
sed -i "s/'attack_freq': '[a-z]*'/'attack_freq': 'low'/" auto_attack.py
python notify_run.py --name "yolo26 low" --stall-min 60 -- \
    python auto_attack.py --models weights/yolo26.pt --workers 2
```

### Cách 2: chạy tự động cả 3 freq bằng 1 lệnh

```bash
for FREQ in high mid low; do
  sed -i "s/'attack_freq': '[a-z]*'/'attack_freq': '$FREQ'/" auto_attack.py
  python notify_run.py --name "yolo26 $FREQ" --stall-min 60 -- \
      python auto_attack.py --models weights/yolo26.pt --workers 2
done
```

Một freq bị lỗi không làm dừng vòng lặp: vòng lặp chuyển sang freq tiếp theo, và lần lỗi có email riêng.

## B5. Khi một freq bị dừng giữa chừng

Đặt lại **đúng freq** của lần đó, rồi chạy với `--resume` (đường dẫn có trong email báo lỗi):

```bash
sed -i "s/'attack_freq': '[a-z]*'/'attack_freq': 'mid'/" auto_attack.py      # thay mid bằng freq của lần bị dừng
python notify_run.py --name "yolo26 mid (resume)" -- \
    python auto_attack.py --models weights/yolo26.pt --workers 2 --resume experiments/<thư_mục_trong_email>
```

---

# Phụ lục

## Kiểm tra cấu hình trước mỗi lần chạy

```bash
grep -n "'attack_freq': '" auto_attack.py                      # freq đang đặt
python -c "from auto_attack import PARAM_PAIRS as p; print(len(p), p)"   # 19 cặp (YOLOv8) hoặc 18 cặp (YOLO26)
```

## Vì sao `--resume` phải đặt lại đúng freq

`--resume` bỏ qua những cặp đã chạy xong, nhận biết theo tên thư mục `eps_..._alpha_...`. Tên này **không chứa freq**.
Nếu resume khi đang đặt sai freq, phần còn lại sẽ chạy với freq khác và kết quả bị trộn lẫn.
Nếu không nhớ lần bị dừng dùng freq nào, xem file `experiments/<run>/run_config.json`.

## Xem kết quả

```bash
ls experiments/                                        # mỗi lần chạy (mỗi freq) 1 thư mục, đặt tên theo thời gian
column -s, -t < experiments/<run>/overall_summary.csv | less -S
```

Mỗi dòng của `overall_summary.csv` là kết quả của 1 cặp (e, sz). Các cột tương ứng với cột trong file Excel:

| Cột trong `overall_summary.csv` | Cột trong Excel |
|---|---|
| `avg_iterations` | avg_iter |
| `avg_map_reduction` | mAP (%) |
| `avg_attack_time` | AVG Time(s) |
| `avg_ssim` | SSIM |
| `avg_lpips` | LPIP |
| `success_rate` | SR |

Log đầy đủ của mỗi lần chạy nằm trong `logs/` và được đính kèm trong email.

## Lưu ý

- **Thời gian chạy rất dài.** Theo file Excel, YOLOv8 mất khoảng 200–700 giây mỗi ảnh. Với 500 ảnh, một cặp (e, sz)
  có thể mất vài chục giờ. Thống nhất số ảnh (`--num-images`) trước khi chạy đủ 3 freq.
- Vì sao chạy lại YOLOv8 `low` và toàn bộ YOLO26: trong file Excel, YOLOv8 `low` không có sheet số liệu gốc
  (cột trong *Tổng hợp* trùng hệt cột YOLOv5), và YOLO26 không có sheet số liệu gốc nào.
- Muốn chạy ảnh gốc thay vì ảnh sương mù thì thêm `--data data/tt100k.yaml` vào lệnh `auto_attack.py`.
