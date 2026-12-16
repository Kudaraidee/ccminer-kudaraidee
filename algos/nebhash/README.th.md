# Nebhash (NEB, `neb-pool/1`) — `-a nebhash` / `-a neb` (ภาษาไทย)

[English version](README.md)

เป็น proof of work แบบใช้จำนวนเต็มล้วนที่ NEB ใช้ ทุกครั้งที่ลองขุดจะสร้าง
ChaCha8 key จาก header ขนาด 80 ไบต์ด้วย BLAKE3, สุ่มตัวอย่าง 16 ตัวจากชุดข้อมูล
ที่ตรึงไว้, คำนวณ training gradient ของโมเดล convolutional บนตัวอย่างเหล่านั้น,
ตัดค่า (clip) และรวมผลเป็น ticket ขนาด 256 บิตแบบ little-endian แล้วเปรียบเทียบ
กับ share target ของ pool ไม่มี floating point ไม่มี DAG และไม่ต้องสร้าง epoch ใหม่

`-a neb` เป็น alias ของ `-a nebhash` รองรับทั้ง `stratum+tcp://` แบบข้อความ
ธรรมดาและ TLS แบบ `stratum+ssl://` / `stratum+tcps://`

## NEB 1.1.0

ตั้งแต่บล็อก **30420** บน mainnet พูลส่ง Kepler และ TESS ใน `slots` และ
`weights_hashes` โดยใช้ไฟล์ dataset เดิม miner ใช้ ChaCha8 คนละบล็อกสำหรับ
แต่ละโมเดล แล้ว hash digest ตามลำดับร่วมกับ key เป็น combined ticket
ผลที่ GPU พบจะถูกตรวจซ้ำบน CPU ก่อนส่งแชร์ โหมดนี้ใช้ table scan ทั้งสองโมเดล
และรายงานจำนวน attempt ที่คำนวณครบทั้งคู่ ส่วน job ก่อนอัปเกรดยังใช้การสแกนแบบโมเดลเดียว

## ชุดข้อมูล (Dataset)

ชุดข้อมูลถูกล็อกด้วย consensus ให้ดาวน์โหลด `neb-datasets.bin` จากหน้า release
ของ NEB แล้วระบุด้วย `--neb-dataset=PATH` (ค่าเริ่มต้นคือ `neb-datasets.bin` ใน
working directory) ไฟล์ทางการมีขนาด 16,087,037 ไบต์:

```text
SHA256  57e22a4b8aacecb2ebae62f76307ddccb04198ed5c4ba15c1dee90ca7a7c2174
BLAKE3  790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72
```

ตอนเริ่มต้น miner จะคำนวณ BLAKE3 ของไฟล์ทั้งไฟล์แล้วเทียบกับ `dataset_hash` ที่
ส่งมาใน `mining.subscribe` หากไม่ตรงจะหยุดการขุดด้วยข้อความ
`Nebhash: pool dataset hash does not match the local file` ไฟล์นี้เป็นทรัพยากร
ของผู้ใช้จึงไม่ได้รวมอยู่ใน repository ภายในไฟล์มีสอง slot โดย slot 0 คือ
architecture 1 (KEP1, 784 inputs, 26,000 weights)

## โครงสร้างไฟล์

| ไฟล์ | บทบาท |
| :-- | :-- |
| `nebhash.cpp` / `nebhash.h` | สะพานเชื่อม ccminer: โหลดชุดข้อมูล, สร้าง header, เลือกวิธีสแกน, self-test, ตรวจซ้ำบน host และส่งงาน |
| `nebhash2.c` / `nebhash2.h` | C reference ที่เป็นแหล่งความจริงสำหรับ nebhash v2 (KEP1/RET2): ตั้งค่าโมเดล, gradient ของตัวอย่าง, ประเมิน share, ticket, model step และ state hash |
| `nebhash2_table_cuda.cu` / `.h` | CUDA scan ที่ miner ใช้จริง: table scan (one block ต่อ nonce) และ sparse scan สำหรับ attempt ที่มีตัวอย่าง active ไม่เกินหนึ่งตัว |
| `shares.c` / `shares.h` | reference แบบพกพาของ PoW training-share รุ่นเดิม (v1) และค่าคงที่ร่วม (`NEB_NB=16`, `NEB_CLIP=256`, ...) |
| `cuda/blake3_device.cuh` | BLAKE3 กลางสำหรับ CUDA scan และ C reference ฝั่ง host ใช้ chunk tree เต็มรูปแบบสำหรับ hash ชุดข้อมูลและโมเดล |
| `chacha8.c` | ChaCha8 แบบพกพาที่ C reference ใช้ |
| `LICENSE.NEB` | ใบอนุญาต Apache-2.0 สำหรับโค้ด reference ที่นำมารวมไว้ |

หน้าต่างการสแกนคือ `targetdiff / 8` nonce ต่อ `scan_run` โดยจำกัดไว้ที่
8192..65536 (`NEB_SCAN_MIN` / `NEB_SCAN_CAP`) ช่วยให้หน้าต่างอยู่ภายในอายุของงาน
ขณะเดียวกันก็ลดความถี่ในการซิงก์ระหว่าง host กับ device รายการ hit มีขนาด
`MAX_NONCES + 1` รายการ

สำหรับ linear layer kernel จะจัดเก็บเฉพาะ error words `4 × cout` ไว้ใน shared
memory และอ่าน input factor จากแถวที่เลือกในตารางโดยตรง ดัชนีแถวทั้ง 16 ตัวถูกแปลงเป็น row offset แบบ 32 บิตเพียงครั้งเดียวต่อ
block (ตัว build จะปฏิเสธตารางที่ใหญ่เกิน 4 GiB) จึงตัดการคูณ 64 บิตออกจากทุก
การโหลดไบต์ของแถว ข้อมูลในแถวทั้ง linear factor และ convolution weight อ่านผ่าน
read-only cache ด้วย `__ldg` ตัว accumulator ของ lane ทั้งแปดถูกรวมต่อ
warp แล้ว thread 0 รวมอีกครั้ง แทนการใช้ shared-memory atomic 256 ครั้งต่อ lane
ผลบวกทั้งหมดเป็น modulo `2^32` ดังนั้นการเปลี่ยนลำดับการบวกไม่ทำให้ ticket เปลี่ยน

บน Pascal (`sm_6x`) miner จะจับเวลา launch shape แบบ 128 threads และแบบหนึ่ง
warp (32 threads) ต่อโมเดลแล้วเลือกแบบที่เร็วกว่า ส่วนสถาปัตยกรรมอื่นใช้ 128
threads แถว convolution มีคำ activity ของ channel จึงข้าม channel ที่ gradient
เป็นศูนย์ทุกตัวอย่าง และ linear layer ข้าม output ที่ error factor เป็นศูนย์ครบ
16 ตัวอย่างที่เลือก โดยเริ่มจากผลรวมใน digest ของ gradient ที่เป็นศูนย์ทุกค่า
แล้วบวกส่วนต่างเฉพาะส่วนที่ยังต้องคำนวณ การบวกแบบ modulo `2^32` ทำให้ได้ ticket
เดิม

**Sparse scan.** ตัวอย่างที่ gradient ทั้งหมดเป็นศูนย์จะบวกเฉพาะค่าคงที่เข้า digest
และโมเดลที่ผ่านการเทรนแล้วตัวอย่างส่วนใหญ่เป็นแบบนั้น attempt ที่ไม่มีตัวอย่าง active
เลยจะมี digest คงที่ และ attempt ที่มีตัวอย่าง active หนึ่งตัวจะมี digest ของตัวอย่างนั้น
เพียงตัวเดียว โดยค่าทั้งสองคำนวณล่วงหน้าจากตาราง sparse scan สร้าง key และการสุ่ม
16 ตัวของทุก nonce แล้วประเมินเฉพาะ attempt ที่มี active ไม่เกินหนึ่งตัว ทุก attempt
มีโอกาสเป็น share เท่ากัน ดังนั้นอัตราที่รายงานนับเฉพาะ attempt ที่ประเมินจริง
ตามที่ pool เห็น หลังเปลี่ยนโมเดล miner จะจับเวลาทั้งสองวิธีในช่วงแรกแล้วเลือกวิธีที่
เร็วกว่า และจะใช้ sparse scan ก็ต่อเมื่อผ่าน self-test โมเดลที่ยังไม่ได้เทรน
(รวมถึง `--benchmark`) จะอยู่กับ table scan

**Combined direct scan** สำหรับงานที่เปลี่ยน extranonce2 ได้ miner จะทดสอบ
CUDA kernel ที่ไม่ต้องสร้างคิว โดยคำนวณ ticket เฉพาะเมื่อ **ทั้งสองโมเดล**
มีตัวอย่างที่ให้ gradient ไม่เป็นศูนย์ไม่เกินโมเดลละหนึ่งครั้ง นอกนั้นจะข้าม nonce
หลังตรวจผลกับ CPU แล้ว miner จะเทียบค่ามัธยฐานของจำนวน ticket ที่ประเมินจริง
ต่อวินาทีกับ full และ sparse หากข้ามมากเกินไป direct อาจช้ากว่า ดูโหมดที่เลือก
ได้จากข้อความ `using ... scan`

เมื่อขุดกับ pool แต่ละ GPU จะแสดงจำนวน ticket ที่ประเมินจริงหารด้วยเวลาสแกน
ในช่วงประมาณหนึ่งวินาที โดยไม่นับ nonce ที่ข้ามไป ส่วนบรรทัด `accepted`
แสดงผลรวมค่าเฉลี่ยเคลื่อนที่ของทุก GPU จึงอาจตามหลังช่วงเปลี่ยนโมเดล

GPU เก็บ header และ target ไว้ใช้ซ้ำและอัปเดตแยกกัน จึงรับค่า difficulty ใหม่ได้
แม้ header ยังเหมือนเดิม ตัวสแกนเก็บค่า BLAKE3 chaining value ของ header 64 ไบต์แรกไว้ใช้ซ้ำ
และคำนวณใหม่เมื่อข้อมูลส่วนนี้เปลี่ยน แต่ละ nonce ใช้ 16 ไบต์ท้ายของ header
เพื่อคำนวณ key ให้เสร็จ

ความกว้างอินพุตของแต่ละ linear layer ใน KEP1 และ RET2 หารแปดลงตัว
ดังนั้นสำหรับดัชนี `f = o * cin + q` ช่อง digest `f & 7` จึงขึ้นอยู่กับ
`q & 7` แต่ละ thread สะสมผลแยกตามกลุ่มที่มีหนึ่ง สอง หรือสี่ช่อง
แล้วรวมเข้าช่อง digest เดิมตอน warp reduction หลักเดียวกันใช้กับการรวม
gradient ของ convolution ที่โหลดเป็นกลุ่ม

## ที่มาของโค้ด (Provenance)

`nebhash2.{c,h}`, `shares.{c,h}`, `chacha8.{c,h}` และ table
kernel ที่พัฒนาจาก reference ถูกนำมารวมไว้จากการใช้งานของ NEB ภายใต้
Apache-2.0 (`LICENSE.NEB`) ส่วนสะพาน ccminer และ stratum ใช้ GPLv2 ของโปรเจกต์

## Stratum (`neb-pool/1`)

| ข้อความ | รูปแบบ |
| :-- | :-- |
| `mining.subscribe` | `["<user agent>", "neb-pool/1"]` → object ที่มี `session`, `extranonce1`, `extranonce2_size`, `chain_id`, `dataset_hash` |
| `mining.set_target` | `["<32-byte LE hex>"]` — ขีดจำกัดของ share |
| `mining.set_model` | `[slot, "<weights_hash hex>", "<packed weights hex>"]` |
| `mining.notify` | job object เดียว: `job_id`, `version`, `parent`, `time_start`, `bits`, `target`, `share_target`, `coinbase_prefix/suffix`, `branch`, `tx_count`, `shares_root`, `height`, `expiry` และคู่ `slot` / `weights_hash` หรือ `slots` / `weights_hashes` สำหรับ combined job |
| `mining.submit` | `[login, job_id, extranonce2_hex, ntime(number), nonce(number)]` |
| `mining.block` | ส่วนเสริมจาก pool ไม่บังคับ ส่งเฉพาะหลัง node ยอมรับ candidate โดย params จะเป็น `["<job_id>", "<nonce>"]` หรือ object ที่มี `job_id`, `extranonce2`, `ntime`, `nonce`, `blockhash`, `height` จากนั้น ccminer จะ log `yay!!! ... solved: N` |

ฟิลด์ target ใน notify อธิบายสถานะของ chain/block ส่วนค่าที่ตัดสินว่าเป็น share
คือ `mining.set_target` ส่วน difficulty ใน log และ API ใช้ตาม yiimp คือ
`2^256 / (target + 1)` การตรวจแชร์ยังใช้ target 256 บิตที่ได้รับจาก pool ตัวเลือก
`sd=` ในรหัสผ่านถูกตีความโดย pool (yiimp ใช้ scale `sd * 1e10`) miner ไม่ได้ parse
ค่านี้เลย

## ความถูกต้อง

- การสแกนบน GPU ถูกตรวจเทียบกับ C reference ด้วยชุดทดสอบ differential
  แบบเทียบ ticket ทุกตัวบน `sm_61`: 384 nonces, ห้าขอบเขต rank และ ticket ที่
  ตรงเป๊ะแปดตัวต่อกรณี สำหรับโมเดลทั้งสอง architecture และน้ำหนักแบบ
  initial / trained / all-7 / all-(-8) / alternating ทุกกรณีผ่าน
- ทุกครั้งที่ GPU พบ hit จะถูกคำนวณซ้ำบน host ด้วย `neb2_share_eval()` ก่อน
  `mining.submit` ดังนั้นข้อผิดพลาดของ kernel อาจทำให้พลาด share ในเครื่อง
  แต่ไม่มีทางส่ง share ผิดไปยัง pool
- ทุกโมเดลที่ thread ของ miner อัปโหลดจะถูก self-test ก่อนใช้งาน table scan
  ตรวจ hit ที่ rank 2 และ 2−1 เทียบกับ ticket จาก C reference ของ 32 nonce คงที่
  ทุก launch shape ส่วน sparse scan ตรวจ ticket ที่ dump และ hit set เดียวกัน
  ถ้าไม่ตรง miner จะหยุดทันที ความล้มเหลวด้านทรัพยากร CUDA จะเตือนอย่างเดียว
  `NEBHASH_SELFTEST_FAULT=1`..`5` จำลองความผิดพลาดเพื่อทดสอบ
- `NEB_NEGATIVE_CONTROL_TABLE_CLIP` ตั้งค่า clip ให้ต่ำกว่า `NEB_CLIP` หนึ่ง
  เพื่อแสดงให้เห็นว่าการทดสอบ differential ตรวจพบ gradient ที่ผิด

miner ส่ง `max_nonce` เป็นปลายช่วงแบบไม่รวมค่านั้น แต่ละ batch ของ CUDA ใช้
หน้าต่างที่ปรับตามด้านบน (หรือหน้าต่าง sparse เมื่อเลือกวิธีนั้น) และลดขนาด batch
สุดท้ายตามจำนวน nonce ที่เหลือ ถ้าช่วงว่างจะข้ามการเรียก CUDA เมื่อสแกนสำเร็จ
cursor จะเก็บ nonce สุดท้ายที่สแกนเพื่อให้ miner เริ่ม batch ถัดไปจาก nonce ต่อมา
เมื่อยังเป็น job เดิม

## การใช้งาน

```bash
ccminer -a nebhash \
  -o stratum+ssl://pool.example.org:3645 \
  -u <neb-address>.<worker> -p c=NEB \
  --neb-dataset=/path/to/neb-datasets.bin
```

`stratum+tcps://` ใช้เป็น alias ของ `stratum+ssl://` ได้ การตรวจสอบใบรับรอง
TLS ยังเปิดอยู่เสมอ ใช้ `--cert` เฉพาะเพื่อระบุ CA bundle ที่กำหนดเอง

สำหรับอัตราทดสอบที่ไม่พึ่ง pool ใช้
`ccminer -a nebhash --benchmark --neb-dataset=PATH` โดยจะขุดโมเดล slot 0
แบบสุ่มที่ยังไม่ได้เทรน มี share หนึ่งต่อ `2^22` attempt และตรวจทุก hit บน CPU
จึงควรเทียบอัตรา benchmark กับ benchmark ด้วยกันเท่านั้น ไม่ใช่อัตราการขุดจริง

## บันทึกความเร็ว

| GPU | Arch | อัตรา | หมายเหตุ |
| :-- | :-- | :-- | :-- |
| GTX 1050 Ti | sm_61 | เฉลี่ย ~0.43 MH/s (~0.25–0.55) | 2026-11-26, ขุดกับ pool จริง, ใช้ชุดข้อมูลทางการ, kernel `sm_61` รัน 5 นาทีได้ 432.33 kH/s, share 1/1 ถูกยอมรับ, ไม่มี reject รัน A/B 150 วิได้เฉลี่ย 493.47 kH/s รันก่อนหน้ายอมรับทุก share ทั้งที่มีและไม่มี `sd=` |
| GTX 1050 Ti | sm_61 | เฉลี่ย ~0.50–0.53 MH/s | 2026-11-26, เก็บ convolution factor เป็น int8 พร้อม fallback กลับไป int16 อัตโนมัติ รัน 170 วิสองรอบกับ pool ท้องถิ่น `neb-pool/1` และชุดข้อมูลทางการได้เฉลี่ย 529.02 และ 506.61 kH/s ขณะที่รอบ baseline int16 ที่อยู่ข้างกันได้ 517.30 และ 486.20 kH/s share ทุกตัวถูกยอมรับ ไม่มี reject |

การลด shared memory ของ linear layer จาก `4 × (cout + cin)` เป็น `4 × cout`
words ทำให้ ticket เหมือนเดิมทุกตัวในการทดสอบ differential แต่ความเร็วไม่
เปลี่ยนมากนัก การเปรียบเทียบ A/B ระหว่าง warp reduction กับ shared-atomic
แบบเดิมพบว่าเร็วขึ้นราว 3% การ precompute row offset แบบ 32 บิต, การใช้
`__ldg` กับแถวของตาราง และการลด `THREADS` จาก 256 เป็น 128 ทำให้เฉลี่ย 5 นาที
เพิ่มจาก ~0.34 เป็น ~0.41–0.43 MH/s ตอนนี้เก็บ convolution factor เป็น int8
เมื่อ gradient ทุกตัวของทุกแถวใส่ได้ หาก layer ใดมีค่าเกินช่วง ตัวสร้างตาราง
จะเลือก int16 หรือ int32 ตามค่าที่พบ ทำให้ ticket คงเดิม การ transpose สี่แถวเป็นคำเดียวแล้วรวมด้วย
`__dp4a` ช่วยเพิ่มอีกประมาณ 2–4% บน GTX 1050 Ti ตัวแปรที่ผ่าน differential แต่ถูก
ทิ้งเพราะช้าหรือเสถียรน้อยกว่าได้แก่ staging แบบ transposed 32 บิต, การโหลด
convolution weight สองตัวต่อครั้ง, `dp4a` แบบไม่มี branch, row offset ที่ precompute
ใน shared memory, 512 threads และ 64 threads ส่วนตัวแปร `__dp2a` สำหรับ int16
ถูกทิ้งทันทีเพราะ differential ไม่ผ่าน

### ผลทดสอบ kernel รุ่นรวมบน Yiimp จริง

ทดสอบแต่ละรุ่นบน GTX 1050 Ti (`sm_61`) รอบละ 90 วินาที ใช้ชุดข้อมูลทางการ
target ของแชร์ตรงกันทั้ง 32 ไบต์ (`d=0.0002`) และ batch ละ 8,192 nonce
อัตราสแกนคิดจากเวลาที่ใช้ใน CUDA scan call ส่วนเวลามัธยฐานต่อ batch
วัดจากตอนเรียกจนได้ผลกลับมา

| วิธี | อัตราขณะสแกน | เวลามัธยฐานต่อ batch | แชร์ที่พูลรับ |
| :-- | --: | --: | --: |
| BLAKE3 cache อย่างเดียว | 577.97 kH/s | 14.32 ms | 8/8 |
| ข้าม gradient ศูนย์ใน linear layer อย่างเดียว | 647.91 kH/s | 12.42 ms | 22/22 |
| รวมทั้งสองวิธี | 651.25 kH/s | 12.16 ms | 7/8 |

รุ่นรวมสแกนจริง 18.5 วินาที ส่วนรุ่นข้าม gradient ศูนย์อย่างเดียวสแกนจริง
57.4 วินาที Yiimp ปฏิเสธหนึ่งแชร์ของรุ่นรวมด้วยรหัส 21
(`Job not found or past its expiry`) ระหว่างเปลี่ยนงาน ความเร็วที่เพิ่มขึ้น
ส่วนใหญ่มาจากการข้าม gradient ศูนย์ ส่วนต่าง 0.5% ระหว่างรุ่นรวมกับรุ่นข้าม
gradient ศูนย์อย่างเดียวยังต้องทดสอบซ้ำเพื่อยืนยันผล

### ผลสะสม linear ต่อ thread บน Yiimp จริง

รุ่นใหม่สแกนได้ 741.42 kH/s บน GTX 1050 Ti (`sm_61`) เพิ่มขึ้น 17.6%
จาก `15294b5` ทั้งสองรุ่นใช้ชุดข้อมูลทางการ batch ละ 8,192 nonce และ
target ของแชร์ตรงกันครบ 32 ไบต์ (`d=0.0002`) ทดสอบตามลำดับรุ่นอ้างอิง
รุ่นใหม่ รุ่นใหม่ และรุ่นอ้างอิง แต่ละรอบจบเมื่อ Yiimp ประกาศความสูงที่ต่างกัน
ครบสามค่า โดยนับการแจ้งงานซ้ำที่ความสูงเดิมเพียงครั้งเดียว

| Kernel | อัตราขณะสแกน | เวลามัธยฐานต่อ batch | ส่ง | พูลรับ | ไม่มีคำตอบ |
| :-- | --: | --: | --: | --: | --: |
| รุ่นอ้างอิง `15294b5` | 630.68 kH/s | 12.78 ms | 59 | 31 | 28 |
| สะสมผล linear ต่อ thread | 741.42 kH/s | 10.68 ms | 33 | 33 | 0 |

รุ่นใหม่สแกนได้ 737.67 และ 743.24 kH/s ในสองรอบ การเชื่อมต่อถูกรีเซ็ตใน
รอบของรุ่นอ้างอิง และมี 28 รายการที่ไม่มีคำตอบใน log จึงมีข้อมูลการตอบรับ
แชร์ครอบคลุมต่างกันระหว่างสองรุ่น รุ่นใหม่ผ่านการเทียบกับ C reference ด้วย
384 nonce สำหรับทั้ง KEP1 และ RET2 ครบห้ารูปแบบน้ำหนักต่อสถาปัตยกรรม
ห้าขอบเขต rank และแปด ticket แบบตรงค่าต่อกรณี

### ขยายชนิดข้อมูล convolution พร้อมกัน

`e918186` เก็บข้อมูลทุก convolution layer ที่มี gradient เกินช่วง int8
หรือ int16 จากการคำนวณรอบแรก แล้วขยายทั้งหมดพร้อมกันในการสร้างตารางรอบถัดไป
`6a9d8d5` ตัดการคำนวณซ้ำโดยเก็บ gradient แบบเต็มความกว้างไว้รอบเดียว
แล้วบีบตารางในบัฟเฟอร์เดิมก่อนอัปโหลดไปยัง CUDA บัฟเฟอร์ฝั่ง host
ยังจอง RAM ตามขนาดก่อนบีบ

ทดสอบบน GTX 1050 Ti กับชุดข้อมูลทางการ พูล Yiimp รับ 41/41 แชร์ และ
MeshPool รับ 8/8 แชร์ ตารางด้านล่างเป็น A/B ในเครื่องที่ใช้โมเดลที่จับจาก
แต่ละพูลอย่างละหนึ่งโมเดล ทดสอบตัวสร้างตารางเดิมและใหม่อย่างละสองรอบ
เวลาที่วัดรวมการสร้างตารางและอัปโหลดไปยัง GPU

| โมเดลจากพูล | แถวใน dataset | รอบสร้าง เดิม → ใหม่ | เวลาเฉลี่ย เดิม → ใหม่ | เวลาที่ลดลง |
| :-- | --: | --: | --: | --: |
| Yiimp slot 0 | 13,404 | 4 → 2 | 18.42 → 10.11 วินาที | 45.1% |
| MeshPool slot 1 | 7,089 | 5 → 2 | 11.18 → 5.66 วินาที | 49.4% |

การรันซ้ำให้ hash ของตารางและ layout ตรงกัน รวมถึงได้ชุด nonce ที่ผ่าน
target ตรงกันเมื่อสแกน 384 nonce ผลที่วัดคือเวลารอตารางของโมเดลใหม่
ส่วนอัตราสแกน CUDA วัดแยกกัน

### ใช้ตารางที่สร้างแล้วตอนเปิด scan handle

`neb2t_scan_open()` สร้างและอัปโหลดตารางของโมเดลที่ส่งเข้าไป เมื่อเปิดสำเร็จ
host จะบันทึก weights hash ลงใน scan handle เพื่อให้การสแกนครั้งแรกใช้
ตารางนั้นได้ทันที หาก weights hash เปลี่ยนใน handle เดิม ตัวสแกนยังสร้าง
และอัปโหลดตารางของโมเดลใหม่หนึ่งครั้ง

ทดสอบซ้ำบน GTX 1050 Ti ด้วยตัวสร้างตารางรอบเดียวและโมเดลเดียวกันที่จับจาก
Yiimp รุ่นละสองรอบ เวลาเฉลี่ยจาก `mining.notify` ถึง CUDA batch แรกที่เสร็จ
ลดจาก 7.98 เหลือ 2.89 วินาที จำนวนครั้งที่สร้างตารางก่อนสแกนลดจากสองเหลือหนึ่ง
ต้นแบบทั้งสองรอบยังสร้างตารางใหม่และส่งแชร์ได้เมื่อพูลจำลองเปลี่ยนโมเดลใน slot เดิม

ทดสอบรุ่นใหม่กับพูลจริงแห่งละสามนาที โดยใช้ share target ฝั่ง miner ตรงกัน
ครบ 32 ไบต์ คิดเป็นประมาณ 8.59 ล้าน nonce ต่อแชร์ Yiimp รับ 11/11 แชร์
และ MeshPool รับ 18/18 แชร์ ทั้งสองพูลสร้างตารางเพียงครั้งเดียวก่อนสแกนครั้งแรก
MeshPool อยู่ที่ความสูง 12048 ตลอดรอบ ส่วนการเปลี่ยนโมเดลใน slot เดิม
ตรวจด้วยการทดสอบซ้ำในเครื่อง

### โหลด gradient convolution แบบ int16 เป็นคู่

สำหรับ convolution layer แบบ int16 ที่มีจำนวน factor เป็นเลขคู่ การอ่าน
ข้อมูล 32 บิตที่จัดแนวแล้วแต่ละครั้งจะได้ gradient แบบ signed สองค่าที่อยู่ติดกัน
kernel สะสมแต่ละค่าในผลรวม 32 บิตแยกกันจากทั้ง 16 ตัวอย่าง แล้ว clip ผลรวม
แต่ละค่าก่อนบวกเข้าช่อง digest เดิม วิธีนี้มาจาก [แพตช์ paired load ของ tpfuemp](https://github.com/tpfuemp/ccminer-tpfuemp/commit/a56374932fa8674d503cbce2df84eb4d787f1973)

ทดสอบซ้ำในเครื่องบน GTX 1050 Ti ด้วยชุดข้อมูลทางการและโมเดลที่จับจากแต่ละพูล
อย่างละหนึ่งโมเดล รันวิธีละสองรอบ batch ละ 8,192 nonce โดยตรวจว่า GPU
ว่างก่อนเริ่มแต่ละรอบ

| โมเดลจากพูล | โหลดทีละค่า | โหลด int16 เป็นคู่ | โหลดทีละสี่ค่า |
| :-- | --: | --: | --: |
| Yiimp | 771.45 kH/s | 905.58 kH/s (+17.4%) | 928.09 kH/s (+20.3%) |
| MeshPool | 779.91 kH/s | 902.16 kH/s (+15.7%) | 868.77 kH/s (+11.4%) |

รุ่นที่รวมเข้า miner ใช้วิธีโหลดเป็นคู่ ซึ่งเพิ่มอัตราสแกนได้ทั้งสองโมเดล
kernel ที่รวมแล้วให้ชุด nonce ที่ผ่าน target ตรงกับ C reference ทั้ง KEP1
และ RET2 ในการสแกน 384 nonce ที่ห้าขอบเขต target

### สะสม digest และโหลด linear input เป็นกลุ่ม

kernel สะสมผลแบบทีละค่า เป็นคู่ และทีละสี่ค่าไว้ในตัวแปรของแต่ละ thread
แล้วรวมเข้าช่อง digest เดิมตอน warp reduction การโหลด linear input
เป็นคู่ใช้การอ่าน 16 บิตที่จัดแนวแล้วและสลับตำแหน่งไบต์ก่อน `__dp4a`
บน `sm_61` หนึ่ง warp ทำงานต่อ nonce ใช้ ballot จัดรายการ linear output
ที่ยังต้องคำนวณ และอ่าน input ทีละสี่ค่าเมื่อจุดเริ่มจัดแนว 4 ไบต์
สถาปัตยกรรมอื่นใช้ขนาด block ที่ตั้งไว้และโหลด linear input เป็นคู่
แนวทางโหลดเป็นคู่มาจาก [โค้ดของ tpfuemp](https://github.com/tpfuemp/ccminer-tpfuemp/commit/5227ec136be86f5c96d1c311cbb2360d92324a26)

A/B ในเครื่องบน GTX 1050 Ti ใช้โมเดลที่จับมาจากพูลตัวเดียวกันสำหรับ
ทั้งสอง kernel โดยสแกน batch ละ 8,192 nonce รุ่นละสองรอบ ผลสแกนของ
kernel ที่รวมแล้วตรงกับ C reference ที่ห้าขอบเขต target จาก 384 nonce
ทั้งสองโมเดล KEP1 และชุดทดสอบ RET2

| โมเดลจากพูล | รุ่นอ้างอิง `5df4efd` | kernel ใหม่ | เพิ่มขึ้น |
| :-- | --: | --: | --: |
| Yiimp | 938.59 kH/s | 1,456.32 kH/s | 55.2% |
| MeshPool | 913.63 kH/s | 1,476.53 kH/s | 61.6% |

ทดสอบ kernel ที่รวมแล้วกับพูลจริงแห่งละสามนาที ใช้ target ฝั่ง miner
ตรงกันครบ 32 ไบต์ คิดเป็นประมาณ 12 ล้าน nonce ต่อแชร์ แต่ละพูลตรวจแชร์
ด้วย target ของพูลตามปกติ และตอบรับครบทั้ง 31 รายการ

| พูล | แชร์ที่พูลรับ | อัตราสแกนมัธยฐาน | ตัวอย่างสูงสุด |
| :-- | --: | --: | --: |
| Yiimp | 13/13 | 1,428.55 kH/s | 1,457.65 kH/s |
| MeshPool | 18/18 | 1,146.70 kH/s | 1,440.48 kH/s |

GPU ขึ้นถึง 98°C และ SM clock ลดลงระหว่างรันต่อเนื่อง ผลพูลจริงสะท้อน
อุณหภูมิขณะทดสอบ ตัวเลขทั้งในเครื่องและบนพูลจริงยังต่ำกว่า 1.50 MH/s
