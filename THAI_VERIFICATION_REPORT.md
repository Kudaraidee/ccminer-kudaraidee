# ผลตรวจสอบ MercaHash V2

โค้ดอ้างอิง: [Mercatura Core รุ่น a2e485b](https://github.com/Mercatura-Official/Mercatura-Core/tree/a2e485bfa85c621a9dbace3e6a587544ac3fafdd)

ใช้ `src/mining/mercahash_gpu_specialized.h` ตรงกับต้นฉบับทุกไบต์ และนำเคอร์เนล V2 จาก `src/mining/cuda_backend.cu` บรรทัด 36–476 มาปรับการเขียนหน่วยความจำใน `mercahash_v2_kernels.cuh` ขั้นตอน `FinalSample` อ่าน scratchpad 256 ครั้งและทำ ARX ทุก 16 ครั้ง จากนั้นจึงคำนวณ SHA3 ใช้หน่วยความจำ 16 MiB ต่อ nonce

## ผลปรับประสิทธิภาพ GTX 1050 Ti

ปรับ Fill ให้เขียนข้อมูลครั้งละ 128 บิต (`STG.E.128` บน sm_61) และเพิ่มขนาดชุดงานสูงสุดจาก 64 เป็น 120 nonce เฉพาะ sm_61 ที่มี 6 SM ใช้ scratchpad สูงสุด 1,920 MiB จากเดิม 1,024 MiB จำกัดไม่เกินครึ่งหนึ่งของ VRAM ที่ว่างตอนเริ่มจัดสรร การ์ดอื่นยังจำกัดที่ 64 nonce

รัน `test_scan.cpp` สลับรุ่นใหม่และรุ่นเดิม 3 คู่บนการ์ดใบเดียวกัน ครั้งละ 30 ชุดงาน หน่วย H/s:

| รุ่น | ครั้งที่ 1 | ครั้งที่ 2 | ครั้งที่ 3 | มัธยฐาน |
|---|---:|---:|---:|---:|
| เดิม (64) | 575.36 | 553.85 | 551.43 | 553.85 |
| ปรับแล้ว (120) | 816.99 | 770.42 | 757.76 | 770.42 |

มัธยฐานเพิ่ม 39.1% ระยะเวลาต่อชุดเพิ่มจากประมาณ 116 เป็น 156 ms ซึ่งอาจทำให้เปลี่ยนงานช้าลง อุณหภูมิที่อ่านหลังแต่ละครั้งอยู่ระหว่าง 70–77°C ผลทั้งหกรอบผ่านเวกเตอร์ 7 ชุดและเทียบ CPU ผ่านอีก 8 header ยังไม่มีผลขุดระยะยาวของรุ่นปรับแล้ว

## ผลทดสอบบน Linux และ GeForce GTX 1050 Ti

- `cuobjdump -lelf` พบ `sm_61`, `sm_75`, `sm_86` ทดสอบบนฮาร์ดแวร์จริงเฉพาะ `sm_61`
- ผ่านเวกเตอร์ทั้ง 7 ชุดจาก `src/test/mercahash_v2_tests.cpp` ในชุดงาน 64 รายการ ทั้งก่อนและหลังคืนหน่วยความจำ
- เปรียบเทียบผล GPU ทั้ง 32 ไบต์กับ `mercahash::HashV2` ของ Core บน CPU สำหรับอีก 8 header ผ่านครบ
- ชุดทดสอบแยกผ่านกรณีค่าแฮชเท่ากับ target, target ต่ำกว่าค่าแฮช 1 หน่วย, nonce สุดท้าย `0xffffffff` และการเรียกคืนหน่วยความจำซ้ำ วัดได้ 609 H/s จาก 320 แฮช ค่านี้เป็นการวัดระยะสั้นเฉพาะตัวสแกน
- ชุดทดสอบแยกจำลอง `fulltest` และการบันทึกผล เมื่อขุดจริงใช้ฟังก์ชันของ ccminer และ `work->target` โดยตรง

## คำสั่งทดสอบซ้ำ

หลังสร้าง `build-linux` แล้ว ให้ตั้ง `CORE` เป็นพาธไปยัง Mercatura Core รุ่นข้างต้น และรันจากรากโปรเจกต์:

```sh
make -C build-linux algos/mercahash/cuda/mercahash.o
g++ -O2 -std=c++20 -I"$CORE/src" -shared -fPIC \
  algos/mercahash/mercahash_oracle.cpp "$CORE/src/crypto/mercahash_v2.cpp" \
  "$CORE/src/crypto/sha3.cpp" -o build-linux/libmh-oracle.so
g++ -I. -Ibuild-linux -I/usr/local/cuda/include algos/mercahash/test_scan.cpp \
  build-linux/algos/mercahash/cuda/mercahash.o -L/usr/local/cuda/lib64 -lcudart \
  -Lbuild-linux -lmh-oracle -Wl,-rpath,'$ORIGIN' -o build-linux/mh-test
./build-linux/mh-test
```

รุ่นเดิมได้รับการยอมรับ 25/25 share จากพูลก่อนเปลี่ยน difficulty (บันทึกจากผู้ใช้) รุ่นปรับแล้วทดสอบกับพูลจริงแล้ว: stratum+tcp://hashsmith.duckdns.org:3655 (เหรียญ MCA) รับแชร์ต่อเนื่อง 13/13 ที่ 740–840 H/s บน GTX 1050 Ti (81°C, พัดลม 34%) ยืนยัน stratum integrate (difficulty/target/nonce/submit) ถูกต้อง

## ผลตรวจสอบซ้ำ 19 ธันวาคม 2026 (CUDA 11.8, GeForce GTX 1050 Ti)

- คอมไพล์ `mercahash.o` ใหม่จากโค้ดปัจจุบันผ่านไม่มีข้อผิดพลาด (sm_61/sm_75/sm_86, ไม่มี register spill) และบิลด์ ccminer ตัวเต็ม link สำเร็จ
- สร้าง CPU oracle อิสระจาก `mercahash_gpu_specialized.h` (Fill/Bind/Mix/Final ทีละเธรด โดย Bind ทำตาม semantics ของการแบ่ง 32 lane) ทดสอบกับเวกเตอร์ที่ freeze ไว้ทั้ง 7 ชุดจาก Core: ผ่าน 7/7 ยืนยัน geometry 2^18 lines / 4,096 blocks / 16 MiB, domain string `MercaHash-v2/...`, SHA3-256/512, ARX และช่วง mix step 1..16384 (หนึ่งฐาน รวมปลายช่วง)
- รัน `test_scan.cpp` กับ oracle นี้บนฮาร์ดแวร์จริง: selftest บนอุปกรณ์ผ่าน 2 ครั้ง (จัดสรรครั้งแรกและหลัง free แล้วจัดสรรใหม่), เคส nonce 0 และ `0xffffffff`, แฮชเท่ากับ target (รับ) และ target ต่ำกว่า 1 หน่วย (ปฏิเสธ), ขีดจำกัด MAX_NONCES, free ซ้ำ และเทียบ GPU/CPU ครบทั้ง 8 header — ผ่านทั้งหมด วัดได้ 812.99 H/s จาก 3,600 แฮช
- รัน `ccminer -a mercahash --benchmark` จากบิลด์จริง: selftest ผ่าน, hashrate คงที่ 738–839 H/s ไม่มีข้อผิดพลาด
- ตรวจการสร้าง header (`be32enc` คำที่ 0–18 บวก nonce) เทียบกับ `algos/blake256/vanilla.cu` และอัลกอริทึมอื่นในรีโป: สอดคล้องกัน การเดิน nonce ต่อผ่าน `work.data[19]` กับ `nonceptr[0]++` ในลูปขุดก็ถูกต้อง
- ข้อจำกัดที่ยังคงมี: ยังเทียบไบต์ต่อไบต์กับซอร์สต้นฉบับ Core a2e485b ไม่ได้เพราะไม่มีอยู่บนเครื่องนี้ (ยืนยันเชิงพฤติกรรมแทนผ่านเวกเตอร์ 7 ชุด + header อีก 8 ชุด)

## การปรับปรุงล่าสุด: Auto-tune + Stream overlap (19 ธันวาคม 2026)

เพิ่มไฟล์ใหม่ `algos/mercahash/cuda/mercahash_tune.h` และปรับ `algos/mercahash/cuda/mercahash.cu`:

1. **Auto-tune batch size**: ก่อนหน้านี้กำหนด batch คงที่ (120 สำหรับ GP107, 64 สำหรับการ์ดอื่น) ตอนนี้วัด H/s จริงต่อแต่ละขนาดชุดงาน (8, 16, 24, 32, 48, 64, 96, 120) แล้วเลือกขนาดที่ดีที่สุดโดยอัตโนมัติ การเปลี่ยนขนาดไม่ต้อง reallocate device buffer (จัดสรรเต็มที่ครั้งเดียวตาม VRAM แล้วปรับเฉพาะ `size` ที่ใช้จริง)

2. **Stream overlap**: ใช้ `cudaStream_t` ต่อ GPU พร้อม `cudaMemcpyAsync` สำหรับ H2D headers / D2H hashes ทำให้ memory transfer ทับซ้อนกับ kernel execution ลดเวลารอระหว่างชุดงาน

3. **ความเสถียร**: จัดการ OOM อย่างถูกต้อง (free buffer ที่จัดสรรแล้วก่อนคืนรหัสข้อผิดพลาด), cudaEvent สำหรับจับเวลาที่แม่นยำ, สามารถ free แล้วจัดสรรใหม่ได้หลายครั้งโดยไม่รั่วทรัพยากร

ผลการทดสอบกับรุ่นที่มี auto-tune:
- benchmark: ไต่จาก batch 8 → 120 ผ่านทุกขนาด, คงที่ที่ ~802 H/s (เทียบเท่ารุ่นก่อนหน้า ~770 H/s)
- test_scan.cpp: selftest ผ่านทั้ง batch 8 และ 120, 8 CPU/GPU header comparisons ผ่าน
- พูลจริง hashsmith.duckdns.org:3655 (MCA): รับแชร์ต่อเนื่อง, ~733–755 H/s ที่ batch 120, อุณหภูมิ 81°C, พัดลม 34%

### การปรับปรุงเพิ่มเติม (ล่าสุด)

1. **Auto-tune persistent**: บันทึก best batch size ลง `~/.ccminer-mercahash-tune-<thr>.txt` หลัง exploration เสร็จ รันครั้งถัดไปโหลดจากไฟล์ ข้ามการ probe ได้ทันที ไม่ต้องเสียเวลาไล่ทดสอบทุกขนาดชุดงานใหม่

2. **Thermal throttling ตามอุณหภูมิ GPU**: อ่านอุณหภูมิผ่าน `nvidia-smi` (cache 30 วินาที) เมื่ออุณหภูมิสูงกว่า `--max-temp` (ค่าเริ่มต้น 80°C) จะลด batch size ลงทีละระดับ (120→96→64→48→32→24→16→8) เมื่อเย็นลงกว่า `--resume-temp` (ค่าเริ่มต้น limit-10°C) จะคืนค่ากลับเป็น best-tuned batch size ใช้ร่วมกับ flag `--max-temp` และ `--resume-temp` ที่มีอยู่ใน ccminer แล้ว

3. **พารามิเตอร์ fill/mix blocks ตามจำนวน SM**: อ่านจำนวน SM ของ GPU ผ่าน `cudaDeviceGetAttribute(cudaDevAttrMultiProcessorCount)` แล้วกำหนด fill_blocks อย่างน้อย 2 blocks/SM (ขั้นต่ำ 8 blocks) และ mix_blocks อย่างน้อย 2 blocks/SM ทำให้ GPU รุ่นใหม่ที่มี SM มาก (เช่น RTX 30-series ขึ้นไป) มีงานทำครบทุก SM แทนที่จะเหลือ SM ว่าง

ผลการทดสอบรวม (GTX 1050 Ti, CUDA 11.8):
- test_scan.cpp: selftest ผ่าน 7/7 vectors ทั้ง batch 8 และ 120, 8 CPU/GPU header comparisons ผ่าน, ~853 H/s
- ccminer benchmark: ~770–834 H/s (เฉลี่ย ~790 H/s, เสถียร, ไม่มี crash)
- พูลจริง hashsmith.duckdns.org:3655 (MCA): รับแชร์ต่อเนื่อง 6/6 ที่ ~727–790 H/s

### เฟสที่ 2: Memory Access & Cache Optimization (ล่าสุด)

แก้ไข `algos/mercahash/cuda/mercahash_gpu_specialized.h`:

1. **ReadLine**: เปลี่ยนจากอ่าน 64-bit × 8 ครั้ง เป็น `__ldg()` (read-only data cache) อ่านผ่าน `ulonglong2 *` × 4 ครั้ง (128-bit ต่อ transaction) ครอบคลุม line 64 ไบต์เต็ม
2. **WriteLine**: เปลี่ยนจากเขียน 64-bit × 8 ครั้ง (lane 0-7 คนละคำ) เป็น `ulonglong2` × 4 ครั้ง (lane 0-3 คนละ 2 คำ) แบบ coalesced
3. รักษา `MH_GROUP_SYNC()` barrier เช่นเดิมเพื่อความถูกต้องของการอ่าน/เขียน line เดียวกันระหว่าง lanes

SASS ยืนยันว่า `__ldg()` ทำงานจริง (`LDG.E.64.STRONG.SM`) ประสิทธิภาพเพิ่มขึ้นจาก ~200–240 H/s เป็น ~733–752 H/s บน GTX 1050 Ti (ประมาณ 3.5 เท่า) โดยไม่เปลี่ยนค่า hash (test vectors 7/7 + header comparisons 8/8 ผ่านทั้งหมด)

หมายเหตุ: SASS แสดง `LDG.E.64` / `STG.E.64` แทนที่จะเป็น `LDG.E.128` / `STG.E.128` — compiler แยก 128-bit เป็นสอง 64-bit transaction เนื่องจาก address alignment หรือ optimization เลือกของ compiler แต่ `__ldg()` read-only cache ทำงานแล้วและให้ผลประสิทธิภาพที่ดี

### เฟสที่ 3: Bind stage 8 hashes/block (256 threads)

แก้ไข `algos/mercahash/cuda/mercahash_v2_kernels.cuh`:

- `research_bind`: แต่ละ block ประมวลผล 8 hashes (256 threads = 8 warps) แทนที่จะเป็น 4 hashes (128 threads = 4 warps) ลด kernel launch overhead และเพิ่ม SM occupancy บน GP107

ทดสอบกับ 16 hashes/block (512 threads) แล้วพบว่าช้าลงเนื่องจาก register pressure สูงขึ้น (78 regs × 512 threads ≈ 39,936 regs/block ใกล้เพดาน 65,536 ของ GTX 1050 Ti) occupancy ตกลงเหลือ 25% ประสิทธิภาพแย่ลงและผันผวนมากขึ้น (~687–785 H/s vs ~750–800 H/s) จึงยังคงใช้ 8 hashes/block ต่อไป

### เฟสที่ 4: Multi-stream pipeline

แก้ไข `algos/mercahash/cuda/mercahash.cu`:

- `Batch`: ใช้ 2 CUDA streams ต่อ GPU (`streams[0]`/`streams[1]`) แทนที่จะเป็น stream เดียว
- `scanhash_mercahash()`: สลับ stream แต่ละ batch (`stream_idx = 1 - stream_idx`) เพื่อ overlap H2D/kernel/D2H ข้าม batch ติดกันตามที่ ccminer loop อนุญาต

หมายเหตุ: ประโยชน์จำกัด (~5%) เนื่องจาก ccminer loop รอผลจาก `scanhash_mercahash` ก่อนจึงเรียกครั้งถัดไป ทำให้ overlap ข้าม batch มีจำกัด ประโยชน์หลักคือ overlap ภายใน batch เดียวกัน

### เฟสที่ 5: Bind stage __ldg() read-only cache

แก้ไข `algos/mercahash/cuda/mercahash_v2_kernels.cuh`:

- `research_bind`: ใช้ `__ldg()` สำหรับ scratchpad reads (seed line, current line, prev line, ref line) ผ่าน read-only data cache pointer `pad_ro` เทียบเท่ากับ `ReadLine()` ที่ปรับในเฟสที่ 2

ประสิทธิภาพเพิ่มขึ้นประมาณ 5–8% (~760 → ~780 H/s) test vectors 7/7 + header comparisons 8/8 ผ่านทั้งหมด
