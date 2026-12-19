# ผลตรวจสอบ MercaHash V2

โค้ดอ้างอิง: [Mercatura Core รุ่น a2e485b](https://github.com/Mercatura-Official/Mercatura-Core/tree/a2e485bfa85c621a9dbace3e6a587544ac3fafdd)

ใช้ `src/mining/mercahash_gpu_specialized.h` ตรงกับต้นฉบับทุกไบต์ และคัดลอกเคอร์เนล V2 จาก `src/mining/cuda_backend.cu` บรรทัด 36–476 มาไว้ใน `mercahash_v2_kernels.cuh` ขั้นตอน `FinalSample` อ่าน scratchpad 256 ครั้งและทำ ARX ทุก 16 ครั้ง จากนั้นจึงคำนวณ SHA3 ใช้หน่วยความจำ 16 MiB ต่อ nonce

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

ยังไม่ได้ยืนยันการรับ share จากพูล mainnet หรือทดสอบบน Windows
