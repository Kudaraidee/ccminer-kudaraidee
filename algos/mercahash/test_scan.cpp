// Link with mercahash.o and mercahash_cpu.cpp. Define MH_CORE_ORACLE and
// link mercahash_oracle.cpp for additional comparisons with Mercatura Core.
#include <cuda_runtime_api.h>
#include <cstring>
#include <vector>
#include <cassert>
#include <chrono>
#include <cstdarg>
#include "mercahash.h"
#include "miner.h"
#ifdef NDEBUG
#error This test requires assertions
#endif
// opt_max_temp / opt_resume_temp are defined in ccminer.cpp; provide defaults
// here so test_scan can link standalone (thermal throttling disabled).
double opt_max_temp = 0.0;
double opt_resume_temp = 0.0;
static unsigned char expected[32];
static bool compare;
short device_map[MAX_GPUS];
void gpu_increment_reject(int) { assert(false && "CPU/GPU digest mismatch"); }
void gpulog(int, int, const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vfprintf(stderr, fmt, args);
    va_end(args);
    fputc('\n', stderr);
}
void bn_set_target_ratio(work*,uint32_t *hash,int) {
    if (compare) assert(!memcmp(hash,expected,sizeof(expected)));
}
bool fulltest(const uint32_t *h,const uint32_t *t) {
    for(int i=7;i>=0;i--) if(h[i]!=t[i]) return h[i]<t[i];
    return true;
}
int main() {
    int count = 0;
    cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess || count == 0) {
        fprintf(stderr, "Skipping CUDA integration test: %s\n",
                status == cudaSuccess ? "no GPU" : cudaGetErrorString(status));
        return 77;
    }
    work w{};
    unsigned long done;
    unsigned char digest[32]={0xeb,0x53,0x36,0x4f,0xeb,0xf3,0xcb,0xe0,0x79,0xbe,0x98,0xc5,0x54,0xf1,0x25,0xee,0x3b,0x78,0xcc,0x64,0xd1,0x62,0xfb,0x83,0x1f,0x43,0x64,0xf0,0xf8,0xb2,0x6d,0xd8};
    memcpy(w.target,digest,32);
    assert(scanhash_mercahash(0,&w,0,&done)==1 && done==1 && w.nonces[0]==0);
    w.target[0]--;
    assert(scanhash_mercahash(0,&w,0,&done)==0 && done==1);
    memset(w.target,0,32);
    auto start=std::chrono::steady_clock::now();
    unsigned long total=0;
    for (int i=0;i<40;i++) {
        w.data[19]=total;
        assert(scanhash_mercahash(0,&w,UINT32_MAX,&done)==0);
        total+=done;
        assert(w.data[19]==total-1);
    }
    printf("%lu hashes %.2f H/s\n",total,total/std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    // Full batches on alternating buffers after all 36 possible tuning probes.
    // Every candidate must match its freshly reconstructed CPU header.
    memset(w.target,255,32);
    for (unsigned i=0; i<4; ++i) {
        w.data[0]=i+1;
        w.data[19]=1000*i;
        assert(scanhash_mercahash(0,&w,UINT32_MAX,&done)==MAX_NONCES);
        assert(done==MAX_NONCES && w.nonces[0]==1000*i);
    }
    // Switch thermal sizes on both pinned buffers, then revisit each graph
    // with different headers. A stale graph triggers the CPU mismatch hook.
    const unsigned limits[] = {8, 16, 32, 64, 96, 13, 8, 16, 32, 64, 96};
    for (unsigned limit : limits) {
        for (unsigned stream = 0; stream < 2; ++stream) {
            ++w.data[0];
            const uint32_t first = w.data[0] * 1000;
            w.data[19] = first;
            assert(scanhash_mercahash(0,&w,first + limit - 1,&done) == MAX_NONCES);
            assert(done == MAX_NONCES && w.nonces[0] == first);
        }
    }
    w.data[0]=0;
    free_mercahash(0);
    free_mercahash(0);
    w.data[19]=UINT32_MAX-2;
    memset(w.target,255,32);
    assert(scanhash_mercahash(0,&w,UINT32_MAX,&done)==3 && done==3 && w.nonces[2]==UINT32_MAX);
    w.data[19]=0;
    assert(scanhash_mercahash(0,&w,119,&done)==MAX_NONCES);
    assert(done==MAX_NONCES && w.data[19]==MAX_NONCES-1);
    std::vector<unsigned char> pad(16 * 1024 * 1024);
    unsigned char header[80];
    compare=true;
    for (unsigned i=0;i<8;i++) {
        for (unsigned j=0;j<80;j++) header[j]=(i*89+j*37+11)&255;
        for (unsigned j=0;j<20;j++) w.data[j]=be32dec(header+4*j);
#ifdef MH_CORE_ORACLE
        mercahash_v2_hash(expected,header,pad.data());
#else
        mercahash_cpu_hash(expected,header,pad.data());
#endif
        assert(scanhash_mercahash(0,&w,w.data[19],&done)==1 && done==1);
    }
    puts("8 CPU/GPU header comparisons passed");
    free_mercahash(0);
}
