// Copyright (c) 2026 The Mercatura Core developers
// Distributed under the MIT software license, see the accompanying file COPYING.
namespace mh_v2 {
template<unsigned W> __device__ __forceinline__ mh_u64 exchange(mh_u64 x, unsigned src, unsigned mask) {
    return (mh_u64(__shfl_sync(mask, unsigned(x >> 32), src, W)) << 32) |
           __shfl_sync(mask, unsigned(x), src, W);
}

constexpr unsigned FILL_THREADS=16,HASHES_PER_BLOCK=16;
// cudaMalloc and the 64-byte line stride guarantee 16-byte alignment.
__device__ __forceinline__ void store_fill_line(mh_u64 *pad, unsigned id, unsigned i, const Line &line)
{
    ulonglong2 *dst = reinterpret_cast<ulonglong2 *>(
        pad + (mh_u64(id) * MH_LINE_COUNT + i) * MH_LINE_WORDS);
    #pragma unroll
    for (unsigned j = 0; j < MH_LINE_WORDS / 2; ++j)
        dst[j] = make_ulonglong2(line.v[2*j], line.v[2*j+1]);
}
__global__ void research_fill(mh_u64* states,mh_u64* scratchpad,unsigned count,unsigned begin,unsigned end) {
 const unsigned id=(blockIdx.x*blockDim.x+threadIdx.x)*1;
 if(id>=count) return;
 const unsigned id0=id+0; mh_u64 s0[16]; for(unsigned j=0;j<16;++j) s0[j]=states[(id0<count?id0:id)*16+j];


    if (begin == 0) {
        // Domain-separated transition from initial s0 into scratchpad fill.
        s0[0] ^= 0x9E3779B97F4A7C15ULL;
        s0[5] ^= 0xBF58476D1CE4E5B9ULL;
        s0[10] ^= 0x94D049BB133111EBULL;
        s0[15] ^= 0xD6E8FEB86659FD93ULL;
    }

 for(unsigned k=begin;k<end;k+=2) {
{unsigned i=k;
{        const mh_u64 x = (mh_u64)(i);

        s0[0] += x;
        s0[7] ^= mh_rotl(x, 17);
        s0[8] += x ^ 0x9E3779B97F4A7C15ULL;
        s0[15] ^= mh_rotl(x, 41);

}
s0[0]=s0[0]+s0[4];
s0[1]=s0[1]+s0[5];
s0[2]=s0[2]+s0[6];
s0[3]=s0[3]+s0[7];
s0[12]=mh_rotl(s0[12]^s0[0],32);
s0[13]=mh_rotl(s0[13]^s0[1],32);
s0[14]=mh_rotl(s0[14]^s0[2],32);
s0[15]=mh_rotl(s0[15]^s0[3],32);
s0[8]=s0[8]+s0[12];
s0[9]=s0[9]+s0[13];
s0[10]=s0[10]+s0[14];
s0[11]=s0[11]+s0[15];
s0[4]=mh_rotl(s0[4]^s0[8],24);
s0[5]=mh_rotl(s0[5]^s0[9],24);
s0[6]=mh_rotl(s0[6]^s0[10],24);
s0[7]=mh_rotl(s0[7]^s0[11],24);
s0[0]=s0[0]+s0[4];
s0[1]=s0[1]+s0[5];
s0[2]=s0[2]+s0[6];
s0[3]=s0[3]+s0[7];
s0[12]=mh_rotl(s0[12]^s0[0],16);
s0[13]=mh_rotl(s0[13]^s0[1],16);
s0[14]=mh_rotl(s0[14]^s0[2],16);
s0[15]=mh_rotl(s0[15]^s0[3],16);
s0[8]=s0[8]+s0[12];
s0[9]=s0[9]+s0[13];
s0[10]=s0[10]+s0[14];
s0[11]=s0[11]+s0[15];
s0[4]=mh_rotl(s0[4]^s0[8],63);
s0[5]=mh_rotl(s0[5]^s0[9],63);
s0[6]=mh_rotl(s0[6]^s0[10],63);
s0[7]=mh_rotl(s0[7]^s0[11],63);
{
        Line line = {{0}};

        for (mh_u64 j = 0; j < MH_LINE_WORDS; ++j) {
            line.v[j] = s0[j] ^ s0[j + 8];
        }

        store_fill_line(scratchpad, id0, i, line);

        // Feed the newly generated line back into the evolving s0.
        s0[0] += line.v[3];
        s0[1] ^= mh_rotl(line.v[4], 11);
        s0[2] += line.v[5];
        s0[3] ^= mh_rotl(line.v[6], 23);

        s0[4] += line.v[7];
        s0[5] ^= mh_rotl(line.v[0], 37);
        s0[6] += line.v[1];
        s0[7] ^= mh_rotl(line.v[2], 53);

        s0[8] ^= line.v[5];
        s0[9] += mh_rotl(line.v[6], 7);
        s0[10] ^= line.v[7];
        s0[11] += mh_rotl(line.v[0], 19);

        s0[12] ^= line.v[1];
        s0[13] += mh_rotl(line.v[2], 31);
        s0[14] ^= line.v[3];
        s0[15] += mh_rotl(line.v[4], 47);
}
}
{unsigned i=k+1;
{        const mh_u64 x = (mh_u64)(i);

        s0[0] += x;
        s0[7] ^= mh_rotl(x, 17);
        s0[8] += x ^ 0x9E3779B97F4A7C15ULL;
        s0[15] ^= mh_rotl(x, 41);

}
s0[0]=s0[0]+s0[5];
s0[1]=s0[1]+s0[6];
s0[2]=s0[2]+s0[7];
s0[3]=s0[3]+s0[4];
s0[15]=mh_rotl(s0[15]^s0[0],32);
s0[12]=mh_rotl(s0[12]^s0[1],32);
s0[13]=mh_rotl(s0[13]^s0[2],32);
s0[14]=mh_rotl(s0[14]^s0[3],32);
s0[10]=s0[10]+s0[15];
s0[11]=s0[11]+s0[12];
s0[8]=s0[8]+s0[13];
s0[9]=s0[9]+s0[14];
s0[5]=mh_rotl(s0[5]^s0[10],24);
s0[6]=mh_rotl(s0[6]^s0[11],24);
s0[7]=mh_rotl(s0[7]^s0[8],24);
s0[4]=mh_rotl(s0[4]^s0[9],24);
s0[0]=s0[0]+s0[5];
s0[1]=s0[1]+s0[6];
s0[2]=s0[2]+s0[7];
s0[3]=s0[3]+s0[4];
s0[15]=mh_rotl(s0[15]^s0[0],16);
s0[12]=mh_rotl(s0[12]^s0[1],16);
s0[13]=mh_rotl(s0[13]^s0[2],16);
s0[14]=mh_rotl(s0[14]^s0[3],16);
s0[10]=s0[10]+s0[15];
s0[11]=s0[11]+s0[12];
s0[8]=s0[8]+s0[13];
s0[9]=s0[9]+s0[14];
s0[5]=mh_rotl(s0[5]^s0[10],63);
s0[6]=mh_rotl(s0[6]^s0[11],63);
s0[7]=mh_rotl(s0[7]^s0[8],63);
s0[4]=mh_rotl(s0[4]^s0[9],63);
{
        Line line = {{0}};

        for (mh_u64 j = 0; j < MH_LINE_WORDS; ++j) {
            line.v[j] = s0[j] ^ s0[j + 8];
        }

        store_fill_line(scratchpad, id0, i, line);

        // Feed the newly generated line back into the evolving s0.
        s0[0] += line.v[3];
        s0[1] ^= mh_rotl(line.v[4], 11);
        s0[2] += line.v[5];
        s0[3] ^= mh_rotl(line.v[6], 23);

        s0[4] += line.v[7];
        s0[5] ^= mh_rotl(line.v[0], 37);
        s0[6] += line.v[1];
        s0[7] ^= mh_rotl(line.v[2], 53);

        s0[8] ^= line.v[5];
        s0[9] += mh_rotl(line.v[6], 7);
        s0[10] ^= line.v[7];
        s0[11] += mh_rotl(line.v[0], 19);

        s0[12] ^= line.v[1];
        s0[13] += mh_rotl(line.v[2], 31);
        s0[14] ^= line.v[3];
        s0[15] += mh_rotl(line.v[4], 47);
}
}
}

 if(id0<count) for(unsigned j=0;j<16;++j) states[id0*16+j]=s0[j];
}
}


namespace mh_v2 {
constexpr unsigned MIX_WIDTH=1,MIX_THREADS=16,MIX_HASHES=16;
__device__ __forceinline__ void ResearchWriteLine(mh_u64* scratchpad,mh_u64 index,Line line,unsigned stride,unsigned id) {
    const unsigned lane=threadIdx.x%MIX_WIDTH;
for(unsigned j=lane;j<8;j+=MIX_WIDTH) scratchpad[mh_u64(id)*262144*8+index*8+j]=line.v[j];
}


MH_INLINE PrimaryResult ResearchPrimaryStep(mh_u64 *state, MH_GLOBAL mh_u64 *scratchpad, mh_u64 step, unsigned stride,
                                    unsigned id)
{
    const mh_u64 primary_seed =
        state[0] ^ mh_rotl(state[5], 17) ^ state[10] ^ mh_rotl(state[15], 41) ^ (step * CONSTANTS[0]);

    const mh_u64 primary_index = (mh_u64)(primary_seed & MH_LINE_MASK);

    const Line memory = ReadLine(scratchpad, primary_index, stride, id);

    for (mh_u64 j = 0; j < MH_LINE_WORDS; ++j) {
        const mh_u64 x = memory.v[j] ^ mh_rotl(state[j + 8], ROTATION_1[j]) ^ (step * CONSTANTS[j]);

        state[j] += x;
    }

    for (mh_u64 j = 0; j < MH_LINE_WORDS; ++j) {
        const mh_u64 y = state[j] + memory.v[(j + 3) & 7] + mh_rotl(state[(j + 5) & 7], ROTATION_2[j]);

        state[j + 8] = mh_rotl(state[j + 8] ^ y, ROTATION_1[(j + 3) & 7]);
    }

    Line written = {{0}};

    for (mh_u64 j = 0; j < MH_LINE_WORDS; ++j) {
        written.v[j] = memory.v[j] ^ state[j] ^ mh_rotl(state[j + 8], ROTATION_2[j]) ^ (step * CONSTANTS[(j + 1) & 7]);
    }

    ResearchWriteLine(scratchpad, primary_index, written, stride, id);

    state[0] ^= written.v[5];
    state[1] += mh_rotl(written.v[6], 9);
    state[2] ^= written.v[7];
    state[3] += mh_rotl(written.v[0], 21);

    state[4] ^= written.v[1];
    state[5] += mh_rotl(written.v[2], 33);
    state[6] ^= written.v[3];
    state[7] += mh_rotl(written.v[4], 45);

    state[8] += written.v[3];
    state[9] ^= mh_rotl(written.v[4], 15);
    state[10] += written.v[5];
    state[11] ^= mh_rotl(written.v[6], 27);

    state[12] += written.v[7];
    state[13] ^= mh_rotl(written.v[0], 39);
    state[14] += written.v[1];
    state[15] ^= mh_rotl(written.v[2], 51);

    PrimaryResult result = {primary_index, written};
    return result;
}



MH_INLINE SecondaryResult ResearchSecondaryStep(mh_u64 *state, MH_GLOBAL mh_u64 *scratchpad, mh_u64 step, PrimaryResult primary,
                                        unsigned stride, unsigned id)
{
    const mh_u64 secondary_seed = state[2] ^ mh_rotl(state[7], 23) ^ state[9] ^ mh_rotl(state[14], 37) ^
                                  primary.written.v[step & 7] ^ (step * CONSTANTS[3]);

    mh_u64 secondary_index = (mh_u64)(secondary_seed & MH_LINE_MASK);

    const int forced_distinct = secondary_index == primary.line_index;

    if (forced_distinct) {
        secondary_index ^= 1U;
    }

    const Line memory = ReadLine(scratchpad, secondary_index, stride, id);

    for (mh_u64 j = 0; j < MH_LINE_WORDS; ++j) {
        const mh_u64 z = memory.v[j] + state[(j + 11) & 15] + (step ^ CONSTANTS[(j + 5) & 7]);

        state[j + 8] += mh_rotl(z, ROTATION_2[j]);
    }

    for (mh_u64 j = 0; j < MH_LINE_WORDS; ++j) {
        state[j] = mh_rotl(state[j] ^ memory.v[(j + 5) & 7] ^ state[j + 8], ROTATION_1[j]);
    }

    Line written = {{0}};

    for (mh_u64 j = 0; j < MH_LINE_WORDS; ++j) {
        written.v[j] =
            memory.v[j] + state[j] + mh_rotl(state[j + 8], ROTATION_1[(j + 2) & 7]) + (step * CONSTANTS[(j + 6) & 7]);
    }

    ResearchWriteLine(scratchpad, secondary_index, written, stride, id);

    state[0] += written.v[7];
    state[1] ^= mh_rotl(written.v[0], 13);
    state[2] += written.v[1];
    state[3] ^= mh_rotl(written.v[2], 25);

    state[4] += written.v[3];
    state[5] ^= mh_rotl(written.v[4], 35);
    state[6] += written.v[5];
    state[7] ^= mh_rotl(written.v[6], 49);

    state[8] ^= written.v[2];
    state[9] += mh_rotl(written.v[3], 17);
    state[10] ^= written.v[4];
    state[11] += mh_rotl(written.v[5], 29);

    state[12] ^= written.v[6];
    state[13] += mh_rotl(written.v[7], 43);
    state[14] ^= written.v[0];
    state[15] += mh_rotl(written.v[1], 55);

    SecondaryResult result = {secondary_index, written, forced_distinct};
    return result;
}

MH_INLINE void ResearchCrossLaneMix(mh_u64 *state, mh_u64 step)
{
    state[0] ^= step;
    state[8] += step * CONSTANTS[2];

    MercaARXRound(state);
    MercaARXRound(state);
}

MH_INLINE void ResearchCheckpoint(mh_u64 *state, mh_u64 step, PrimaryResult primary, SecondaryResult secondary)
{
    unsigned char bytes[303];
    const char domain[] = MH_CHECKPOINT_DOMAIN;
    unsigned pos = 0;
    for (unsigned i = 0; i < sizeof(domain) - 1; ++i)
        bytes[pos++] = (unsigned char)domain[i];
    mh_write64(bytes + pos, step);
    pos += 8;
    mh_write64(bytes + pos, primary.line_index);
    pos += 8;
    mh_write64(bytes + pos, secondary.line_index);
    pos += 8;
    for (unsigned i = 0; i < 16; ++i) {
        mh_write64(bytes + pos, state[i]);
        pos += 8;
    }
    for (unsigned i = 0; i < 8; ++i) {
        mh_write64(bytes + pos, primary.written.v[i]);
        pos += 8;
    }
    for (unsigned i = 0; i < 8; ++i) {
        mh_write64(bytes + pos, secondary.written.v[i]);
        pos += 8;
    }
    unsigned char digest[64];
    mh_sha3(bytes, pos, digest, 64);
    for (unsigned j = 0; j < 8; ++j) {
        state[j] ^= mh_read64(digest + j * 8);
        state[j + 8] += mh_rotl(mh_read64(digest + ((j + 3) & 7) * 8), CHECKPOINT_ROTATION[j]);
    }
    MercaARXRound(state);
}
MH_INLINE void ResearchMixScratchpad(mh_u64 *state, MH_GLOBAL mh_u64 *scratchpad, unsigned begin, unsigned end, unsigned stride,
                             unsigned id)
{
    for (mh_u64 step = begin; step <= end; ++step) {
        const PrimaryResult primary = ResearchPrimaryStep(state, scratchpad, step, stride, id);

        if (step % MH_SECONDARY_INTERVAL == 0) {
            const SecondaryResult secondary = ResearchSecondaryStep(state, scratchpad, step, primary, stride, id);

            if (step % MH_CROSS_LANE_INTERVAL == 0) {
                ResearchCrossLaneMix(state, step);
            }

            if (step % MH_CHECKPOINT_INTERVAL == 0) {
                ResearchCheckpoint(state, step, primary, secondary);
            }
        }
    }
}


__global__ void research_mix(mh_u64* states,mh_u64* scratchpad,unsigned count,unsigned begin,unsigned end) {
    // One thread per hash. MIX_WIDTH==1 so every thread owns its hash fully.
    const unsigned id=blockIdx.x*MIX_HASHES+threadIdx.x;
    if(id>=count) return;
    mh_u64 state[16];
    for(unsigned j=0;j<16;++j) state[j]=states[id*16+j];
    ResearchMixScratchpad(state,scratchpad,begin,end,count,id);
    for(unsigned j=0;j<16;++j) states[id*16+j]=state[j];
}
}

namespace mh_v2 {
__device__ __forceinline__ void bind_arx8(mh_u64& a,mh_u64& b,unsigned j,unsigned mask,bool diagonal) {
{const mh_u64 v=exchange<8>(a,((1*4+((j%4+(diagonal?1:0)+8)%4))),mask); if(j/4==0) a=a+v;}
{const mh_u64 v=exchange<8>(a,((0*4+((j%4+(diagonal?-3:0)+8)%4))),mask); if(j/4==1) b=mh_rotl(b^v,32);}
{const mh_u64 v=exchange<8>(b,((1*4+((j%4+(diagonal?1:0)+8)%4))),mask); if(j/4==0) b=b+v;}
{const mh_u64 v=exchange<8>(b,((0*4+((j%4+(diagonal?1:0)+8)%4))),mask); if(j/4==1) a=mh_rotl(a^v,24);}
{const mh_u64 v=exchange<8>(a,((1*4+((j%4+(diagonal?1:0)+8)%4))),mask); if(j/4==0) a=a+v;}
{const mh_u64 v=exchange<8>(a,((0*4+((j%4+(diagonal?-3:0)+8)%4))),mask); if(j/4==1) b=mh_rotl(b^v,16);}
{const mh_u64 v=exchange<8>(b,((1*4+((j%4+(diagonal?1:0)+8)%4))),mask); if(j/4==0) b=b+v;}
{const mh_u64 v=exchange<8>(b,((0*4+((j%4+(diagonal?1:0)+8)%4))),mask); if(j/4==1) a=mh_rotl(a^v,63);}
}

__device__ __forceinline__ void bind_round8(mh_u64& a,mh_u64& b,unsigned j,unsigned mask) {
    bind_arx8(a,b,j,mask,false); bind_arx8(a,b,j,mask,true);
}
__global__ void research_bind(mh_u64* states,mh_u64* scratchpad,unsigned count,unsigned begin,unsigned end) {
    // 8 hashes per block: each warp (32 threads) processes 1 hash using only
    // lanes 0-7, exactly as the original 32-thread single-hash kernel did.
    const unsigned warpId = threadIdx.x / 32;
    const unsigned laneId = threadIdx.x % 32;
    const unsigned j = laneId & 7;           // 0..7, same as original threadIdx.x&7
    const unsigned id = blockIdx.x * 8 + warpId;
    if(id >= count) return;
    const unsigned mask = 0xffffffffu;
    mh_u64 a = states[id*16+j], b = states[id*16+8+j];
    if(begin == 0) {
        if(j == 0) { a ^= 0xA0761D6478BD642FULL; b += 0xE7037ED1A0B428DBULL; }
        bind_round8(a, b, j, mask);
    }
    mh_u64* pad = scratchpad + mh_u64(id) * 262144 * 8;
    const unsigned r1 = ROTATION_1[j], r2 = ROTATION_2[j];
    for(unsigned block = begin; block < end; ++block) {
        const mh_u64 block_base = mh_u64(block) * 64u * 8u;
        const mh_u64 seed = exchange<8>(a, 0, mask) ^ mh_rotl(exchange<8>(a, 7, mask), 19) ^ exchange<8>(b, 5, mask) ^
            pad[block_base] ^ mh_rotl(pad[block_base + 7], 31) ^
            (mh_u64(block) * 0xBF58476D1CE4E5B9ULL) ^ 0x8EBC6AF09C88C6E3ULL;
        const unsigned previous = block == 0 ? 4095 : block - 1;
        const unsigned reference = block == 0 ? 4095 : unsigned(seed % mh_u64(block));
        const unsigned rotation = (seed >> 17) & 63;
        const mh_u64 prev_base = mh_u64(previous) * 64u * 8u;
        const mh_u64 ref_base = mh_u64(reference) * 64u * 8u;
        mh_u64 acc = 0;
        __syncwarp(mask);
        for(unsigned line = laneId / 8; line < 64; line += 4) {   // was threadIdx.x/8
            const mh_u64 current = pad[block_base + (mh_u64(line) * 8u + mh_u64(j))];
            const mh_u64 prev = pad[prev_base + (mh_u64(((line + 63) & 63)) * 8u + mh_u64((j + 1) & 7))];
            const mh_u64 ref = pad[ref_base + (mh_u64(((line + rotation) & 63)) * 8u + mh_u64((j + 3) & 7))];
            const unsigned index = (j + line) & 15;
            const mh_u64 lower = exchange<8>(a, index & 7, mask), upper = exchange<8>(b, index & 7, mask);
            const mh_u64 word = index < 8 ? lower : upper;
            const mh_u64 tag = mh_u64(block) ^ (mh_u64(line) * 0x9E3779B97F4A7C15ULL);
            const mh_u64 bound = (current + prev) ^ mh_rotl(ref + word, r1) ^ mh_rotl(tag, r2);
            pad[block_base + (mh_u64(line) * 8u + mh_u64(j))] = bound;
            const mh_u64 next = exchange<8>(bound, (j + 1) & 7, mask);
            acc ^= bound + mh_rotl(next, r2);
        }
        __syncwarp(mask);
        acc ^= exchange<32>(acc, laneId ^ 8, mask);   // was threadIdx.x^8
        acc ^= exchange<32>(acc, laneId ^ 16, mask);  // was threadIdx.x^16
        const mh_u64 rotated = exchange<8>(acc, (j + 3) & 7, mask);
        a ^= acc + seed;
        b += mh_rotl(rotated, r1) ^ mh_u64(block);
        if((block + 1) % 16 == 0) bind_round8(a, b, j, mask);
    }
    if(end == 4096) bind_round8(a, b, j, mask);
    if(laneId < 8) { states[id*16+j] = a; states[id*16+j+8] = b; }  // was threadIdx.x<8
}
}
