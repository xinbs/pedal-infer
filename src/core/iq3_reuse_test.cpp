#include "strata/core/iq3_reuse.hpp"
#include <algorithm>
#include <array>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <random>
using Layer = strata::core::Iq3ReuseLayer;
using A = Layer::Address;
int main() {
    std::mt19937 rng(784911);
    Layer::Stats total;
    constexpr A base=1ull<<35, host=1ull<<40, primary=1ull<<44;
    for (int slots=1;slots<=6;++slots) {
        Layer cache;
        int store[6]{-1,-1,-1,-1,-1,-1};
        int ids[64];
        for(int i=0;i<64;++i) ids[i]=i;
        for(int t=0;t<20000;++t) {
            const int count=rng()%41;
            const A size=2176000;
            std::shuffle(ids,ids+64,rng);
            A src[64],dst[64],original[64];
            int output[6];std::copy(store,store+6,output);
            bool read[6]={},written[6]={};
            for(int i=0;i<count;++i) {
                src[i]=host+size*ids[i];
                original[i]=dst[i]=rng()%4==0 ? primary+size*i : 0;
            }
            cache.apply(slots,base,size,count,ids,src,dst,total);
            for(int i=0;i<count;++i) {
                auto found=std::find(store,store+slots,ids[i]);
                if (found!=store+slots) {
                    int index=int(found-store);
                    assert(src[i]==base+size*index);
                    read[index]=true;
                } else assert(src[i]==host+size*ids[i]);
                if(original[i])assert(dst[i]==original[i]);
                if(dst[i] && !original[i]) {
                    assert(dst[i]>=base && dst[i]<base+slots*size && (dst[i]-base)%size==0);
                    int j=int((dst[i]-base)/size);
                    assert(!written[j]);
                    output[j]=ids[i];
                    written[j]=true;
                }
            }
            for(int i=0;i<slots;++i) {
                assert(!read[i] || !written[i]);
                store[i]=output[i];
                assert(store[i]==cache.entries[i].expert);
            }
        }
    }
    assert(total.demand==total.hits+total.bypass+total.full+total.filled);
    assert(total.hits>0 && total.saved==total.hits*2176000);
    std::printf("120000 plans ok. demand=%llu hits=%llu filled=%llu bypass=%llu full=%llu\n",
                total.demand,total.hits,total.filled,total.bypass,total.full);
}
