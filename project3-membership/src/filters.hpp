#pragma once
#include "../../shared/bench.hpp"
using bench::mix;
using bench::require;
struct Packed {
    int width; std::vector<uint8_t> bytes;
    Packed(size_t n,int w):width(w),bytes((n*w+7)/8,0) {}
    uint32_t get(size_t i) const {
        size_t bit=i*width, byte=bit/8; unsigned shift=bit%8;
        unsigned word=bytes[byte];
        if(shift+width>8) word|=unsigned(bytes[byte+1])<<8;
        if(shift+width>16) word|=unsigned(bytes[byte+2])<<16;
        return (word>>shift)&((1u<<width)-1);
    }
    void set(size_t i,unsigned value) {
        size_t bit=i*width, byte=bit/8; unsigned shift=bit%8;
        unsigned mask=((1u<<width)-1)<<shift, v=value<<shift;
        bytes[byte]=(unsigned(bytes[byte])&~mask)|(v&mask);
        if(shift+width>8) bytes[byte+1]=(unsigned(bytes[byte+1])&~(mask>>8))|((v&mask)>>8);
        if(shift+width>16) bytes[byte+2]=(unsigned(bytes[byte+2])&~(mask>>16))|((v&mask)>>16);
    }
};
class Bloom {
    std::vector<std::array<uint64_t,8>> blocks; int hashes;
    std::pair<uint64_t,uint64_t> location(uint64_t key) const {
        return {mix(key^772717ULL)%blocks.size(),mix(key^345857ULL)};
    }
public:
    Bloom(size_t n,double fpr):blocks(std::max<size_t>(1,std::ceil(-double(n)*std::log(fpr)/(std::log(2.)*std::log(2.)*512)))),
        hashes(std::max(1,int(std::round(-std::log2(fpr))))) {}
    void add(uint64_t key) {
        auto [block,h]=location(key); unsigned start=h&511, step=((h>>32)&511)|1;
        for(int j=0;j<hashes;++j) {unsigned p=(start+j*step)&511;blocks[block][p/64]|=1ULL<<(p%64);}
    }
    bool has(uint64_t key) const {
        auto [block,h]=location(key); unsigned start=h&511, step=((h>>32)&511)|1;
        for(int j=0;j<hashes;++j) {unsigned p=(start+j*step)&511;if(!(blocks[block][p/64]&(1ULL<<(p%64)))) return false;}
        return true;
    }
    size_t bytes() const {return blocks.size()*sizeof(blocks[0]);}
};
class Xor {
    size_t block; uint64_t salt=0; int width;
    Packed table;
    std::array<size_t,3> positions(uint64_t h) const {
        return {uint32_t(h)%block,block+uint32_t(std::rotl(h,21))%block,2*block+uint32_t(std::rotl(h,42))%block};
    }
    unsigned finger(uint64_t h) const {return (h^(h>>32))&((1u<<width)-1);}
public:
    int attempts=0;
    Xor(const std::vector<uint64_t>& keys,int w):block(16+size_t(std::ceil(keys.size()*1.27/3))),width(w),table(3*block,w) {
        for(attempts=1;attempts<=100;++attempts) {
            salt=mix(78373+attempts);
            std::vector<int> degree(3*block);
            std::vector<uint64_t> edges(3*block);
            for(auto k:keys) {auto h=mix(k^salt); for(auto p:positions(h)) {++degree[p];edges[p]^=h;}}
            std::vector<size_t> queue;
            for(size_t p=0;p<degree.size();++p) if(degree[p]==1) queue.push_back(p);
            std::vector<std::pair<size_t,uint64_t>> order; order.reserve(keys.size());
            while(!queue.empty()) {
                size_t p=queue.back();queue.pop_back(); if(degree[p]!=1) continue;
                auto h=edges[p];order.emplace_back(p,h);
                for(auto q:positions(h)) {edges[q]^=h;if(--degree[q]==1) queue.push_back(q);}
            }
            if(order.size()!=keys.size()) continue;
            for(auto it=order.rbegin();it!=order.rend();++it) {
                auto [p,h]=*it;unsigned v=finger(h);
                for(auto q:positions(h)) if(q!=p) v^=table.get(q);
                table.set(p,v);
            }
            return;
        }
        throw std::runtime_error("XOR graph failed to peel");
    }
    bool has(uint64_t key) const {
        auto h=mix(key^salt);auto p=positions(h);
        return (table.get(p[0])^table.get(p[1])^table.get(p[2]))==finger(h);
    }
    size_t bytes() const{return table.bytes.size();}
};
class Cuckoo {
    size_t buckets; int width; Packed table; uint64_t state=293791;
    unsigned fp(uint64_t k) const {return 1+mix(k^283223ULL)%((1u<<width)-1);}
    size_t other(size_t i,unsigned f) const {
        // Even bucket count and odd pivot give a distinct, reversible alternate.
        size_t pivot=(mix(f)|1ULL)%buckets;
        return (pivot+buckets-i)%buckets;
    }
    int slot(size_t b,unsigned target) const {
        for(int s=0;s<4;++s) if(table.get(4*b+s)==target) return s;
        return -1;
    }
public:
    uint64_t evictions=0;
    Cuckoo(size_t n,double load,int w):buckets(std::max<size_t>(2,2*size_t(std::ceil(n/(8*load))))),width(w),table(4*buckets,w) {}
    bool add(uint64_t k) {
        auto f=fp(k);size_t a=mix(k^37193ULL)%buckets,b=other(a,f);
        for(auto bucket:{a,b}) if(int s=slot(bucket,0);s>=0){table.set(4*bucket+s,f);return true;}
        std::array<std::pair<size_t,unsigned>,256> history;
        state=mix(state);size_t bucket=state&1?a:b;
        for(auto& entry:history) {
            state=mix(state);size_t pos=4*bucket+(state&3); unsigned victim=table.get(pos);
            entry={pos,victim};table.set(pos,f);++evictions;
            bucket=other(bucket,victim);f=victim;
            if(int s=slot(bucket,0);s>=0){table.set(4*bucket+s,f);return true;}
        }
        for(auto it=history.rbegin();it!=history.rend();++it) table.set(it->first,it->second);
        return false;
    }
    bool has(uint64_t k) const {
        auto f=fp(k);size_t a=mix(k^37193ULL)%buckets;
        return slot(a,f)>=0 || slot(other(a,f),f)>=0;
    }
    bool erase(uint64_t k) {
        auto f=fp(k);size_t a=mix(k^37193ULL)%buckets;
        for(size_t b:{a,other(a,f)}) if(int s=slot(b,f);s>=0){table.set(4*b+s,0);return true;}
        return false;
    }
    size_t bytes() const{return table.bytes.size();}
    size_t capacity() const{return 4*buckets;}
};

