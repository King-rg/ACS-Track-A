#pragma once
#include "../../shared/bench.hpp"
template<bool adjustable> class BucketTable {
    struct Entry {uint64_t key,value;};
    struct alignas(64) Stripe {std::mutex mutex;};
    std::vector<std::vector<Entry>> buckets;
    std::array<Stripe,adjustable ? 128 : 64> stripes;
    size_t lock_count;
    size_t bucket(uint64_t key) const{return bench::mix(key)&(buckets.size()-1);}
    std::mutex& lock_for(size_t b) {
        if constexpr(adjustable) return stripes[b % lock_count].mutex;
        return stripes[lock_count==1 ? 0 : b%64].mutex;
    }
public:
    BucketTable(size_t keys,bool use_stripes):buckets(std::bit_ceil(std::max<size_t>(64,keys/2))),lock_count(use_stripes?64:1) {}
    void set_lock_count(size_t count) requires adjustable {
        bench::require(count>0 && count<=stripes.size(),"lock count out of range");
        lock_count=count; // Called only while every worker is idle.
    }
    // Benchmark fixture: retain original chains and capacities for exact restoration.
    using SavedChains = std::vector<std::pair<size_t,std::vector<Entry>>>;
    SavedChains isolate_writes(const std::vector<uint32_t>& keys) requires adjustable {
        if(keys.empty()) return {};
        std::vector<bool> saved(buckets.size());
        SavedChains original;
        for(auto key:keys) {
            size_t b=bucket(key);
            if(saved[b]) continue;
            saved[b]=true;
            auto& chain=buckets[b];
            std::vector<Entry> copy;
            copy.reserve(chain.capacity());
            copy.assign(chain.begin(),chain.end());
            chain.swap(copy);
            original.emplace_back(b,std::move(copy));
        }
        return original;
    }
    void restore(SavedChains& saved) requires adjustable {
        for(auto& [b,chain]:saved) buckets[b].swap(chain);
    }
    bool insert(uint64_t k,uint64_t v,bool replace=false) {
        auto b=bucket(k);std::lock_guard guard(lock_for(b));
        auto& chain=buckets[b];
        for(auto& e:chain) if(e.key==k) {if(replace)e.value=v;return false;}
        chain.push_back({k,v});return true;
    }
    bool find(uint64_t k,uint64_t& value) {
        auto b=bucket(k);std::lock_guard guard(lock_for(b));
        for(auto e:buckets[b]) if(e.key==k){value=e.value;return true;}
        return false;
    }
    bool erase(uint64_t k) {
        auto b=bucket(k);std::lock_guard guard(lock_for(b));
        auto& chain=buckets[b];
        for(auto& e:chain) if(e.key==k){e=chain.back();chain.pop_back();return true;}
        return false;
    }
};
using Table = BucketTable<false>;
using FineTable = BucketTable<true>;

