#pragma once
#include "bench.hpp"
#if defined(__i386__) || defined(__x86_64__)
#include <cpuid.h>
#include <x86intrin.h>
#endif

// The caller stays on one logical CPU. Retain timing overhead in reported latency.
class LatencyClock {
    bool use_tsc=false;
    uint64_t stamp() const {
#if defined(__i386__) || defined(__x86_64__)
        if(use_tsc) {
            unsigned aux;
            _mm_lfence();
            uint64_t t=__rdtscp(&aux);
            _mm_lfence();
            return t;
        }
#endif
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            bench::Clock::now().time_since_epoch()).count();
    }
public:
    double ticks_per_ns=1;
    long empty_median_ns=0;
    LatencyClock() {
#if defined(__i386__) || defined(__x86_64__)
        unsigned a,b,c,d;
        if(__get_cpuid(0x80000001,&a,&b,&c,&d) && (d&(1u<<27))) {
            if(__get_cpuid(0x80000007,&a,&b,&c,&d) && (d&(1u<<8))) use_tsc=true;
        }
#endif
        if(use_tsc) {
            std::vector<double> rates;
            for(int i=0;i<5;++i) {
                auto wall=bench::Clock::now();auto start=stamp();
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                auto end=stamp();double elapsed=bench::seconds(wall);
                rates.push_back((end-start)/(elapsed*1e9));
            }
            std::sort(rates.begin(),rates.end());ticks_per_ns=rates[2];
            bench::require(ticks_per_ns>0 && std::isfinite(ticks_per_ns),"timestamp calibration");
        }
        std::vector<long> overhead(2048);
        for(auto& ns:overhead){auto start=stamp();ns=duration(start,stamp());}
        empty_median_ns=bench::percentile(overhead,.5);
    }
    const char* name() const {return use_tsc?"rdtscp_lfence":"steady_clock";}
    uint64_t now() const {return stamp();}
    long duration(uint64_t a,uint64_t b) const {
        return std::lround((b-a)/ticks_per_ns);
    }
};

