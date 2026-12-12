#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>
#endif

namespace bench {
using Clock = std::chrono::steady_clock;
inline double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
inline uint64_t mix(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
struct Core { int rank; std::vector<int> ids; };
inline std::vector<Core> topology() {
    std::vector<Core> result;
#ifdef _WIN32
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    std::vector<unsigned char> buffer(bytes);
    require(GetLogicalProcessorInformationEx(RelationProcessorCore,
        reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &bytes), "read CPU topology");
    DWORD_PTR allowed = 0, system = 0;
    require(GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system), "read process affinity");
    for (DWORD offset = 0; offset < bytes;) {
        auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()+offset);
        auto& p = info->Processor;
        for (WORD g = 0; g < p.GroupCount; ++g) {
            if (p.GroupMask[g].Group != 0) continue;
            Core core{p.EfficiencyClass, {}};
            auto mask = p.GroupMask[g].Mask & allowed;
            for (unsigned i=0; i<sizeof(mask)*8; ++i)
                if (mask & (DWORD_PTR(1)<<i)) core.ids.push_back(i);
            if (!core.ids.empty()) result.push_back(core);
        }
        offset += info->Size;
    }
#else
    cpu_set_t allowed;
    require(!sched_getaffinity(0,sizeof(allowed),&allowed), "read process affinity");
    std::map<std::pair<int,int>, std::vector<int>> physical;
    for (int id=0; id<CPU_SETSIZE; ++id) if (CPU_ISSET(id,&allowed)) {
        std::string path="/sys/devices/system/cpu/cpu"+std::to_string(id)+"/topology/";
        int socket=0, core=id;
        std::ifstream(path+"physical_package_id") >> socket;
        std::ifstream(path+"core_id") >> core;
        physical[{socket,core}].push_back(id);
    }
    for (auto& entry:physical) result.push_back({int(entry.second.size()),entry.second});
#endif
    require(!result.empty(),"empty usable CPU set");
    std::sort(result.begin(),result.end(),[](const Core& a,const Core& b) {
        if (a.rank!=b.rank) return a.rank>b.rank;
        if (a.ids.size()!=b.ids.size()) return a.ids.size()>b.ids.size();
        return a.ids.front()<b.ids.front();
    });
    return result;
}
inline const std::vector<Core> cores=topology();
inline void pin(int id) {
#ifdef _WIN32
    require(SetThreadAffinityMask(GetCurrentThread(),DWORD_PTR(1)<<id)!=0,"pin thread");
#else
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(id,&s);
    require(!pthread_setaffinity_np(pthread_self(),sizeof(s),&s),"pin thread");
#endif
}
inline uint64_t thread_cycles() {
#ifdef _WIN32
    ULONG64 value=0;
    require(QueryThreadCycleTime(GetCurrentThread(),&value),"read thread cycle charge");
    return value;
#else
    return 0;
#endif
}
inline std::vector<int> thread_counts() {
    std::vector<int> counts{1};
    for (int n=2; n<int(cores.size()); n*=2) counts.push_back(n);
    if (cores.size()>1) counts.push_back(int(cores.size()));
    return counts;
}
// Pinned team reused across dispatches. Worker completion publishes all writes.
class Team {
    int count;
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable start, finished;
    std::function<void(int)> task;
    int generation=0, pending=0;
    bool quit=false;
public:
    explicit Team(int n):count(n) {
        require(n>=1 && n<=int(cores.size()),"unsupported team size");
        for(int i=1;i<n;++i) workers.emplace_back([this,i]{
            pin(cores[i].ids.front());
            int seen=0;
            std::unique_lock lock(mutex);
            while(true) {
                start.wait(lock,[&]{return quit || seen!=generation;});
                if(quit) return;
                seen=generation;
                lock.unlock(); task(i); lock.lock();
                if(--pending==0) finished.notify_one();
            }
        });
        run([](int){});
    }
    void run(std::function<void(int)> fn) {
        if(count==1) { fn(0); return; }
        { std::lock_guard lock(mutex); task=std::move(fn); pending=count-1; ++generation; }
        start.notify_all(); task(0);
        std::unique_lock lock(mutex);
        finished.wait(lock,[&]{return pending==0;});
    }
    ~Team() {
        { std::lock_guard lock(mutex); quit=true; }
        start.notify_all(); for(auto& t:workers) t.join();
    }
};
inline long percentile(std::vector<long>& values,double fraction) {
    require(!values.empty(),"empty latency sample");
    std::sort(values.begin(),values.end());
    return values[std::min(values.size()-1,size_t(std::ceil(fraction*values.size()))-1)];
}
inline int entry(int argc,char** argv,void (*test)(),void (*run)(int)) {
    try {
        require(argc>=2,"expected host, test or run REP");
        std::string cmd=argv[1]; std::cout<<std::setprecision(12);
        if(cmd=="host") {
            std::cout<<"core,efficiency_class,logical_ids\n";
            for(size_t i=0;i<cores.size();++i) {
                std::cout<<i<<','<<cores[i].rank<<',';
                for(int id:cores[i].ids) std::cout<<id<<' ';
                std::cout<<'\n';
            }
        } else {
            pin(cores.front().ids.front());
            if(cmd=="test") {test(); std::cout<<"PASS\n";}
            else if(cmd=="run" && argc==3) run(std::stoi(argv[2]));
            else throw std::runtime_error("unknown command");
        }
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
}
}

