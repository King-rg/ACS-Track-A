#pragma once
#include "../../shared/latency.hpp"
#include <memory>

namespace fine {
using namespace bench;
constexpr int batch_size=200000, latency_stride=8;
struct Case { std::string kind; int keys, threads, locks, writes, hot, stride; };
struct Action { uint32_t key; char op; };
struct Result {
    alignas(64) uint64_t cycles=0, checksum=0, errors=0, hits=0;
    std::vector<uint64_t> ticks;
};

struct Inputs {
    std::vector<uint32_t> uniform, unique;
    std::vector<unsigned char> write_rank, hot_rank;
    explicit Inputs(int n,int rep):uniform(batch_size),unique(n),write_rank(batch_size),hot_rank(batch_size) {
        std::mt19937_64 rng(76543ULL*rep+n);
        for(int j=0;j<batch_size;++j) {
            uniform[j]=1+rng()%(n-1);
            write_rank[j]=hot_rank[j]=j%100;
        }
        std::iota(unique.begin(),unique.end(),0);
        std::shuffle(unique.begin(),unique.end(),rng);
        std::shuffle(write_rank.begin(),write_rank.end(),rng);
        std::shuffle(hot_rank.begin(),hot_rank.end(),rng);
    }
};

void table_case(const Case& c,int rep,FineTable& table,Team& team,const Inputs& input,const LatencyClock& clock) {
    bool structural=c.kind!="rw";
    int count=structural ? std::min(batch_size,c.keys) : batch_size;
    std::vector<Action> stream(count);
    std::vector<uint32_t> changed;
    int writes=0, hot_ops=0;
    for(int j=0;j<count;++j) {
        auto& a=stream[j];
        bool hot=c.kind=="rw" && input.hot_rank[j]<c.hot;
        a={hot ? 0U : input.uniform[j],'r'};
        hot_ops+=hot;
        if(c.kind=="insert") a={uint32_t(c.keys)+input.unique[j],'i'};
        else if(c.kind=="erase" && j%5!=0) a={input.unique[j],'e'};
        else if(c.kind=="rw" && input.write_rank[j]<c.writes) a.op='w';
        if(a.op!='r') {
            ++writes;
            if(structural) changed.push_back(a.key);
        }
    }
    table.set_lock_count(c.locks);
    auto saved=table.isolate_writes(changed);
    std::vector<Result> results(c.threads);
    team.run([&](int w){
        results[w].ticks.reserve(count/c.threads/latency_stride+3);
        uint64_t value;
        for(int j=0;j<512;++j) table.find(input.uniform[(512*w+j)%batch_size],value);
    });
    auto begin=Clock::now();
    team.run([&](int w){
        auto& r=results[w];
        uint64_t cycles=thread_cycles();
        for(int j=count*w/c.threads;j<count*(w+1)/c.threads;++j) {
            const auto a=stream[j];
            bool sample=(j+rep)%latency_stride==0;
            uint64_t start=sample ? clock.now() : 0, value=0;
            bool ok;
            switch(a.op) {
                case 'i': ok=table.insert(a.key,a.key); break;
                case 'e': ok=table.erase(a.key); break;
                case 'w': ok=!table.insert(a.key,(uint64_t(j+1)<<32)|a.key,true); break;
                default: ok=table.find(a.key,value);
            }
            if(sample) r.ticks.push_back(clock.now()-start);
            r.hits+=ok;
            r.errors+=(!ok && (a.op!='r' || c.kind!="erase")) || (a.op=='r' && ok && uint32_t(value)!=a.key);
            r.checksum+=value;
        }
        r.cycles=thread_cycles()-cycles;
    });
    double elapsed=seconds(begin);
    std::vector<uint64_t> ticks;
    uint64_t cycles=0,checksum=0,hits=0;
    for(const auto& r:results) {
        require(!r.errors,"incorrect table operation");
        ticks.insert(ticks.end(),r.ticks.begin(),r.ticks.end());
        cycles+=r.cycles; checksum+=r.checksum; hits+=r.hits;
    }
    std::sort(ticks.begin(),ticks.end());
    for(auto key:changed) {
        uint64_t v=0;
        bool found=table.find(key,v);
        require(found==(c.kind=="insert") && (!found || uint32_t(v)==key),"wrong final membership");
    }
    table.restore(saved);
    std::cout<<rep<<','<<c.kind<<','<<c.keys<<','<<c.threads<<','<<c.locks<<','<<c.writes<<','<<c.hot
             <<",0,"<<count<<','<<elapsed<<','<<cycles<<','<<ticks.size();
    for(double p:{.5,.90,.95,.99,.999})
        std::cout<<','<<ticks[size_t(std::ceil(p*ticks.size()))-1]/clock.ticks_per_ns;
    std::cout<<','<<writes<<','<<hot_ops<<','<<hits<<','<<checksum<<'\n';
}

void spacing_case(const Case& c,int rep,Team& team) {
    // Construct every atomic in an aligned array, independent of the measured stride.
    struct alignas(64) Line { std::atomic<uint64_t> word[8]{}; };
    static_assert(sizeof(Line)==64 && sizeof(std::atomic<uint64_t>)==8);
    std::vector<Line> lines(((c.threads-1)*c.stride)/64+1);
    constexpr int increments=1000000;
    auto start=Clock::now();
    team.run([&](int w){
        int offset=w*c.stride;
        auto& value=lines[offset/64].word[(offset%64)/8];
        for(int j=0;j<increments;++j) value.fetch_add(1,std::memory_order_relaxed);
    });
    double elapsed=seconds(start);
    uint64_t sum=0;
    for(auto& line:lines) for(auto& value:line.word) sum+=value.load();
    require(sum==uint64_t(c.threads)*increments,"lost counter increment");
    std::cout<<rep<<",spacing,0,"<<c.threads<<",0,0,0,"<<c.stride<<','<<sum<<','<<elapsed
             <<",0,0,,,,,,0,0,"<<sum<<','<<sum<<'\n';
}

void stress(int rep,int threads,int locks,Team& team,std::ostream& out) {
    constexpr int per_worker=3000, shared_keys=512;
    FineTable table(threads*256,false);
    table.set_lock_count(locks);
    std::vector<std::map<uint32_t,uint64_t>> references(threads);
    team.run([&](int w){
        auto& oracle=references[w];
        std::mt19937_64 rng(391ULL*rep+w);
        for(int j=0;j<per_worker;++j) {
            uint32_t key=(rng()%256)*threads+w;
            uint64_t value=rng(),got=0;
            switch(rng()%4) {
                case 0: require(table.insert(key,value)==oracle.emplace(key,value).second,"stress insert"); break;
                case 1: require(table.erase(key)==bool(oracle.erase(key)),"stress erase"); break;
                case 2: {
                    bool absent=!oracle.contains(key);
                    require(table.insert(key,value,true)==absent,"stress replace");
                    oracle[key]=value; break;
                }
                default: {
                    bool found=table.find(key,got);
                    require(found==oracle.contains(key) && (!found || got==oracle.at(key)),"stress find");
                }
            }
        }
    });
    for(int k=0;k<threads*256;++k) {
        uint64_t got=0;
        auto& oracle=references[k%threads];
        bool found=table.find(k,got);
        require(found==oracle.contains(k) && (!found || got==oracle.at(k)),"stress final reference state");
    }
    FineTable shared(shared_keys,false); shared.set_lock_count(locks);
    std::atomic<int> inserts=0, erases=0;
    auto key_at=[&](int w,int j){return (j + 19*w + 7*rep)%shared_keys;};
    team.run([&](int w){for(int j=0;j<shared_keys;++j){auto k=key_at(w,j); inserts+=int(shared.insert(k,k));}});
    team.run([&](int w){for(int j=0;j<shared_keys;++j){
        auto k=key_at(w,j); uint64_t v=0; require(shared.find(k,v) && v==uint64_t(k),"shared value");
    }});
    team.run([&](int w){for(int j=0;j<shared_keys;++j) erases+=int(shared.erase(key_at(w,j)));});
    for(int k=0;k<shared_keys;++k){uint64_t v;require(!shared.find(k,v),"shared final state");}
    require(inserts==shared_keys && erases==shared_keys,"shared unique winners");
    out<<rep<<','<<threads<<','<<locks<<','<<threads*per_worker<<','<<threads*256<<','<<shared_keys<<','
       <<inserts.load()<<','<<erases.load()<<",PASS\n";
}

void run(const char* design,int rep,const char* stress_file,const char* clock_file) {
    std::ifstream file(design);
    require(bool(file),"open design");
    std::string header; std::getline(file,header);
    std::map<int,std::vector<Case>> groups;
    Case c;
    while(file>>c.kind>>c.keys>>c.threads>>c.locks>>c.writes>>c.hot>>c.stride) groups[c.keys].push_back(c);
    require(file.eof() && !groups.empty(),"invalid fine design");
    pin(cores[0].ids[0]);
    LatencyClock clock;
    std::ofstream timing(clock_file);
    timing<<std::setprecision(12)<<"rep,timer,ticks_per_ns,empty_median_ns\n"<<rep<<','<<clock.name()<<','
          <<clock.ticks_per_ns<<','<<clock.empty_median_ns<<'\n';
    std::vector<std::unique_ptr<Team>> teams(cores.size()+1);
    for(size_t t=1;t<=cores.size();++t) teams[t]=std::make_unique<Team>(int(t));
    std::ofstream checks(stress_file);
    checks<<"rep,threads,locks,random_ops,final_keys,shared_keys,insert_winners,erase_winners,status\n";
    for(size_t t=1;t<=cores.size();++t) for(int locks:{1,64}) stress(rep,int(t),locks,*teams[t],checks);
    require(bool(checks) && bool(timing),"write stress or timer evidence");
    std::mt19937 rng(52237+rep);
    std::vector<int> sizes;
    for(auto& [size,cases]:groups) {sizes.push_back(size); std::shuffle(cases.begin(),cases.end(),rng);}
    std::shuffle(sizes.begin(),sizes.end(),rng);
    std::cout<<std::setprecision(12)<<"rep,kind,keys,threads,locks,write_pct,hot_pct,stride,operations,seconds,cycles,"
             <<"samples,p50_ns,p90_ns,p95_ns,p99_ns,p999_ns,write_ops,hot_ops,hits,checksum\n";
    for(int size:sizes) {
        if(!size) {for(const auto& item:groups[size]) spacing_case(item,rep,*teams[item.threads]); continue;}
        FineTable table(size,false);
        for(int k=0;k<size;++k) table.insert(k,k);
        Inputs input(size,rep);
        for(const auto& item:groups[size]) table_case(item,rep,table,*teams[item.threads],input,clock);
    }
}
} // namespace fine
