void test() {
    int n=std::min(8,int(cores.size()));Team team(n);
    for(bool striped:{false,true})for(int seed=0;seed<4;++seed) {
        Table t(65536,striped);
        std::vector<std::map<uint64_t,uint64_t>> reference(n);
        team.run([&](int w){
            std::mt19937_64 rng(384*seed+w);auto& ref=reference[w];
            for(int i=0;i<20000;++i) {
                uint64_t k=(rng()%1024)*n+w, v=rng(),got=0;
                switch(rng()%3){
                    case 0:require(t.insert(k,v)==ref.emplace(k,v).second,"insert vs reference");break;
                    case 1:require(t.erase(k)==bool(ref.erase(k)),"erase vs reference");break;
                    default:{auto it=ref.find(k);bool hit=t.find(k,got);
                        require(hit==(it!=ref.end())&&(!hit||it->second==got),"find vs reference");}
                }
            }
        });
        for(int w=0;w<n;++w)for(int i=0;i<1024;++i) {
            uint64_t k=i*n+w,v;auto it=reference[w].find(k);bool hit=t.find(k,v);
            require(hit==(it!=reference[w].end())&&(!hit||it->second==v),"exact final state");
        }
        Table shared(2048,striped);std::atomic<int> inserts=0,erases=0;
        team.run([&](int w){std::vector<int> k(2048);std::iota(k.begin(),k.end(),0);
            std::shuffle(k.begin(),k.end(),std::mt19937(w+seed));
            for(auto key:k)inserts+=int(shared.insert(key,key));});
        require(inserts==2048,"exactly one winning insert per shared key");
        team.run([&](int){for(int k=0;k<2048;++k){uint64_t v;require(shared.find(k,v)&&v==uint64_t(k),"overlap read");}});
        team.run([&](int w){for(int j=0;j<2048;++j)erases+=int(shared.erase((j+17*w)%2048));});
        require(erases==2048,"exactly one winning erase per shared key");
        for(int k=0;k<2048;++k){uint64_t v;require(!shared.find(k,v),"shared erase final state");}
    }
}

