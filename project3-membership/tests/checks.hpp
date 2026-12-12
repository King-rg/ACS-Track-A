void test() {
    for(int w=4;w<=18;++w) {
        Packed p(301,w); for(size_t i=0;i<301;++i) p.set(i,mix(i)&((1u<<w)-1));
        for(size_t i=0;i<301;++i) require(p.get(i)==(mix(i)&((1u<<w)-1)),"packed field boundary");
        std::vector<uint64_t> keys(25001); for(size_t i=0;i<keys.size();++i) keys[i]=mix(i);
        Xor x(keys,w);Bloom b(keys.size(),.01); for(auto k:keys)b.add(k);
        for(auto k:keys) require(b.has(k)&&x.has(k),"static filter false negative");
        Cuckoo f(500,.99,w);std::vector<uint64_t> live;unsigned failures=0;
        for(auto k:keys) {if(f.add(k)) live.push_back(k);else if(++failures==15) break;}
        require(failures==15,"exercise eviction failure");
        for(auto k:live)require(f.has(k),"rollback lost a prior fingerprint");
        for(size_t i=0;i<live.size();i+=2)require(f.erase(live[i]),"member erase");
        for(size_t i=1;i<live.size();i+=2)require(f.has(live[i]),"false negative after deletion");
    }
}

