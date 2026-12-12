void test() {
    for(size_t pages:{1,3,128}) {
        Ring ring(pages);
        auto base=reinterpret_cast<uintptr_t>(&ring.pages[0]);
        require(base%4096==0,"unaligned first page");
        for(int width:{1,4,16,64}) for(int seed:{19,37,83}) {
            ring.link(width,seed);
            auto* cursor=ring.first;
            std::vector<bool> visited(pages*64);
            size_t forward_edges=0;
            for(size_t step=0;step<visited.size();++step) {
                auto address=reinterpret_cast<uintptr_t>(cursor);
                require(address>=base && address<base+pages*4096 && (address-base)%64==0,"invalid cache line");
                size_t line=(address-base)/64;
                require(line/64==step/64,"page visitation order");
                require(!visited[line],"repeated line");
                visited[line]=true;
                require(line%width==step%width,"chunk offset");
                auto next=reinterpret_cast<uintptr_t>(cursor->next);
                if((step+1)%width) require(next==address+64,"broken contiguous chunk");
                if(step+1<visited.size()) forward_edges+=next==address+64;
                cursor=cursor->next;
            }
            require(cursor==ring.first && forward_edges==ring.adjacent,"cycle or adjacency count");
            if(width==64) require(forward_edges+1==visited.size(),"sequential control");
            require(chase(ring.first,visited.size()*3)==ring.first,"multi-lap check");
        }
    }
}
