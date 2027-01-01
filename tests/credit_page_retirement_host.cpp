#include "credit_retirement.h"
#include "segmented_credit_lookup.h"
#include "future_membership.h"
#include <random>
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <memory>
#include <thread>
#include <unordered_map>
#include <vector>

using Vertex=uint32_t;
using Graph=std::vector<std::vector<Vertex>>;
using Layers=std::vector<std::vector<Vertex>>;

struct PlainAtomic {
    uint64_t value;
    uint64_t load() const {return value;}
    bool compare_exchange_weak(uint64_t& expected,uint64_t desired) {
        if(value!=expected){expected=value;return false;}
        value=desired;return true;
    }
};
struct Entry { Vertex vertex; PlainAtomic credit; };
struct Page {
    std::vector<Entry> rows;
    MgbfsCreditPageSnapshot snapshot;
};
struct RowRef {size_t page,row;};

struct PagedOwner {
    MgbfsCreditEpochGate epoch;
    size_t extent;
    std::vector<std::unique_ptr<Page>> pages;
    std::unordered_map<Vertex,RowRef> detector;
    size_t active=SIZE_MAX, peak_rows=0, peak_allocated=0, live_pages=0, reclaimed=0;
    explicit PagedOwner(size_t extent):extent(extent){assert(extent);}
    RowRef insert(Vertex v,uint64_t cap) {
        if(active==SIZE_MAX || pages[active]->rows.size()==extent) {
            seal_active();
            active=pages.size();
            pages.emplace_back(std::make_unique<Page>());
            ++live_pages;
            peak_allocated=std::max(peak_allocated,live_pages*extent);
        }
        auto& pg=*pages[active];
        RowRef ref{active,pg.rows.size()};
        pg.rows.push_back({v,{cap}});
        if(cap) ++pg.snapshot.live_keys;
        ++pg.snapshot.frontier_leases;
        ++pg.snapshot.archive_leases;
        assert(detector.emplace(v,ref).second);
        peak_rows=std::max(peak_rows,detector.size());
        return ref;
    }
    void seal_active() {
        if(active!=SIZE_MAX){pages[active]->snapshot.sealed=true;active=SIZE_MAX;}
    }
    Vertex vertex(RowRef r) const {
        assert(r.page<pages.size() && pages[r.page] && r.row<pages[r.page]->rows.size());
        return pages[r.page]->rows[r.row].vertex;
    }
    void archive_done(RowRef r) {auto& p=*pages[r.page];assert(p.snapshot.archive_leases);--p.snapshot.archive_leases;}
    void frontier_done(RowRef r) {auto& p=*pages[r.page];assert(p.snapshot.frontier_leases);--p.snapshot.frontier_leases;}

    std::vector<RowRef> round(const std::vector<Vertex>& occurrences,
                              const std::vector<uint64_t>& caps,bool inject_retry) {
        const auto token=epoch.next_epoch;
        assert(epoch.stage(token));
        if(inject_retry) {
            // A rejected route vote has not materialized or applied credit.
            assert(epoch.retry_before_accept());
            assert(epoch.stage(token));
        }
        std::vector<RowRef> future;
        // Pass 1: retain only exact distinct keys in persistent pages.
        // The original immutable occurrence vector remains intact.
        for(auto v:occurrences) if(!detector.count(v)) future.push_back(insert(v,caps[v]));
        assert(epoch.accept_drained());
        // Pass 2: every original occurrence, including duplicates that
        // lost an insertion race or belonged to a spill, is applied once.
        for(auto v:occurrences) {
            auto ref=detector.at(v);auto& p=*pages[ref.page];
            const auto result=mgbfs_credit_consume(p.rows[ref.row].credit,uint64_t(1));
            assert(result!=MgbfsCreditResult::Invalid && result!=MgbfsCreditResult::Overdraw);
            if(result==MgbfsCreditResult::Drained){assert(p.snapshot.live_keys);--p.snapshot.live_keys;}
        }
        assert(epoch.credit_drained());
        assert(epoch.commit());
        assert(!epoch.stage(token)); // replay of admitted epoch is rejected
        reclaim();
        return future;
    }
    void reclaim(){
        for(auto& p:pages) if(p && p->snapshot.reclaimable(epoch)){
            for(auto& row:p->rows) {assert(row.credit.value==0);assert(detector.erase(row.vertex)==1);}
            reclaimed+=p->rows.size();
            p.reset();
            --live_pages;
        }
    }
};
static Layers baseline(const Graph& g,Vertex start) {
    std::vector<bool> seen(g.size());seen[start]=true;
    std::vector<Vertex> frontier={start};Layers out;
    while(!frontier.empty()){
        std::sort(frontier.begin(),frontier.end());out.push_back(frontier);
        std::vector<Vertex> next;
        for(auto u:frontier)for(auto v:g[u])if(!seen[v]){seen[v]=true;next.push_back(v);}
        frontier=std::move(next);
    }
    return out;
}
struct PagedResult {Layers first;size_t second,peak_allocated;};
static PagedResult paged(const Graph& g,Vertex start,size_t extent,size_t batch,bool loose=false){
    std::vector<uint64_t> cap(g.size(),loose?1:0);
    for(auto& row:g)for(auto v:row)++cap[v];
    PagedOwner o(extent);
    std::vector<RowRef> frontier={o.insert(start,cap[start])};
    std::vector<RowRef> delayed_archive;
    Layers out;
    while(!frontier.empty()){
        std::vector<Vertex> layer;
        for(auto r:frontier)layer.push_back(o.vertex(r));
        std::sort(layer.begin(),layer.end());out.push_back(layer);
        std::vector<RowRef> next;
        // Keep the whole immutable frontier leased over all rounds.
        for(size_t i=0;i<frontier.size();i+=batch){
            std::vector<Vertex> occurrences;
            for(size_t j=i;j<std::min(frontier.size(),i+batch);++j){
                const auto& edges=g[o.vertex(frontier[j])];
                occurrences.insert(occurrences.end(),edges.begin(),edges.end());
            }
            auto accepted=o.round(occurrences,cap,true);
            next.insert(next.end(),accepted.begin(),accepted.end());
        }
        o.seal_active();
        for(auto r:frontier)o.frontier_done(r);
        // Archive intentionally lags one layer; credit-zero pages must
        // survive until their durable-output lease actually ends.
        for(auto r:delayed_archive)o.archive_done(r);
        delayed_archive=frontier;
        o.reclaim();
        frontier=std::move(next);
    }
    for(auto r:delayed_archive)o.archive_done(r);
    o.reclaim();
    return {out,o.peak_rows,o.peak_allocated};
}
template<class UInt> static void atomic_control(){
    constexpr UInt count=8192;
    std::atomic<UInt> credit(count),live(1),drained(0);
    std::vector<std::thread> threads;
    for(unsigned k=0;k<8;++k)threads.emplace_back([&]{
        for(unsigned j=0;j<count/8;++j){
            auto r=mgbfs_credit_consume(credit,UInt(1));
            assert(r==MgbfsCreditResult::Remaining||r==MgbfsCreditResult::Drained);
            if(r==MgbfsCreditResult::Drained){
                ++drained;
                assert(mgbfs_credit_consume(live,UInt(1))==MgbfsCreditResult::Drained);
            }
        }
    });
    for(auto& t:threads)t.join();
    assert(!credit.load()&&!live.load()&&drained.load()==1);
    assert(mgbfs_credit_consume(credit,UInt(1))==MgbfsCreditResult::Overdraw);
    assert(!credit.load());
}

struct HostFlat {
    uint32_t elements;
    std::vector<int64_t> values;
    uint64_t h;
    int64_t value(uint32_t child,uint32_t e) const {return values[child*elements+e];}
    uint64_t hash(uint32_t,uint64_t,uint32_t) const {return h;}
};
static void lookup_controls(){
    using namespace mgbfs_credit_lookup;
    uint64_t hash=0x1234567812345678ULL,cap=4,initialized=2,live=2;
    uint64_t slots[8];std::fill(slots,slots+8,empty);
    int64_t states[8]={-5,9,0,0,INT64_MAX,-1,0,0};
    uint32_t credits[4]={2,2,0,0};
    MgbfsSegment history{slots,states,nullptr,8,cap,1,0};
    MgbfsCreditSegment page{history,credits,&initialized,&live,4,0};
    const auto bucket=[](uint64_t h,uint64_t c){return h&(c-1);};
    const auto pos=bucket(hash,8);
    // Two distinct keys with identical full hash and a tombstone.
    slots[pos]=retired;slots[(pos+1)&7]=(hash&prefix_mask)|0;
    slots[(pos+2)&7]=(hash&prefix_mask)|1;
    HostFlat input{2,{-5,INT64_MAX,9,-1,7,8},hash};
    auto a=find<int64_t>(input,0,&page,1,bucket);
    auto b=find<int64_t>(input,1,&page,1,bucket);
    assert(a.error==0&&a.row==0&&b.error==0&&b.row==1);
    assert(find<int64_t>(input,2,&page,1,bucket).error==MGBFS_CREDIT_MISSING_KEY);
    slots[pos]=pending|(hash&prefix_mask)|1;
    assert(find<int64_t>(input,0,&page,1,bucket).error==MGBFS_CREDIT_BAD_EPOCH);
    slots[pos]=retired;initialized=1;
    assert(find<int64_t>(input,1,&page,1,bucket).error==MGBFS_CREDIT_BAD_PAGE);
    initialized=2;page.history.banks=3;
    assert(find<int64_t>(input,0,&page,1,bucket).error==MGBFS_CREDIT_BAD_PAGE);
}

static void membership_controls(){
    static_assert(sizeof(MgbfsFutureTerm)==16);
    static_assert(sizeof(MgbfsFutureConstraint)==16);
    static_assert(sizeof(MgbfsFutureImage)==8);
    std::mt19937_64 random(77);
    // Composite non-power modulus and full signed-word/power-of-two
    // divisors: compare the actual portable arithmetic to a wide oracle.
    const uint64_t divisors[]={0,2,8,3,6,4294967295ULL,uint64_t(1)<<63};
    for(uint64_t d:divisors) for(unsigned i=0;i<10000;++i){
        const int64_t x=static_cast<int64_t>(random());
        const uint64_t a=d?random()%d:random();
        const uint64_t acc=d?random()%d:random();
        uint64_t expected;
        if(!d)expected=uint64_t((unsigned __int128)acc+(unsigned __int128)uint64_t(x)*a);
        else{
            __int128 sx=x;
            __int128 r=sx%(__int128)d;if(r<0)r+=d;
            expected=uint64_t(((unsigned __int128)acc+(unsigned __int128)r*a)%d);
        }
        assert(mgbfs_future_add(acc,x,a,d)==expected);
    }
    MgbfsFutureTerm terms[]={{0,0,1},{1,0,1}};
    MgbfsFutureConstraint constraints[]={{2,0,2}};
    MgbfsFutureImage images[]={{0,1}};
    MgbfsFutureCover cover{2,2,1,1,1,2,images,constraints,terms};
    for(int64_t a=0;a<2;++a)for(int64_t b=0;b<2;++b){
        auto getter=[&](uint32_t i){return i?b:a;};
        const auto actual=mgbfs_future_membership(cover,getter);
        assert((actual==MgbfsFutureMembership::Member)==((a+b)%2==0));
    }
    auto outside=[](uint32_t i){return i?int64_t(0):int64_t(-1);};
    assert(mgbfs_future_membership(cover,outside)==MgbfsFutureMembership::Excluded);
    // A quotient mod 2 can describe physical outputs mod 6. Values
    // outside the quotient ring remain valid when they satisfy residues.
    for(int64_t a=0;a<6;++a)for(int64_t b=0;b<6;++b){
        auto get=[&](uint32_t i){return i?b:a;};
        auto expected=(a+b)%2==0?MgbfsFutureMembership::Member:MgbfsFutureMembership::Excluded;
        assert(mgbfs_future_membership_projected(cover,6,get)==expected);
    }
    auto signed_pair=[](uint32_t i){return i?INT64_MAX:INT64_MIN+1;};
    assert(mgbfs_future_membership_projected(cover,0,signed_pair)==MgbfsFutureMembership::Member);
    assert(mgbfs_future_membership_projected(cover,3,signed_pair)==MgbfsFutureMembership::Invalid);
    auto range_only=cover;range_only.modulus=1;images[0].count=0;
    assert(mgbfs_future_membership_projected(range_only,3,outside)==MgbfsFutureMembership::Excluded);
    auto range_valid=[](uint32_t){return int64_t(2);};
    assert(mgbfs_future_membership_projected(range_only,3,range_valid)==MgbfsFutureMembership::Member);
    images[0].count=1;
    // Coprime physical labels: a full [0,3) branch, plus even [0,4).
    // The union excludes 3 although the global physical bound is 4.
    MgbfsFutureBranch branches[]={{3,0,0},{4,0,1}};
    MgbfsFutureConstraint even[]={{2,0,1}};
    MgbfsFutureCoverV3 lift{12,1,1,2,1,1,branches,even,terms};
    for(int64_t x=-1;x<=5;++x){
        auto get=[&](uint32_t){return x;};
        assert((mgbfs_future_membership_v3(lift,get)==MgbfsFutureMembership::Member)==
               (x>=0&&x<3));
    }
    // Word-ring constraint d=2^64: exact wrap of INT64_MIN+INT64_MIN.
    cover.modulus=0;constraints[0].divisor=0;
    auto word=[](uint32_t){return INT64_MIN;};
    assert(mgbfs_future_membership(cover,word)==MgbfsFutureMembership::Member);
    constraints[0].divisor=3; // invalid divisor of 2^64
    assert(mgbfs_future_membership(cover,word)==MgbfsFutureMembership::Invalid);
}
int main(){
    atomic_control<uint32_t>();atomic_control<uint64_t>();
    lookup_controls();
    membership_controls();
    MgbfsCreditEpochGate gate;
    assert(gate.stage(0)&&gate.accept_drained());
    assert(!gate.retry_before_accept());assert(!gate.committed_and_idle());
    MgbfsCreditPageSnapshot page{0,0,0,0,true};
    assert(!page.reclaimable(gate));
    MgbfsCreditEpochGate idle;
    assert(page.reclaimable(idle));
    page.archive_leases=1;assert(!page.reclaimable(idle));
    page.archive_leases=0;page.lookup_leases=1;assert(!page.reclaimable(idle));

    size_t controls=0;
    for(unsigned mask=0;mask<(1u<<9);++mask){
        Graph g(3);
        for(Vertex u=0;u<3;++u)for(Vertex v=0;v<3;++v)if(mask&(1u<<(3*u+v)))g[u].push_back(v);
        for(Vertex start=0;start<3;++start)for(size_t extent=1;extent<=3;++extent)
            for(size_t batch=1;batch<=3;++batch){
                assert(paged(g,start,extent,batch).first==baseline(g,start));++controls;
                assert(paged(g,start,extent,batch,true).first==baseline(g,start));++controls;
            }
    }
    Graph cycle(1000);
    for(Vertex i=0;i<cycle.size();++i)cycle[i]={(i+1)%1000,(i+1)%1000};
    auto [actual,peak,allocated]=paged(cycle,0,8,1);
    assert(actual==baseline(cycle,0));assert(peak<cycle.size());
    std::cout<<"directed owner controls="<<controls
             <<" cycle states="<<cycle.size()<<" peak retained rows="<<peak<<" peak capacity rows="<<allocated<<"\n";
}
